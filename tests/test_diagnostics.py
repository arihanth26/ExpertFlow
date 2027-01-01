"""Numerical-correctness diagnostics on known inputs and on the tiny random Qwen3-MoE model.

The EP float32 vs stock HF float32 checks (world 1 and world 2, gloo) are a strong implementation
check: any disagreement beyond float32 roundoff is a defect.
"""
import json
import math

import pytest
import torch
from sdk_helpers import free_port

from expertflow.diagnostics import equivalence as eq
from expertflow.diagnostics import phase1, phase2, verdict
from expertflow.model import make_tiny_checkpoint
from expertflow.quality import _pad


# ---------------------------------------------------------------------------------------------- metrics on known inputs
def test_poisson_upper_matches_v1_bound():
    assert abs(eq.poisson_upper(9) - 17.0848) < 1e-3
    assert abs(eq.poisson_upper(0) - (-math.log(0.025))) < 1e-6
    assert eq.poisson_upper(21) > 21


def test_tensor_metrics_known():
    r = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    c = torch.tensor([[1.0, 0.0], [0.0, 2.2]])
    m = eq.tensor_metrics(r, c)
    assert m["n"] == 2
    assert abs(m["max_abs"] - 0.2) < 1e-6
    assert abs(m["mean_abs"] - 0.05) < 1e-6
    assert abs(m["rel"] - 0.2 / math.sqrt(5)) < 1e-6
    assert abs(m["cos_min"] - 1.0) < 1e-9  # parallel rows
    assert abs(m["bias"] - 0.05) < 1e-6  # row 2: <0.2, 2> / 4 = 0.1; row 1: 0
    assert abs(m["rel_row_max"] - 0.1) < 1e-6
    m2 = eq.tensor_metrics(r, c, rows=torch.tensor([True, False]))
    assert m2["n"] == 1 and m2["max_abs"] == 0.0
    c3 = torch.tensor([[0.0, 1.0], [0.0, 2.0]])
    assert abs(eq.tensor_metrics(r, c3)["cos_min"]) < 1e-9


def test_router_metrics_known():
    r_logits = torch.tensor([[5.0, 4.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 2.0, 1.9995, 0.0]])
    r_ids = torch.tensor([[0, 1], [2, 3]])
    r_w = torch.tensor([[0.7, 0.3], [0.6, 0.4]])
    c_ids = torch.tensor([[1, 0], [2, 4]])  # row 0 same set in another order; row 1 swaps 3 for 4
    c_w = torch.tensor([[0.3, 0.7], [0.6, 0.4]])
    m, match = eq.router_metrics(r_logits, r_ids, r_w, r_logits, c_ids, c_w)
    assert match.tolist() == [True, False]
    assert m["set_match"] == 0.5 and m["mismatches"] == 1
    assert abs(m["jaccard"] - (1.0 + 1.0 / 3.0) / 2) < 1e-9
    assert abs(m["w_maxdiff"] - 0.4) < 1e-6 and m["w_maxdiff_matched"] < 1e-7
    assert abs(m["mismatch_gap_max"] - 0.0005) < 1e-6  # gap between 2nd (2.0) and 3rd (1.9995) logits of row 1
    assert m["n_mismatch_gap_ge"]["0.001"] == 0 and m["n_mismatch_gap_ge"]["0.0001"] == 1
    assert torch.allclose(eq.router_gap(r_logits, 2), torch.tensor([3.0, 0.0005], dtype=torch.float64), atol=1e-6)


def test_logits_metrics_known():
    ref = torch.tensor([[10.0, 9.0, 0.0], [5.0, 4.98, 0.0], [1.0, 3.0, 0.0]])
    same = eq.logits_metrics(ref, ref.clone(), seq=[0, 0, 1])
    assert same["kl_mean"] < 1e-12 and same["top1_agree"] == 1.0 and same["flips_total"] == 0
    assert same["near_ties"] == 1  # row 1 margin 0.02
    cand = ref.clone()
    cand[0] = torch.tensor([9.0, 10.0, 0.0])  # non-near-tie flip (margin 1.0)
    cand[1] = torch.tensor([4.98, 5.0, 0.0])  # near-tie flip
    m = eq.logits_metrics(ref, cand, seq=[0, 0, 1])
    assert m["flips_total"] == 2 and m["flips_nontie"] == 1 and m["flip_positions"] == [0, 1]
    assert abs(m["flip_margins"][0] - 1.0) < 1e-6
    assert abs(m["flip_margins_bf16_ulps"][0] - 1.0 / 0.0625) < 1e-6  # bf16 spacing in [8, 16) is 2^-4
    assert m["flips_nontie_per_seq"] == [1, 0]
    assert m["kl_mean"] > 0 and m["v1_bf16"]["n"] == 3


def test_generation_and_divergence_helpers():
    ref = [dict(tokens=[1, 2, 3, 4], margins=[1.0, 0.5, 0.01, 2.0]), dict(tokens=[5, 6], margins=[0.3, 0.2])]
    cand = [dict(tokens=[1, 2, 9, 4], margins=[1.1, 0.4, 0.02, 1.0]), dict(tokens=[5, 6], margins=[0.3, 0.2])]
    g = eq.gen_compare(ref, cand)
    assert g["exact"] == 1 and g["n"] == 2 and g["min_first_div"] == 2
    assert g["prompts"][0]["ref_margin_at_div"] == 0.01 and g["prompts"][0]["cand_margin_at_div"] == 0.02
    vals = [0.0, 0.5, 0.1, 2.0, 3.0, 4.0]
    thr = [1.0] * 6
    assert eq.earliest_divergence(vals, thr, persist=3) == 3
    assert eq.earliest_divergence(vals, [10.0] * 6, persist=3) is None
    assert eq.earliest_divergence([0, 0, 0, 0, 0, 5.0], thr, persist=3) == 5  # clipped window at the last layer


# ---------------------------------------------------------------------------------------------- tiny model
def _tiny_inputs(vocab=97):
    g = torch.Generator().manual_seed(3)
    seqs = [torch.randint(0, vocab, (n,), generator=g).tolist() for n in (12, 9, 5)]
    ids, mask = _pad(seqs)
    prompts = [torch.randint(0, vocab, (n,), generator=g).tolist() for n in (6, 4)]
    return ids, mask, prompts


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("diag")
    ck = make_tiny_checkpoint(d / "ck", "qwen3_moe", layers=3)
    ids, mask, prompts = _tiny_inputs()
    p1 = phase1.run(str(ck), d / "p1", ids, mask, prompts, gen_new=6, log=lambda *a: None)
    return dict(ck=ck, d=d, p1=p1, ids=ids, mask=mask, prompts=prompts)


def test_capture_records_every_layer(tiny):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(tiny["ck"]), dtype=torch.float32, attn_implementation="sdpa").eval()
    cap = eq.Capture(m)
    lg = eq.run_full(m, tiny["ids"], tiny["mask"], cap=cap)
    rec = cap.records()
    N, L, H = int(tiny["mask"].sum()), m.config.num_hidden_layers, m.config.hidden_size
    E, k = m.config.num_experts, m.config.num_experts_per_tok
    assert lg.shape == (N, m.config.vocab_size)
    for f in ("h_in", "attn_out", "moe_in", "moe_out", "h_out"):
        assert torch.is_tensor(rec[f]) and rec[f].shape == (L, N, H), f
    assert rec["router_logits"].shape == (L, N, E) and rec["topk_ids"].shape == (L, N, k) and rec["topk_w"].shape == (L, N, k)
    assert torch.equal(rec["h_out"][:-1], rec["h_in"][1:])  # the residual stream is captured consistently
    for i in range(L):  # layer wiring: h_out = h_in + attn + moe
        torch.testing.assert_close(rec["h_out"][i], rec["h_in"][i] + rec["attn_out"][i] + rec["moe_out"][i], rtol=1e-5, atol=1e-5)
        ln = m.model.layers[i].post_attention_layernorm
        torch.testing.assert_close(rec["moe_in"][i], ln(rec["h_in"][i] + rec["attn_out"][i]), rtol=1e-5, atol=1e-5)
    assert cap.layer_kwargs is not None and "position_embeddings" in cap.layer_kwargs
    cap.close()
    assert len(m.model.layers[0]._forward_pre_hooks) == 0 and len(m.model.layers[0].mlp.gate._forward_hooks) == 0


def test_phase1_harness_self_check(tiny):
    p1 = tiny["p1"]
    t = p1["variants"]["T32"]
    assert max(r["update_matched"]["rel"] for r in t["self_tfl"]) <= 1e-6
    assert max(r["moe_out_matched"]["rel"] for r in t["self_tfm"]) <= 1e-6
    assert all(r["router"]["n_mismatch_gap_ge"]["0.001"] == 0 for r in t["self_tfl"] + t["self_tfm"])
    for v in ("T32e", "S16", "S16e"):
        assert v in p1["variants"], v
    assert "tfl" in p1["variants"]["S16"] and "tfm" in p1["variants"]["S16"] and "gen" in p1["variants"]["S16"]
    assert (tiny["d"] / "p1" / "ref" / "T32" / "h_in.pt").exists()
    ref = eq.load_reference(tiny["d"] / "p1" / "ref" / "T32")
    n_sub = int(eq.subset_rows(tiny["mask"], (0, 1)).sum())
    assert ref["h_out"].shape == ref["h_in"].shape and ref["h_in"].shape[1] == n_sub == p1["inputs"]["n_subset"]
    assert ref["h_final_all"].shape[0] == int(tiny["mask"].sum())
    assert t["logits_reconstruction_max_abs"] <= 1e-5 and p1["variants"]["S16"]["logits_reconstruction_max_abs"] <= 1e-2
    assert t["logits_reconstruction_check"]["argmax_mismatch_nontie"] == 0
    assert verdict.harness(p1, None)["H1"]["status"] == "pass"


@pytest.mark.parametrize("world,extra", [(1, 0), (2, 2)])
def test_ep_fp32_matches_stock_fp32(tiny, world, extra):
    port = free_port()  # an OS-assigned port: fixed ports collided with concurrent CI on shared nodes
    variants = ["ep-fp32-primary", "ep-fp32-round_robin"] + (["ep-bf16-primary", "ep-bf16-primary-batch1"] if world == 1 else [])
    out = tiny["d"] / f"p2-w{world}"
    res = phase2.run_local(tiny["ck"], tiny["d"] / "p1", out, world=world, port=port, variants=variants, extra=extra)
    bad = [r for r in res if r[1] != "ok"]
    assert not bad, bad[0][2]
    p2 = json.loads((out / "phase2.json").read_text())
    assert p2["inputs"]["sha"] == tiny["p1"]["inputs"]["sha"]
    assert p2["logits_reconstruction_T32"]["top1_max_abs"] <= 1e-5
    summary = {}
    for name in ("ep-fp32-primary", "ep-fp32-round_robin"):
        v = p2["variants"][name]
        lv = v["logits_vs_T32"]
        s = dict(logits_max_abs=lv["max_abs"], kl_mean=lv["kl_mean"], top1_agree=lv["top1_agree"],
                 fr_h_out_rel_max=max(r["h_out"]["rel"] for r in v["fr"]),
                 fr_router_set_match_min=min(r["router"]["set_match"] for r in v["fr"]),
                 tfl_update_rel_max=max(r["update_matched"]["rel"] for r in v["tfl"]),
                 tfl_attn_rel_max=max(r["attn_out"]["rel"] for r in v["tfl"]),
                 tfm_moe_rel_max=max(r["moe_out_matched"]["rel"] for r in v["tfm"]),
                 tfm_router_set_match_min=min(r["router"]["set_match"] for r in v["tfm"]),
                 tfm_w_maxdiff=max(r["router"]["w_maxdiff"] for r in v["tfm"]))
        if "gen" in v:
            s["gen_exact"] = f"{v['gen']['exact']}/{v['gen']['n']}"
        summary[name] = s
        assert s["top1_agree"] == 1.0 and s["kl_mean"] <= 1e-8 and s["logits_max_abs"] <= 1e-4, s
        assert s["fr_h_out_rel_max"] <= 1e-5 and s["fr_router_set_match_min"] == 1.0, s
        assert s["tfl_update_rel_max"] <= 1e-5 and s["tfl_attn_rel_max"] <= 1e-5, s
        assert s["tfm_moe_rel_max"] <= 1e-5 and s["tfm_router_set_match_min"] == 1.0 and s["tfm_w_maxdiff"] <= 1e-6, s
        if "gen" in v:
            assert v["gen"]["exact"] == v["gen"]["n"], v["gen"]
    vd = json.loads((out / "verdict.json").read_text())
    for name in ("ep-fp32-primary", "ep-fp32-round_robin"):
        assert vd["D"][name]["status"] == "pass", vd["D"][name]
    for h in ("H1", "H2", "H3", "H5"):
        assert vd["H"][h]["status"] == "pass", (h, vd["H"][h])
    if world == 1:
        assert vd["M1"]["ep-bf16-primary"]["status"] in ("pass", "fail")
        assert "ep-bf16-primary-batch1" in p2["variants"]
        assert not vd["outcome"].startswith(("D-FAIL", "HARNESS"))
    print(f"DIAG-TINY world={world} " + json.dumps(summary))


def test_negative_control_detects_and_localizes_a_corrupted_expert(tiny):
    """The harness must not be blind: a 1 percent error in one expert of layer 1 (world 1, no process
    group needed) must fail rule D2 at layer 1 and leave layer 0 untouched."""
    from expertflow import model as mdl
    from expertflow import placement as pl
    from expertflow.ep import EPContext
    from transformers import AutoConfig
    ck = str(tiny["ck"])
    cfg = AutoConfig.from_pretrained(ck)
    ctx = EPContext(0, 1, torch.device("cpu"))
    places = {l: pl.uniform(mdl.num_experts(cfg), 1, 0) for l in mdl.moe_layer_ids(cfg)}
    model, moe, _ = mdl.build(ck, ctx, places, dtype=torch.float32)
    j = list(moe[1].placement.slots[0]).index(3)
    moe[1].w2[j].mul_(1.01)
    T = eq.load_reference(tiny["d"] / "p1" / "ref" / "T32")
    nw, lw, eps = eq.head_weights(ck)
    T["logits"] = eq.head_logits(T["h_final_all"], nw, lw, eps, torch.float32)
    rows = T["rows"]
    peer, cap = eq.Peer(ctx, moe), eq.Capture(model, moe)
    lg = eq.run_full(model, tiny["ids"], tiny["mask"], peer, cap)
    fr = eq.compare_records(T, eq.slice_records(cap.records(), rows), "fr")
    cap.reset()
    eq.run_full(model, tiny["ids"][[0, 1]], tiny["mask"][[0, 1]], peer, cap)
    kw = cap.layer_kwargs
    cap.reset()
    eq.run_tfl(model, T["h_in"], tiny["mask"][[0, 1]], kw, peer, cap)
    tfl = eq.compare_records(T, cap.records(), "tfl")
    cap.reset()
    eq.run_tfm(model, T["moe_in"], peer, cap)
    tfm = eq.compare_records(T, cap.records(), "tfm")
    # Floating-point kernels may differ by a few ULPs on the unmodified layer. Keep the
    # injected-error threshold and the independent localization checks unchanged.
    assert tfm[0]["moe_out_matched"]["rel"] <= 1e-6 and tfm[1]["moe_out_matched"]["rel"] > 1e-4
    v = dict(spec=dict(dtype="float32"), fr=fr, tfl=tfl, tfm=tfm, logits_vs_T32=eq.logits_metrics(T["logits"], lg))
    d = verdict.defect(v, tiny["p1"])
    assert d["status"] == "fail" and d["D2"]["status"] == "fail" and d["D2"]["first_fail_layer"] == 1, d
    assert d["component"] == "experts or combine" and d["earliest_failing_layer"] == 1
    assert eq.earliest_divergence(eq.series(fr), [1e-4] * len(fr), 3) == 1
    print("DIAG-NEGATIVE-CONTROL tfm_rel=" + json.dumps([r["moe_out_matched"]["rel"] for r in tfm]))


def test_cli_end_to_end_with_real_tokenizer(tmp_path):
    """phase1 and phase2 command-line paths with the real Qwen tokenizer and chat template on the tiny
    model (2 gloo ranks), then the verdict CLI. Skipped when the tokenizer cannot be downloaded."""
    from expertflow import smoke
    try:
        ck = smoke.tiny_model(tmp_path)
    except Exception as e:  # offline environment
        pytest.skip(f"tokenizer unavailable: {e!r}")
    data = tmp_path / "data"
    data.mkdir()
    rows = []
    for cls in ("text", "math", "code"):
        for i in range(4):
            rows.append(dict(rid=f"{cls}-{i}", cls=cls, split="calibration", prompt=f"Prompt {i} about {cls}: " + "word " * (5 + 3 * i)))
    (data / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    p1 = tmp_path / "p1"
    phase1.main(["--model-path", str(ck), "--data-dir", str(data), "--out", str(p1), "--n-seqs", "3", "--seq-len", "24",
                 "--gen-new", "3", "--variants", "T32,S16"])
    r1 = json.loads((p1 / "phase1.json").read_text())
    assert r1["inputs"]["batch"][0] == 3 and r1["inputs"]["n_prompts"] == len(eq.CHAT_PROMPTS)
    assert "S16" in r1["variants"] and "logits" in r1["variants"]["S16"]
    res = phase2.run_local(ck, p1, tmp_path / "p2", world=2, port=29651, variants=["ep-fp32-primary"], extra=2)
    assert all(r[1] == "ok" for r in res), res
    verdict.main(["--phase1", str(p1 / "phase1.json"), "--phase2", str(tmp_path / "p2" / "phase2.json"), "--out", str(tmp_path / "v.json")])
    v = json.loads((tmp_path / "v.json").read_text())
    assert v["D"]["ep-fp32-primary"]["D1"]["status"] == "pass" and v["D"]["ep-fp32-primary"]["D2"]["status"] == "pass"
    assert v["outcome"] == "PENDING"  # round_robin fp32 and bf16 variants were not run: never reported as pass
