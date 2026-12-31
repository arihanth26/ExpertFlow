"""The predeclared decision procedure of docs/correctness.md (section 5), applied mechanically.

Inputs: phase1.json and phase2.json. A rule whose inputs are missing is 'pending', never 'pass'.
Constants are copied from section 4 of the document and must not be tuned after seeing results.

usage: python -m expertflow.diagnostics.verdict --phase1 P1.json --phase2 P2.json [--tests-passed yes|no] [--out V.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .equivalence import poisson_upper, earliest_divergence, first_router_mismatch, series

NEAR_TIE = 0.05
TAU_R32 = 1e-3
REL32 = 1e-4
W32 = 1e-5
BIAS32 = 1e-5
KL32 = 1e-5
KL_FACTOR = 2.0
LOC_FACTOR = 2.0
PERSIST = 3
SELF_REL = 1e-6
RECON = 1e-4
TAU_BF16_LOC = 0.05
L2_FRACTION = 0.25

PASS, FAIL, PENDING = "pass", "fail", "pending"


def _rule(status, **kw):
    return dict(status=status, **kw)


def _all(statuses):
    s = list(statuses)
    if not s or PENDING in s:
        return PENDING if FAIL not in s else FAIL
    return FAIL if FAIL in s else PASS


def _gap_count(row, tau):
    return row.get("router", {}).get("n_mismatch_gap_ge", {}).get(str(tau), 0)


def _layer_check(rows, pred):
    """Returns (status, first failing layer, worst value list) for a per-layer predicate pred(row)->(ok, value)."""
    if not rows:
        return PENDING, None, None
    first, vals = None, []
    for r in rows:
        ok, val = pred(r)
        vals.append(val)
        if not ok and first is None:
            first = r["layer"]
    return (PASS if first is None else FAIL), first, vals


def _max(vals):
    v = [x for x in (vals or []) if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return max(v) if v else None


# ---------------------------------------------------------------------------------------------- H
def harness(p1, p2, tests_passed=None):
    out = {}
    t32 = (p1 or {}).get("variants", {}).get("T32", {})
    if "self_tfl" in t32 and "self_tfm" in t32:
        st1, l1, v1 = _layer_check(t32["self_tfl"], lambda r: (r["update_matched"].get("rel", 0) <= SELF_REL and _gap_count(r, TAU_R32) == 0,
                                                               r["update_matched"].get("rel")))
        st2, l2, v2 = _layer_check(t32["self_tfm"], lambda r: (r["moe_out_matched"].get("rel", 0) <= SELF_REL and _gap_count(r, TAU_R32) == 0,
                                                               r["moe_out_matched"].get("rel")))
        out["H1"] = _rule(_all([st1, st2]), tfl_rel_max=_max(v1), tfm_rel_max=_max(v2), first_fail_layer=l1 if l1 is not None else l2)
    else:
        out["H1"] = _rule(PENDING)
    if p1 and p2:
        a, b = p1["inputs"]["sha"], p2["inputs"]["sha"]
        out["H2"] = _rule(PASS if a == b and p2["inputs"].get("sha_phase1") == a else FAIL, phase1=a, phase2=b)
    else:
        out["H2"] = _rule(PENDING)
    fp32 = {n: v for n, v in (p2 or {}).get("variants", {}).items() if v["spec"]["dtype"] == "float32"}
    if fp32:
        bad = []
        for n, v in fp32.items():
            pf = v.get("precision", {})
            if str(v.get("device", "")).startswith("cuda"):
                if pf.get("cuda_matmul_allow_tf32") is not False or pf.get("cudnn_allow_tf32") is not False or pf.get("float32_matmul_precision") != "highest":
                    bad.append(n)
            elif pf.get("float32_matmul_precision") != "highest":
                bad.append(n)
        out["H3"] = _rule(FAIL if bad else PASS, bad=bad)
    else:
        out["H3"] = _rule(PENDING)
    out["H4"] = _rule(PENDING if tests_passed is None else (PASS if tests_passed else FAIL))
    a = t32.get("logits_reconstruction_max_abs")
    b = (p2 or {}).get("logits_reconstruction_T32")
    if a is None or b is None:
        out["H5"] = _rule(PENDING, phase1_max_abs=a, phase2=b)
    else:
        ok = a <= RECON and b["top1_max_abs"] <= RECON and b["argmax_mismatch_nontie"] == 0
        out["H5"] = _rule(PASS if ok else FAIL, phase1_max_abs=a, phase2=b)
    out["n_valid"] = dict(phase1=(p1 or {}).get("inputs", {}).get("n_valid"), v1=1014)
    out["status"] = _all(r["status"] for k, r in out.items() if k.startswith("H"))
    return out


# ---------------------------------------------------------------------------------------------- D
def defect(v, p1):
    """Rules D1 to D5 for one float32 EP variant."""
    out = {}
    tfm, tfl = v.get("tfm"), v.get("tfl")
    st, first, vals = _layer_check(tfm, lambda r: (_gap_count(r, TAU_R32) == 0, _gap_count(r, TAU_R32)))
    out["D1"] = _rule(st, first_fail_layer=first, nontie_mismatches=sum(vals) if vals else None,
                      mismatches_any_gap=sum(r.get("router", {}).get("mismatches", 0) for r in tfm) if tfm else None)
    st, first, vals = _layer_check(tfm, lambda r: (r["moe_out_matched"].get("rel", 0) <= REL32 and r.get("router", {}).get("w_maxdiff_matched", 0) <= W32,
                                                   (r["moe_out_matched"].get("rel"), r.get("router", {}).get("w_maxdiff_matched"))))
    out["D2"] = _rule(st, first_fail_layer=first, rel_max=_max([x[0] for x in vals or []]), w_maxdiff_max=_max([x[1] for x in vals or []]))
    st, first, vals = _layer_check(tfl, lambda r: (r["attn_out"].get("rel", 0) <= REL32 and r["update_matched"].get("rel", 0) <= REL32,
                                                   (r["attn_out"].get("rel"), r["update_matched"].get("rel"))))
    out["D3"] = _rule(st, first_fail_layer=first, attn_rel_max=_max([x[0] for x in vals or []]), update_rel_max=_max([x[1] for x in vals or []]))
    c = (p1 or {}).get("variants", {}).get("T32e", {}).get("logits")
    lv = v.get("logits_vs_T32")
    if c and lv:
        f_c, k_c = c["flips_nontie"], c["kl_mean"]
        fmax, kmax = math.floor(poisson_upper(f_c)), max(KL32, 10 * k_c)
        ok = lv["flips_nontie"] <= fmax and lv["kl_mean"] <= kmax
        out["D4"] = _rule(PASS if ok else FAIL, flips=lv["flips_nontie"], flips_allowed=fmax, kl=lv["kl_mean"], kl_allowed=kmax,
                          control_flips=f_c, control_kl=k_c)
    else:
        out["D4"] = _rule(PENDING)
    st, first, vals = _layer_check(tfm, lambda r: (abs(r["moe_out_matched"].get("bias", 0)) <= BIAS32, r["moe_out_matched"].get("bias")))
    out["D5"] = _rule(st, first_fail_layer=first, abs_bias_max=_max([abs(x) for x in vals or [] if x is not None]))
    comp = {"D1": "router", "D2": "experts or combine", "D5": "experts or combine (bias)", "D3": "attention, rotary, mask or layer wiring",
            "D4": "compounding only"}
    fails = [k for k in ("D1", "D2", "D5", "D3", "D4") if out[k]["status"] == FAIL]
    out["status"] = _all(out[k]["status"] for k in ("D1", "D2", "D3", "D4", "D5"))
    if fails:
        k = fails[0]
        if k == "D3" and (out["D1"]["status"] == FAIL or out["D2"]["status"] == FAIL):
            k = "D1" if out["D1"]["status"] == FAIL else "D2"
        out["component"] = comp[k]
        out["earliest_failing_layer"] = min((out[x]["first_fail_layer"] for x in fails if out[x].get("first_fail_layer") is not None), default=None)
    return out


# ---------------------------------------------------------------------------------------------- M and L
def m1(lv, s):
    if not lv or not s:
        return _rule(PENDING)
    F_e, K_e, F_s, K_s = lv["flips_nontie"], lv["kl_mean"], s["flips_nontie"], s["kl_mean"]
    u = poisson_upper(F_s)
    ok = F_e <= u and K_e <= KL_FACTOR * K_s
    return _rule(PASS if ok else FAIL, F_e=F_e, F_s=F_s, U_F_s=u, K_e=K_e, K_s=K_s, K_ratio=K_e / K_s if K_s else None,
                 symmetric_F_s_le_U_F_e=F_s <= poisson_upper(F_e))


def localize(name, v, p1):
    s16 = (p1 or {}).get("variants", {}).get("S16", {})
    out = {}
    fr = v.get("fr")
    bf16 = v["spec"]["dtype"] == "bfloat16"
    if fr:
        vals = series(fr, "h_out")
        if bf16:
            base = series(s16.get("fr") or [], "h_out")
            thr = [LOC_FACTOR * b for b in base] if len(base) == len(vals) else None
        else:
            thr = [REL32] * len(vals)
        out["fr_rel_series"] = vals
        out["earliest_meaningful_divergence"] = earliest_divergence(vals, thr, PERSIST) if thr else PENDING
        out["first_router_nontie_mismatch"] = first_router_mismatch(fr, TAU_BF16_LOC if bf16 else TAU_R32)
    if bf16 and s16:
        comps = {}
        pairs = (("tfl", "attn_out", lambda r: r["attn_out"].get("rel")), ("tfm", "moe_out", lambda r: r["moe_out"].get("rel")),
                 ("tfm", "router_mismatches", lambda r: r.get("router", {}).get("mismatches")))
        for mode, comp, get in pairs:
            a, b = v.get(mode), s16.get(mode)
            if not a or not b:
                comps[comp] = PENDING
                continue
            worse = [get(x) > LOC_FACTOR * get(y) for x, y in zip(a, b) if get(x) is not None and get(y) is not None]
            frac = sum(worse) / len(worse) if worse else None
            comps[comp] = dict(fraction_layers_worse=frac, flagged=frac is not None and frac >= L2_FRACTION)
        out["L2"] = comps
        if v.get("tfm") and s16.get("tfm"):
            out["L3_bias"] = dict(candidate=[r["moe_out"].get("bias") for r in v["tfm"]], S16=[r["moe_out"].get("bias") for r in s16["tfm"]])
    return out


def evaluate(p1, p2, tests_passed=None):
    p2v = (p2 or {}).get("variants", {})
    res = dict(constants=dict(NEAR_TIE=NEAR_TIE, TAU_R32=TAU_R32, REL32=REL32, W32=W32, BIAS32=BIAS32, KL32=KL32, KL_FACTOR=KL_FACTOR,
                              LOC_FACTOR=LOC_FACTOR, PERSIST=PERSIST, SELF_REL=SELF_REL, RECON=RECON))
    res["H"] = harness(p1, p2, tests_passed)
    res["D"] = {n: defect(v, p1) for n, v in p2v.items() if v["spec"]["dtype"] == "float32"}
    s = (p1 or {}).get("variants", {}).get("S16", {}).get("logits")
    res["M1"] = {n: m1(v.get("logits_vs_T32"), s) for n, v in p2v.items() if v["spec"]["dtype"] == "bfloat16"}
    res["L"] = {n: localize(n, v, p1) for n, v in p2v.items()}
    pv = (p1 or {}).get("variants", {})
    res["backend"] = dict(T32e_vs_T32={k: pv.get("T32e", {}).get("logits", {}).get(k) for k in ("kl_mean", "flips_nontie", "max_abs")},
                          S16e_vs_S16={k: pv.get("S16e", {}).get("logits_vs_S16", {}).get(k) for k in ("kl_mean", "flips_nontie", "max_abs")})
    e16 = p2v.get("ep-bf16-primary", {})
    res["v1_replication_ep_bf16_vs_S16"] = (e16.get("logits_vs_S16") or {}).get("v1_bf16")
    # outcome
    d_need = [n for n in ("ep-fp32-primary", "ep-fp32-round_robin")]
    d_status = _all(res["D"][n]["status"] if n in res["D"] else PENDING for n in d_need)
    mp = res["M1"].get("ep-bf16-primary", _rule(PENDING))
    h = res["H"]
    h_core = _all(h[k]["status"] for k in ("H1", "H2", "H3", "H5"))
    if h_core == FAIL or h["H4"]["status"] == FAIL:
        outcome = "HARNESS-INVALID"
    elif d_status == FAIL:
        outcome = "D-FAIL (implementation defect)"
    elif h_core == PENDING or d_status == PENDING:
        outcome = "PENDING"
    elif mp["status"] == PENDING:
        outcome = "PENDING"
    elif mp["status"] == PASS:
        outcome = "M2 (V1 reference methodology inadequate; no EP defect)" if mp["symmetric_F_s_le_U_F_e"] else \
            "M4 (EP bf16 closer to truth than stock bf16; M2 conclusion applies)"
    else:
        strict = res["M1"].get("ep-bf16strict-primary", _rule(PENDING))
        cause = {PASS: "cuBLAS reduced-precision bf16 reductions", FAIL: "see L1 and L2", PENDING: "strict variant pending"}[strict["status"]]
        outcome = f"M3 (EP bf16 precision deficit, no fp32 defect; cause: {cause})"
    if res["H"]["H4"]["status"] == PENDING and outcome not in ("PENDING", "HARNESS-INVALID"):
        outcome += " [H4 unit tests not supplied to the verdict]"
    res["outcome"] = outcome
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", required=True)
    ap.add_argument("--phase2", required=True)
    ap.add_argument("--tests-passed", choices=["yes", "no"], default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    p1 = json.loads(Path(a.phase1).read_text())
    p2 = json.loads(Path(a.phase2).read_text())
    tp = None if a.tests_passed is None else a.tests_passed == "yes"
    v = evaluate(p1, p2, tp)
    txt = json.dumps(v, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(txt)
    print(json.dumps(dict(outcome=v["outcome"], H=v["H"]["status"], D={k: x["status"] for k, x in v["D"].items()},
                          M1={k: x["status"] for k, x in v["M1"].items()}), indent=1))


if __name__ == "__main__":
    main()
