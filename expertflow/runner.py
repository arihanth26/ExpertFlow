"""Execute a plan of experiment blocks inside one allocation, across all ranks.

Launch one process per GPU (srun or torchrun). Rank 0 writes results atomically to
<run_dir>/blocks/<block_id>.json and records progress in <run_dir>/progress.json; completed
blocks are skipped on resume after their hash is validated. Before each block the remaining
allocation time is compared with the block's estimate plus a safety margin; SIGUSR1 (scheduler
warning) stops new blocks and in-progress serving runs at the next step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from . import metrics as M
from . import placement as pl
from . import quality as Q
from . import workloads as W
from .controller import CostModel, PlacementController, choose_interval
from .engine import Engine, Request
from .ep import EPContext
from .telemetry import PowerSampler

STOP = {"flag": False, "why": ""}


def _on_usr1(*_):
    STOP["flag"], STOP["why"] = True, "SIGUSR1"


def sha_json(o):
    if isinstance(o, dict):
        o = {k: v for k, v in o.items() if k != "est_s"}
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def code_hash(root=Path(__file__).parent):
    h = hashlib.sha256()
    for p in sorted(root.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    for p in sorted(root.glob("*/*.py")):  # subpackages (v2, kernels); absent in V1 releases, so V1 hashes are unchanged
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Runner:
    def __init__(self, plan, run_dir, model_path, data_dir, deadline):
        self.plan, self.run_dir, self.model_path, self.data_dir = plan, Path(run_dir), model_path, data_dir
        self.deadline = deadline
        self.rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
        self.world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
        self.local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
        from datetime import timedelta
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local)
            self.device = torch.device("cuda", self.local)
            self.mig = os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("MIG-")
            try:
                pr = torch.cuda.get_device_properties(self.device)
                self.pci_bus_id = f"{pr.pci_domain_id:08X}:{pr.pci_bus_id:02X}:{pr.pci_device_id:02X}.0"
            except Exception:  # older torch without PCI fields
                self.pci_bus_id = None
            if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("MIG-"):
                # MIG slices of one physical GPU share a PCI bus id; NCCL needs this to accept them as separate ranks
                os.environ.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
            dist.init_process_group("nccl", device_id=self.device, timeout=timedelta(minutes=int(os.environ.get("EF_NCCL_TIMEOUT_MIN", "20"))))
        else:  # local CPU smoke tests
            self.device = torch.device("cpu")
            dist.init_process_group("gloo", timeout=timedelta(minutes=10))
        self.ctx = EPContext(self.rank, self.world, self.device)
        self.log_path = self.run_dir / f"logs/rank{self.rank}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.calib_dir = self.run_dir / "calib"
        self.model = None
        self.cur_arm = None
        self.code = code_hash()
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_path)

    def log(self, *a):
        msg = f"{time.strftime('%H:%M:%S')} r{self.rank} " + " ".join(map(str, a))
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")
        if self.rank == 0:
            print(msg, flush=True)

    # ------------------------------------------------------------------ helpers
    def remaining_s(self):
        return self.deadline - time.time()

    def agree_stop(self, need_s):
        """All ranks agree to stop if any is short of time or got the warning signal."""
        flag = torch.tensor([float(STOP["flag"] or self.remaining_s() < need_s)], device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def bcast_obj(self, obj):
        lst = [obj]
        dist.broadcast_object_list(lst, 0)
        return lst[0]

    def gather_obj(self, obj):
        out = [None] * self.world
        dist.all_gather_object(out, obj)
        return out

    def load(self, extra):
        from transformers import AutoConfig, AutoTokenizer
        from . import model as mdl
        cfg = AutoConfig.from_pretrained(self.model_path)
        self.E = mdl.num_experts(cfg)
        self.layers = mdl.moe_layer_ids(cfg)
        self.extra = extra
        base = {l: pl.uniform(self.E, self.world, extra) for l in self.layers}
        t = time.time()
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model, self.moe, self.config = mdl.build(self.model_path, self.ctx, base, dtype=dtype)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dist.barrier()
        self.load_s = time.time() - t
        self.tok = AutoTokenizer.from_pretrained(self.model_path)
        self.engine = Engine(self.model, self.moe, self.ctx, self.config, max_batch=self.plan.get("max_batch", 16),
                             pad_id=self.tok.pad_token_id or 0)
        self.expert_bytes = 3 * cfg.hidden_size * (getattr(cfg, "moe_intermediate_size", None) or cfg.intermediate_size) * 2
        self.cur_arm = dict(placement="uniform", extra=extra, policy="primary")
        self.log("model loaded", f"{self.load_s:.1f}s", mdl.resident_bytes(self.model, self.moe))

    # ------------------------------------------------------------------ placements
    def calib_counts(self):
        p = self.calib_dir / "counts.npy"
        return np.load(p) if p.exists() else None

    def target_placements(self, kind, extra):
        counts = self.calib_counts()
        out, labels = {}, {}
        for i, l in enumerate(self.layers):
            if kind == "uniform" or counts is None:
                out[l], labels[l] = pl.uniform(self.E, self.world, extra), "uniform"
            elif kind == "prefix":
                out[l], labels[l] = pl.greedy_replicate(counts[i], self.world, extra), "prefix-fit greedy replication"
            elif kind == "eplb":
                out[l], labels[l] = pl.eplb(counts[i], self.world, extra)
            elif kind == "peak":
                peak = np.load(self.calib_dir / "peak.npy")
                out[l], labels[l] = pl.greedy_replicate(peak[i], self.world, extra), "peak-load-only"
            else:
                raise ValueError(kind)
        return out, sorted(set(labels.values()))

    def apply_arm(self, arm):
        """Install placement (real weight transfer, untimed) and dispatch policy for an arm."""
        extra = arm.get("extra", self.extra)
        kind = arm.get("placement", "uniform")
        info = {}
        if kind != "keep":
            S_new = pl.slots_per_rank(self.E, self.world, extra)
            if S_new != self.moe[self.layers[0]].S:
                self.log("reloading model for budget", extra)
                del self.model, self.moe, self.engine
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.load(extra)
            targets, labels = self.target_placements(kind, extra)
            moved = 0
            for l in self.layers:
                cur = self.moe[l].placement
                new = pl.align_slots(cur, targets[l])
                if new.key() != cur.key():
                    staged, inf = self.moe[l].stage(new)
                    if staged is None:
                        raise RuntimeError(f"placement install failed on layer {l}")
                    self.moe[l].commit(staged)
                    moved += inf["copies"]
            info = dict(placement_labels=labels, copies_installed=moved)
        kw = dict(policy=arm.get("policy", "primary"), info=arm.get("info", "global"), rounds=arm.get("rounds", 8),
                  sparse_threshold=arm.get("sparse_threshold", 0))
        if "v2" in arm:  # opt-in V2 dispatch (policy="v2"); V1 arms never carry this field
            from .v2.profile_run import resolve_v2
            kw["v2"] = resolve_v2(self, arm["v2"])
        # opt-in fixed-capacity execution (arm fields exec="fixedcap", fixedcap={...}); every other arm resets to "ep"
        kw["exec"], kw["fixedcap"] = arm.get("exec", "ep"), arm.get("fixedcap")
        for m in self.moe.values():
            m.set_policy(**kw)
            m.count_acc = None
        self.engine.controller = None
        c = arm.get("controller")
        if c:
            cost = CostModel.from_json((self.calib_dir / "cost.json").read_text()) if (self.calib_dir / "cost.json").exists() else CostModel(expert_bytes=self.expert_bytes)
            H = c.get("H", "auto")
            if H == "auto" or isinstance(H, str):
                hj = json.loads((self.calib_dir / "interval.json").read_text()) if (self.calib_dir / "interval.json").exists() else {"H": 32}
                mult = {"auto": 1, "half": 0.5, "double": 2}.get(H, 1) if isinstance(H, str) else 1
                H = max(1, int(round(hj["H"] * mult)))
            self.engine.controller = PlacementController(self.moe, self.ctx, cost, H, preset=c.get("preset", "conservative"),
                                                         mode=c.get("mode", "active"), max_moves=c.get("max_moves", 4))
            info["H"] = H
        self.cur_arm = arm
        return info

    # ------------------------------------------------------------------ serving
    def serve(self, reqs, profile=False, record_routes=False, slo=None, warm=True):
        if warm:
            wreq = [Request(f"warm-{i}", "warm", 0.0, reqs[i % len(reqs)].prompt_ids[:64], 8, i % self.world) for i in range(self.world * 2)]
            ctrl, self.engine.controller = self.engine.controller, None
            self.engine.run(wreq)
            self.engine.controller = ctrl
        self.ctx.profile = profile
        ps = PowerSampler(self.local, pci_bus_id=self.pci_bus_id, mig=self.mig).start() if self.device.type == "cuda" else PowerSampler(-1)
        dl = time.monotonic() + max(self.remaining_s() - self.plan.get("margin_s", 600), 30)
        r = self.engine.run(reqs, deadline=dl, record_routes=record_routes, stop_fn=lambda: STOP["flag"])
        r["energy"] = ps.stop()
        self.ctx.profile = False
        if self.engine.controller is not None:
            r["controller_log"] = self.engine.controller.log
        allr = self.gather_obj(r)
        return allr

    def summarize(self, allr, slo=None):
        s = M.summarize_run(allr, slo=slo, hidden=self.config.hidden_size)
        en = [x["energy"] for x in allr]
        if all(e.get("available") for e in en):
            J = sum(e.get("joules_counter", e["joules_sampled"]) for e in en)
            s["energy"] = dict(joules=J, kwh=J / 3.6e6, j_per_out_tok=J / max(s["output_tokens"], 1), tok_per_j=s["output_tokens"] / J,
                               source="nvml counter" if all("joules_counter" in e for e in en) else "nvml sampled power",
                               max_gap_s=max(e["max_gap_s"] for e in en))
        else:
            s["energy"] = dict(available=False, reason=[e.get("reason") for e in en if not e.get("available")][:1])
        s["gpu_hours"] = s["elapsed_s"] * self.world / 3600
        s["gpu_h_per_m_out"] = s["gpu_hours"] / max(s["output_tokens"], 1) * 1e6
        ctl = allr[0].get("controller_log")
        if ctl:
            s["controller"] = dict(decisions=len(ctl), moves=sum(1 for d in ctl for x in d["layers"] if x.get("applied")),
                                   proposed=sum(len(d["layers"]) for d in ctl), plan_ms=M.describe([d["plan_ms"] for d in ctl]),
                                   control_ms=M.describe([d["control_ms"] for d in ctl]),
                                   bytes=sum(x.get("bytes_in", 0) for d in ctl for x in d["layers"]),
                                   stage_ms=M.describe([x["stage_ms"] for d in ctl for x in d["layers"] if "stage_ms" in x]))
        return s

    def raw_samples(self, allr):
        s = M.request_samples([q for rr in allr for q in rr["requests"]])
        return {k: np.asarray(v, np.float32).round(3).tolist() for k, v in s.items() if k in ("ttft", "e2e", "tpot", "itl", "queue")}

    def build_reqs(self, b):
        rate = b.get("rate")
        if isinstance(rate, str):
            cap = json.loads((self.calib_dir / "capacity.json").read_text())["req_s"]
            rate = cap * float(rate.replace("cap", "")) / 100
        reqs = W.build(b["scenario"], b["split"], b["seed"], b["n"], self.world, self.tok, self.data_dir, rate_per_s=rate,
                       out_len=tuple(b.get("out_len", (64, 192))), dwell=b.get("dwell", 32))
        return reqs, rate

    # ------------------------------------------------------------------ blocks
    def block_set(self, b):
        """A matched set: every arm serves the same workload; order randomized per set."""
        reqs, rate = self.build_reqs(b)
        wh = W.workload_hash(reqs)
        slo = None
        if (self.calib_dir / "slo.json").exists():
            slo = json.loads((self.calib_dir / "slo.json").read_text())["default"]
        arms = b["arms"]
        rng = np.random.default_rng(int(sha_json([b["id"]])[:8], 16))
        order = list(rng.permutation(len(arms)))
        out = dict(workload_hash=wh, rate_req_s=rate, order=[arms[i]["name"] for i in order], arms={})
        for i in order:
            arm = arms[i]
            if self.agree_stop(60):
                out["incomplete"] = True
                break
            info = self.apply_arm(arm)
            allr = self.serve(reqs, profile=b.get("profile", False), slo=slo)
            s = self.summarize(allr, slo=slo)
            s["arm"], s["setup"] = arm, info
            if b.get("keep_raw", True):
                s["raw"] = self.raw_samples(allr)
            if allr[0].get("controller_log") is not None:
                s["controller_log"] = allr[0]["controller_log"]
            if b.get("profile"):
                s["calib_rows"] = M.calibration_rows(allr).round(5).tolist()
            out["arms"][arm["name"]] = s
            self.log(b["id"], arm["name"], f"elapsed={s['elapsed_s']:.2f}s", f"out_tok_s={s['out_tok_s']:.0f}",
                     f"itl_p99={s['itl'].get('p99')}", f"imb_mean={s.get('moe', {}).get('imbalance', {}).get('mean')}")
        return out

    def block_equivalence(self, b):
        """Stock HF single-GPU reference vs EP model under each dispatcher, teacher forced."""
        from transformers import AutoModelForCausalLM
        n, L = b.get("n_seqs", 8), b.get("seq_len", 256)
        reqs, _ = self.build_reqs(dict(scenario="natural", split="calibration", seed=7, n=n, out_len=(8, 8)))
        seqs = [r.prompt_ids[:L] for r in reqs]
        ids, mask = Q._pad(seqs)
        out = dict(n_seqs=n, seq_len=L)
        ref = None
        if self.rank == 0 and b.get("stock_reference", True):
            try:
                t = time.time()
                dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
                sdev = self.device
                if self.device.type == "cuda":
                    # the unmodified model must fit one device; a MIG slice may be too small, so fall back to a
                    # bf16 reference on this rank's CPU (same dtype, independent kernels), recorded below
                    need = sum(f.stat().st_size for f in Path(self.model_path).glob("*.safetensors")) * 1.10
                    if torch.cuda.mem_get_info(self.device)[0] < need:
                        sdev = torch.device("cpu")
                        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
                out["stock_device"] = str(sdev)
                # no device_map: that path requires `accelerate`, which the cluster environment does not have
                hf = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=dt)
                if sdev.type != "cpu":
                    hf = hf.to(sdev)
                hf.eval()
                with torch.no_grad():
                    pos = (mask.cumsum(1) - 1).clamp(min=0).to(sdev)
                    ref = hf(input_ids=ids.to(sdev), attention_mask=mask.to(sdev), position_ids=pos).logits
                ref = ref[mask.bool().to(sdev)].to("cpu", torch.bfloat16)
                del hf
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                out["stock_load_s"] = time.time() - t
            except Exception as e:
                out["stock_reference_error"] = repr(e)[:500]
        dist.barrier()
        if self.model is None:
            self.load(b.get("extra", self.plan.get("extra", 16)))
        res = {}
        base = None
        variants = b.get("policies", ["primary", "hash", "round_robin", "local", "waterfill", "greedy"])
        for pol in ["primary", "primary_repeat"] + variants:
            name = pol
            self.apply_arm(dict(placement="keep", policy=pol.replace("_repeat", "")))
            batches = [(ids, mask)] if pol != "primary_repeat" else [(ids[i:i + 1], mask[i:i + 1]) for i in range(n)]
            if self.rank != 0:
                batches = []
            got = []
            for (bi, bm), lg in Q.lockstep_forward(self.engine, batches):
                got.append(lg[bm.bool().to(self.device)].to("cpu", torch.bfloat16))
            if self.rank == 0:
                cand = torch.cat(got)
                if pol == "primary":
                    base = cand
                    if ref is not None:
                        res["ep_primary_vs_stock_hf"] = Q.logits_agreement(ref, cand)
                elif pol == "primary_repeat":
                    res["noise_floor_primary_batch1_vs_batched"] = Q.logits_agreement(base, cand)
                else:
                    res[f"{pol}_vs_ep_primary"] = Q.logits_agreement(base, cand)
            dist.barrier()
        out["agreement"] = res
        # deterministic generation agreement on demo prompts and calibration prompts
        demo = [("R1", "Explain why the sky looks blue."), ("R2", "Write a Python function that removes duplicate names."),
                ("R3", "A train travels 120 km in two hours. What is its average speed?"), ("R4", "Translate 'See you tomorrow' into Spanish.")]
        greqs = []
        for i, (rid, text) in enumerate(demo):
            t_ = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            greqs.append(Request(rid, "demo", 0.0, self.tok(t_, add_special_tokens=False).input_ids, 64, i % self.world))
        greqs += [Request(r.rid, r.cls, 0.0, r.prompt_ids, 64, r.rank) for r in reqs]
        gens = {}
        for pol in variants + ["primary_rebatched"]:
            self.apply_arm(dict(placement="keep", policy=pol.replace("_rebatched", "")))
            rq = greqs if pol != "primary_rebatched" else \
                [Request(r.rid, r.cls, r.arrival, r.prompt_ids, r.out_len, (r.rank + 1) % self.world) for r in greqs]
            allr = self.serve(rq, warm=False)
            gens[pol] = {q["rid"]: q["tokens"] for rr in allr for q in rr["requests"]}
        g0 = gens["primary"]
        # primary_rebatched: same policy, requests moved to other ranks, so batch composition changes. It is the
        # generation noise floor: greedy decoding locks in the first bf16 near-tie flip and diverges from there.
        out["generation"] = {pol: dict(exact_sequences=sum(gens[pol][k] == g0[k] for k in g0), n=len(g0),
                                       token_agreement=float(np.mean([np.mean(np.array(gens[pol][k]) == np.array(g0[k])) for k in g0])))
                             for pol in gens}
        out["demo_text"] = {k: self.tok.decode(v, skip_special_tokens=True) for k, v in g0.items() if k.startswith("R")}
        return out

    DEMO_PROMPTS = [
        ("R1", "Explain why the sky looks blue."), ("R2", "Write a Python function that removes duplicate names."),
        ("R3", "A train travels 120 km in two hours. What is its average speed?"), ("R4", "Translate 'See you tomorrow' into Spanish."),
        ("R5", "Give three tips for keeping houseplants healthy."), ("R6", "What is 17 times 23?"),
        ("R7", "Write a haiku about morning coffee."), ("R8", "Explain what a hash table is in two sentences."),
        ("R9", "List the planets in order from the Sun."), ("R10", "Write a SQL query that counts rows in a table named orders."),
        ("R11", "Why do leaves change color in autumn?"), ("R12", "Convert 5 kilometers to miles."),
        ("R13", "Suggest a name for a friendly robot."), ("R14", "Write a JavaScript function that reverses a string."),
        ("R15", "What causes ocean tides?"), ("R16", "Summarize the water cycle in one sentence."),
    ]

    def block_demo(self, b):
        """Self-authored public demo prompts, recorded with routes for the Inside ExpertFlow replay."""
        scen = {"single": [("R1", 0.0)], "burst": [("R1", 0.0), ("R2", 0.25), ("R3", 0.5), ("R4", 0.75)],
                "stream": [(f"R{i}", 0.15 * (i - 1)) for i in range(1, 17)]}
        text = dict(self.DEMO_PROMPTS)
        out = dict(prompts=text, scenarios={})
        for name, arrivals in scen.items():
            reqs = []
            for i, (rid, t) in enumerate(arrivals):
                ids = self.tok(self.tok.apply_chat_template([{"role": "user", "content": text[rid]}], tokenize=False,
                                                              add_generation_prompt=True), add_special_tokens=False).input_ids
                reqs.append(Request(rid, "demo", t, ids, b.get("out_len", 40), i % self.world))
            res = {}
            for arm in b["arms"]:
                self.apply_arm(arm)
                allr = self.serve(reqs, record_routes=True, warm=True)
                ev = dict(requests=[], routes=[], steps=[], layers=[])
                for rr in allr:
                    for q in rr["requests"]:
                        ev["requests"].append(dict(rid=q["rid"], rank=q["rank"], arrival=q["arrival"], admitted=q["admitted"],
                                                   token_times=q["token_times"], tokens=q["tokens"],
                                                   pieces=self.tok.convert_ids_to_tokens(q["tokens"]),
                                                   text=self.tok.decode(q["tokens"], skip_special_tokens=True)))
                    for x in rr["routes"]:
                        ev["routes"].append(dict(rank=rr["rank"], step=x["step"], layer=x["layer"], topk=x["topk"].tolist(), dst=x["dst"].tolist()))
                    ev["steps"] += [dict(rank=rr["rank"], step=st, t=t, ms=ms, phase=ph, tokens=nt) for (st, t, ms, ph, nt) in rr["steps"]]
                    ev["layers"] += [dict(rank=rr["rank"], step=int(r_[0]), layer=int(r_[1]), recv=int(r_[3])) for r_ in rr["layers"]]
                prompt_pieces = {r.rid: self.tok.convert_ids_to_tokens(r.prompt_ids) for r in reqs}
                ev["prompt_pieces"] = prompt_pieces
                ev["placement"] = {int(l): self.moe[l].placement.slots.tolist() for l in self.layers}
                res[arm["name"]] = ev
            out["scenarios"][name] = res
        return out

    def block_calibrate(self, b):
        """Routing counts, cost-model fit, migration bandwidth, persistence, H, SLOs, capacity."""
        if self.model is None:
            self.load(b.get("extra", self.plan.get("extra", 16)))
        out = {}
        counts = np.zeros((len(self.layers), self.E))
        series = []
        rows = []
        cap = None
        for sc in b.get("scenarios", ["fixed", "shift"]):
            spec = dict(scenario=sc, split="calibration", seed=b.get("seed", 1), n=b.get("n", 256), rate=None)
            reqs, _ = self.build_reqs(spec)
            for pol, place in (("primary", "uniform"), ("round_robin", "uniform")):
                self.apply_arm(dict(placement=place, policy=pol))
                for m in self.moe.values():
                    m.count_acc = torch.zeros(self.E, dtype=torch.long, device=self.device)
                allr = self.serve(reqs, profile=True, record_routes=False)
                c = torch.stack([self.moe[l].count_acc for l in self.layers]).double()
                dist.all_reduce(c)
                counts += c.cpu().numpy()
                rows.append(M.calibration_rows(allr))
                s = self.summarize(allr)
                out[f"{sc}/{pol}"] = {k: s[k] for k in ("elapsed_s", "out_tok_s", "req_s", "ttft", "tpot", "itl", "moe")}
                if sc == "fixed" and pol == "primary":
                    cap = dict(req_s=s["req_s"], out_tok_s=s["out_tok_s"], elapsed_s=s["elapsed_s"])
        # per-step series for persistence and peak: short traced run with record_routes on a shift scenario
        reqs, _ = self.build_reqs(dict(scenario="shift", split="calibration", seed=2, n=b.get("n_trace", 128), rate=None))
        self.apply_arm(dict(placement="uniform", policy="primary"))
        allr = self.serve(reqs, record_routes=True, warm=False)
        per = {}
        for rr in allr:
            for x in rr["routes"]:
                key = (x["step"], x["layer"])
                per.setdefault(key, np.zeros(self.E))
                np.add.at(per[key], x["topk"].ravel(), 1)
        steps = sorted({k[0] for k in per})
        lidx = {l: i for i, l in enumerate(self.layers)}
        S = np.zeros((len(steps), len(self.layers), self.E))
        for (st, l), v in per.items():
            S[steps.index(st), lidx[l]] = v
        peak_step = S.sum(2).argmax(0)
        peak = np.stack([S[peak_step[i], i] for i in range(len(self.layers))])
        # demand persistence: lag at which the hot-set overlap (top 16) between steps falls below 0.5
        def overlap(a, b_, k=16):
            return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b_)[:k])) / k
        pers = []
        for lag in (1, 2, 4, 8, 16, 32, 64, 128):
            v = [overlap(S[t, i], S[t + lag, i]) for t in range(0, max(len(steps) - lag, 0), 4) for i in range(0, len(self.layers), 6)]
            pers.append((lag, float(np.mean(v)) if v else None))
        rows = np.concatenate(rows) if rows else np.zeros((0, 5))
        # migration calibration: stage real copies of increasing size on one layer, then restore
        migr = []
        l0 = self.layers[len(self.layers) // 2]
        base = self.moe[l0].placement
        rng = np.random.default_rng(3)
        for nmove in (1, 2, 4, 8):
            s = base.slots.copy()
            done = 0
            for _ in range(200):
                if done >= nmove:
                    break
                r1, r2 = rng.choice(self.world, 2, replace=False)
                j1, j2 = rng.integers(0, base.S, 2)
                a, c_ = s[r1, j1], s[r2, j2]
                if a < 0 or c_ < 0 or a in s[r2] or c_ in s[r1]:
                    continue
                s[r1, j1], s[r2, j2] = c_, a
                done += 2
            new = pl.Placement(s, self.E)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            dist.barrier()
            t = time.perf_counter()
            staged, inf = self.moe[l0].stage(new)
            self.moe[l0].commit(staged)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            dist.barrier()
            ms = (time.perf_counter() - t) * 1e3
            per_rank = np.zeros(self.world)
            for (r, j, e, src) in pl.slot_moves(base, new):
                if src != r:
                    per_rank[r] += self.expert_bytes
            migr.append((per_rank.max(), ms, inf["copies"], inf["transient_bytes"]))
            staged, _ = self.moe[l0].stage(base)
            self.moe[l0].commit(staged)
        cost = CostModel(expert_bytes=self.expert_bytes).fit(rows, np.array(migr)[:, :2] if migr else None)
        # interval H: typical per-step saving of a rebalanced map on the shift trace, vs measured copy stall
        sav = []
        half = len(steps) // 2
        for i in range(len(self.layers)):
            if half < 4:
                break
            early, late = S[:half, i].mean(0), S[half:, i].mean(0)
            curp = pl.greedy_replicate(early + 1e-3, self.world, self.extra)
            newp = pl.align_slots(curp, pl.greedy_replicate(late + 1e-3, self.world, self.extra))
            sav.append((cost.predict(curp, late) - cost.predict(newp, late), cost.migration_ms(curp, newp)[0]))
        sav = np.array(sav) if sav else np.zeros((0, 2))
        pos = sav[sav[:, 0] > 0] if len(sav) else sav
        per_step_saving = float(np.median(pos[:, 0])) if len(pos) else 0.0
        move_ms = float(np.median(pos[:, 1])) if len(pos) else float(cost.copy_fixed_ms)
        persist = next((lag for lag, v in pers if v is not None and v < 0.5), 128)
        H, note = choose_interval(move_ms, per_step_saving, persist)
        if self.rank == 0:
            self.calib_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.calib_dir / "counts.npy", counts)
            np.save(self.calib_dir / "peak.npy", peak)
            atomic_write(self.calib_dir / "cost.json", cost.to_json())
            atomic_write(self.calib_dir / "interval.json", json.dumps(dict(H=H or 64, static_preferred=H is None, note=note,
                                                                            per_step_saving_ms=per_step_saving, move_ms=move_ms,
                                                                            persistence_lag_steps=persist)))
            atomic_write(self.calib_dir / "capacity.json", json.dumps(cap))
            tt = out.get("fixed/primary", {})
            slo = dict(default=dict(ttft_ms=None, tpot_ms=None), grid={})
            # SLOs are fixed later from the open-loop calibration run in block 'calib_load'
            atomic_write(self.calib_dir / "slo.json", json.dumps(slo))
        dist.barrier()
        out.update(cost=json.loads(cost.to_json()), migration=[dict(bytes_max_rank=a, ms=b_, copies=c_, transient=d) for a, b_, c_, d in migr],
                   persistence=pers, H=H, H_note=note, per_step_saving_ms=per_step_saving, move_ms=move_ms, capacity=cap,
                   counts_total=float(counts.sum()))
        return out

    def block_calib_load(self, b):
        """Open-loop calibration at a fraction of capacity to derive the SLO sensitivity grid."""
        reqs, rate = self.build_reqs(dict(scenario="stable", split="calibration", seed=3, n=b.get("n", 256), rate=b.get("rate", "cap50")))
        self.apply_arm(dict(placement="uniform", policy="primary"))
        allr = self.serve(reqs)
        s = M.request_samples([q for rr in allr for q in rr["requests"]])
        p50_ttft, p50_tpot = float(np.median(s["ttft"])), float(np.median(s["tpot"]))
        grid = {f"x{m}": dict(ttft_ms=p50_ttft * m, tpot_ms=p50_tpot * m) for m in (1.25, 1.5, 2, 3)}
        slo = dict(default=grid["x2"], grid=grid, source="calibration split, stable scenario at 50% of measured capacity; 2x median (sensitivity grid)")
        if self.rank == 0:
            atomic_write(self.calib_dir / "slo.json", json.dumps(slo))
        dist.barrier()
        return dict(rate_req_s=rate, slo=slo, ttft=M.describe(s["ttft"]), tpot=M.describe(s["tpot"]))

    def block_freeze(self, b):
        """Automatic, predeclared selection on development blocks only. Writes frozen.json."""
        from .select import freeze
        out = None
        if self.rank == 0:
            out = freeze(self.run_dir, self.plan, b)
            atomic_write(self.run_dir / "frozen.json", json.dumps(out, indent=1, default=str))
        dist.barrier()
        return self.bcast_obj(out)

    def block_select_d(self, b):
        from .select import select_dispatch
        out = None
        if self.rank == 0:
            out = select_dispatch(self.run_dir)
            atomic_write(self.run_dir / "selectD.json", json.dumps(out, indent=1, default=str))
        dist.barrier()
        return self.bcast_obj(out)

    def resolve_arms(self, b):
        """Resolve 'frozen:<name>' arms and '@D' (Stage D winner) fields from earlier blocks."""
        arms = b.get("arms", [])
        needs_d = any(isinstance(a, dict) and "@D" in json.dumps(a) for a in arms)
        if not needs_d and not any(isinstance(a, str) for a in arms):
            return b
        b = dict(b)
        new = []
        sd = json.loads((self.run_dir / "selectD.json").read_text()) if needs_d else None
        fz = json.loads((self.run_dir / "frozen.json").read_text()) if any(isinstance(a, str) for a in arms) else None
        for a in arms:
            if isinstance(a, str):
                new.append(fz["arms"][a.split(":", 1)[1]])
                b["frozen_hash"] = fz["hash"]
                continue
            a = dict(a)
            if a.get("policy") == "@D":
                a.update(sd["arm"])
            if a.get("extra") == "@D":
                a["extra"] = sd["budget"]
            new.append(a)
        b["arms"] = new
        if sd is not None:
            b["selectD"] = dict(budget=sd["budget"], selected=sd["selected"])
        return b

    def block_quality(self, b):
        out = {}
        tasks = b.get("tasks", {})
        for arm in b["arms"]:
            self.apply_arm(arm)
            r = {}
            if "mmlu" in tasks:
                r["mmlu"] = Q.mmlu(self.engine, self.tok, self.data_dir, b["split"], tasks["mmlu"])
            if "hellaswag" in tasks:
                r["hellaswag"] = Q.hellaswag(self.engine, self.tok, self.data_dir, b["split"], tasks["hellaswag"])
            if "wikitext2" in tasks:
                r["wikitext2"] = Q.wikitext_ppl(self.engine, self.tok, self.data_dir, limit_windows=tasks["wikitext2"])
            if "gsm8k" in tasks:
                prompts = Q.gsm8k_prompts(self.tok, self.data_dir, b["split"], tasks["gsm8k"])
                reqs = [Request(rid, "gsm8k", 0.0, ids, b.get("gsm8k_max_new", 256), i % self.world) for i, (rid, ids, _) in enumerate(prompts)]
                allr = self.serve(reqs, warm=False)
                gold = {rid: g for rid, _, g in prompts}
                gen = {q["rid"]: self.tok.decode(q["tokens"], skip_special_tokens=True) for rr in allr for q in rr["requests"]}
                r["gsm8k"] = {k: int(Q.gsm8k_extract(v) == gold[k]) for k, v in gen.items()}
            out[arm["name"]] = r
            self.log(b["id"], arm["name"], {k: (np.mean(list(v.values())) if isinstance(v, dict) and k != "wikitext2" else v) for k, v in r.items() if k != "hellaswag"})
        names = [a["name"] for a in b["arms"]]
        a0, a1 = names[0], names[-1]
        comp = {}
        if "mmlu" in tasks:
            comp["mmlu_acc_pp"] = Q.paired_diff(out[a0]["mmlu"], out[a1]["mmlu"])
        if "hellaswag" in tasks:
            comp["hellaswag_acc_pp"] = Q.paired_diff({k: v[0] for k, v in out[a0]["hellaswag"].items()}, {k: v[0] for k, v in out[a1]["hellaswag"].items()})
            comp["hellaswag_accnorm_pp"] = Q.paired_diff({k: v[1] for k, v in out[a0]["hellaswag"].items()}, {k: v[1] for k, v in out[a1]["hellaswag"].items()})
        if "gsm8k" in tasks:
            comp["gsm8k_em_pp"] = Q.paired_diff(out[a0]["gsm8k"], out[a1]["gsm8k"])
        if "wikitext2" in tasks:
            p0, p1 = out[a0]["wikitext2"]["ppl"], out[a1]["wikitext2"]["ppl"]
            comp["wikitext2_ppl_rel"] = dict(base=p0, cand=p1, rel=p1 / p0 - 1, tokens=out[a0]["wikitext2"]["tokens"])
        verdict = {}
        for k, v in comp.items():
            mg = Q.MARGINS.get(k)
            if mg is None:
                continue
            if k == "wikitext2_ppl_rel":
                verdict[k] = "noninferior" if v["rel"] <= mg else "inferior"
            else:
                verdict[k] = "noninferior" if v["ci"][0] > mg else ("inferior" if v["ci"][1] < mg else "inconclusive")
        verdict["humaneval_pass1"] = "unavailable: code execution requires an authorized sandbox"
        return dict(per_arm={a: {k: (dict(mean=float(np.mean([x if not isinstance(x, (list, tuple)) else x[0] for x in v.values()])), n=len(v)) if k != "wikitext2" else v)
                                 for k, v in r.items()} for a, r in out.items()},
                    paired=comp, margins=Q.MARGINS, verdict=verdict, items=out if b.get("keep_items", True) else None)

    # ------------------------------------------------------------------ main loop
    def run(self):
        # Several shard jobs may share one run directory concurrently. A block counts as done when its own
        # result file (written atomically, status ok) carries this block's hash; each shard keeps its own
        # progress file, so no file is read-modified-written by two jobs.
        plan_hash = sha_json(self.plan)
        self.prog_path = self.run_dir / f"progress-{plan_hash[:12]}.json"
        prog = json.loads(self.prog_path.read_text()) if self.prog_path.exists() else {"done": {}, "events": []}
        for b in self.plan["blocks"]:
            bid = b["id"]
            bpath = self.run_dir / "blocks" / f"{bid}.json"
            if bpath.exists():
                try:
                    d = json.loads(bpath.read_text())
                except ValueError:
                    d = {}
                if d.get("status") == "ok" and d.get("block_hash") == sha_json(b):
                    prog["done"].setdefault(bid, dict(sha256=hashlib.sha256(bpath.read_bytes()).hexdigest(), status="ok", reused=True))
                    continue
            need = b.get("est_s", 600) * self.plan.get("est_factor", 1.5) + self.plan.get("margin_s", 600)
            if self.agree_stop(need):
                self.log("stopping before", bid, "remaining_s", int(self.remaining_s()), "need_s", int(need), STOP["why"])
                prog["events"].append(dict(t=time.time(), event="stop_before", block=bid, remaining_s=self.remaining_s()))
                break
            if b["type"] not in ("equivalence", "freeze") and self.model is None:
                self.load(self.plan.get("extra", 16))
            t = time.time()
            self.log("start", bid)
            bb = b
            try:
                bb = self.resolve_arms(b)
                fn = getattr(self, "block_" + b["type"], None)
                if fn is None and b["type"].startswith("v2_"):  # V2 block types live in expertflow/v2/profile_run.py
                    from .v2 import profile_run as _v2
                    fn = (lambda f: (lambda x: f(self, x)))(getattr(_v2, "block_" + b["type"]))
                if fn is None:
                    raise AttributeError(f"unknown block type {b['type']}")
                res = fn(bb)
                status = "ok" if not (isinstance(res, dict) and res.get("incomplete")) else "partial"
            except Exception:
                res, status = dict(error=traceback.format_exc()[-4000:]), "failed"
                self.log("FAILED", bid, res["error"])
                if b.get("critical"):
                    self._save(bid, b, res, status, t, plan_hash, prog, bb)
                    raise
            self._save(bid, b, res, status, t, plan_hash, prog, bb)
        dist.barrier()

    def _save(self, bid, b, res, status, t, plan_hash, prog, resolved=None):
        if self.rank == 0:
            rec = dict(block_id=bid, block=b, resolved=resolved if resolved is not b else None, block_hash=sha_json(b), plan_hash=plan_hash, code_hash=self.code, status=status,
                       started=t, seconds=time.time() - t, host=os.uname().nodename, world=self.world,
                       gpu=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu", model=self.plan.get("model"), result=res)
            path = self.run_dir / "blocks" / f"{bid}.json"
            if status in ("failed", "partial"):
                path = self.run_dir / "blocks" / f"{bid}.{status}.{int(t)}.json"
            atomic_write(path, json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            if status == "ok":
                prog["done"][bid] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seconds=rec["seconds"], status=status)
            prog["events"].append(dict(t=time.time(), event=status, block=bid, seconds=rec["seconds"]))
            atomic_write(self.prog_path, json.dumps(prog, indent=1))
        dist.barrier()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--deadline", type=float, required=True, help="epoch seconds when the allocation ends")
    a = ap.parse_args()
    import faulthandler
    faulthandler.register(signal.SIGUSR2, file=open(Path(a.run_dir) / f"stacks-{os.environ.get('RANK', '0')}.txt", "a"), all_threads=True)
    signal.signal(signal.SIGUSR1, _on_usr1)
    signal.signal(signal.SIGTERM, _on_usr1)
    plan = json.loads(Path(a.plan).read_text())
    r = Runner(plan, a.run_dir, a.model_path, a.data_dir, a.deadline)
    try:
        r.run()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
