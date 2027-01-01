"""Offline bounds and active-expert sensitivity for the recorded Qwen workload."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .replay_screen import screen, write_rows
from .v2.core import CostParams, _costs
from .whole_expert import make_map


def peak_floor(allowed):
    """Exact minimum integer peak for unit assignments with arbitrary eligible ranks.

    With capacity b per rank, Hall's condition on duplicated rank slots requires
    demand restricted to each rank subset S to be <= b*|S|. The subset zeta
    transform counts restricted demand. This is offline only, exponential in ranks.
    """
    n, ranks = allowed.shape
    if not 1 <= ranks <= 12 or not allowed.any(axis=1).all():
        raise ValueError("expected 1..12 ranks and at least one eligible rank per assignment")
    if not n:
        return 0
    mask = allowed.astype(np.int64) @ (1 << np.arange(ranks))
    counts = np.bincount(mask, minlength=1 << ranks)
    for i in range(ranks):
        block = counts.reshape(-1, 2, 1 << i)
        block[:, 1] += block[:, 0]
    return max((int(v) + i.bit_count() - 1) // i.bit_count() for i, v in enumerate(counts) if i)


def bounds(p, top, src):
    allowed = p.holds()[top.ravel()]
    senders = np.repeat(src, top.shape[1])
    here = allowed[np.arange(len(senders)), senders]
    forced = allowed.copy()
    forced[here] = False
    forced[np.flatnonzero(here), senders[here]] = True
    return peak_floor(allowed), peak_floor(forced), int((~here).sum())


def rank_features(dst, src, top, p):
    source = np.broadcast_to(src[:, None], dst.shape)
    cross = source != dst
    remote_in = np.bincount(dst[cross], minlength=p.R)
    remote_out = np.bincount(source[cross], minlength=p.R)
    tok = np.bincount(dst.ravel(), minlength=p.R)
    occupied = np.zeros((p.R, p.num_experts), dtype=bool)
    occupied[dst, top] = True
    return tok, occupied.sum(axis=1), remote_in, remote_out


def profiles(path):
    if path:
        raw = json.loads(path.read_text(encoding="utf-8"))
        keys = ("a_slot_us", "b_tok_us", "c_remote_us")
        if not all(np.isfinite(raw[k]) and raw[k] >= 0 for k in keys) or not any(raw[k] for k in keys):
            raise ValueError("need nonnegative, nonzero cost profile")
        return {"provided": CostParams.from_dict(raw)}
    return {"default_prior": CostParams(), "traffic_prior": CostParams(c_remote_us=5.0),
            "token_prior": CostParams(a_slot_us=0., b_tok_us=1., c_remote_us=0.)}


def audit(data, params):
    floors, rows = {}, []
    states = {}

    def observe(base, policy, dst, src, top, p):
        key = base["layer"], base["step"]
        if key not in floors:
            floors[key] = bounds(p, top, src)
        peak, constrained, remote = floors[key]
        details = rank_features(dst, src, top, p)
        tok, active, rin, _ = details
        if tok.max() < peak or rin.sum() < remote or (rin.sum() == remote and tok.max() < constrained):
            raise AssertionError("invalid assignment bound")
        row = dict(**base, policy=policy, peak=int(tok.max()), min_peak=peak,
                   min_peak_at_min_remote=constrained, remote=int(rin.sum()), min_remote=remote,
                   max_active=int(active.max()), active=int(active.sum()))
        for name, cp in params.items():
            row[name] = float(_costs(cp, *details).max())
        rows.append(row)
        if policy == "primary":
            layer = base["layer"]
            if layer not in states:
                states[layer] = [make_map(p), np.zeros(p.num_experts), 0, None]
            flat, counts, seen, frozen = states[layer]
            observe(base, "whole_uniform", flat[top], src, top, p)
            # Use the uniform map while collecting the first eight completed steps.
            chosen = flat if frozen is None else frozen
            observe(base, "whole_prefix8", chosen[top], src, top, p)
            if seen < 8:
                counts[np.unique(top)] += 1
                states[layer][2] += 1
                if seen + 1 == 8:
                    states[layer][3] = make_map(p, counts + 1)


    for _ in screen(data, observer=observe):
        pass
    return rows


def summarize(rows, params):
    groups = defaultdict(list)
    for r in rows:
        for phase in ("all", "with_prefill" if r["prefill"] else "decode_only"):
            groups[r["scenario"], phase, r["policy"]].append(r)
    for (scenario, phase, policy), items in groups.items():
        base = groups[scenario, phase, "primary"]
        out = dict(scenario=scenario, phase=phase, policy=policy, steps=len(items))
        for k in ("peak", "min_peak", "min_peak_at_min_remote", "remote", "min_remote", "active", "max_active"):
            out[k] = sum(r[k] for r in items)
        out["peak_optimal_steps"] = sum(r["peak"] == r["min_peak"] for r in items)
        for name in params:
            a, b = sum(r[name] for r in base), sum(r[name] for r in items)
            out[name + "_ratio"] = b / a if a else None
            out[name + "_budget_per_layer"] = (a - b) / len(items)
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=Path("site/data/replay"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cost-json", type=Path, help="flat V2 CostParams JSON, matching hardware only")
    args = parser.parse_args()
    params = profiles(args.cost_json)
    rows = []
    for name in ("single", "burst", "stream"):
        raw = json.loads((args.replay / f"{name}.json").read_text(encoding="utf-8"))
        if raw["scenario"] != name:
            raise ValueError("unexpected replay")
        rows.extend(audit(raw, params))
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "bounds.csv", list(summarize(rows, params)))
    write_rows(args.out / "bounds_steps.csv", rows)
    (args.out / "profiles.json").write_text(json.dumps({k: v.to_dict() for k, v in params.items()}, indent=2))


if __name__ == "__main__":
    main()
