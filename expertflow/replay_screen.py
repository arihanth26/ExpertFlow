"""Offline V3 CPU screen. Replay the recorded router choices, never the output logits.

All predictive policies share the same historical primary-rank workload, reconstructed
from completed steps. The scores are work/traffic proxies, not milliseconds.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .dispatch import dispatch_np
from .placement import Placement
from .replica_lookup import build_lookup, choose_np
from .v2.core import padded_tables, plan_ref

STATIC = ("primary", "hash", "local", "round_robin", "waterfill")
FORECAST = ("uniform", "last", "ema25", "ema75", "mean4", "mean16", "trend", "knn3")


def forecast(history, name, size, ranks):
    """Predict rank shares using past (batch size, primary load share) and current size."""
    if name not in FORECAST:
        raise ValueError(name)
    if not history or name == "uniform":
        return np.full(ranks, 1 / ranks)
    if name == "last":
        return history[-1][1]
    if name == "trend":
        prev = history[-2][1] if len(history) > 1 else history[-1][1]
        pred = np.maximum(0, 2 * history[-1][1] - prev)
        return pred / pred.sum()
    if name == "knn3":
        pool = sorted(reversed(history[-32:]), key=lambda item: abs(item[0] - size))
        return np.mean([x for _, x in pool[:3]], axis=0)
    if name.startswith("mean"):
        return np.mean([x for _, x in history[-int(name[4:]):]], axis=0)
    alpha = int(name[3:]) / 100
    out = history[0][1]
    for _, x in history[1:]:
        out = alpha * x + (1 - alpha) * out
    return out


def redirect(top, src, placement, pred, margin, local_bias):
    """Reference only. Select an existing copy. Ties and small gains keep primary."""
    table = placement.replica_table()[0][top]
    score = np.where(table < 0, np.inf, pred[table] + local_bias * (table != src[:, None, None]))
    best = score.argmin(axis=2)
    use = score[:, :, 0] - score.min(axis=2) > margin
    return np.take_along_axis(table, np.where(use, best, 0)[..., None], axis=2)[..., 0]


def features(dst, src, top, p):
    if dst.shape != top.shape or np.any((dst < 0) | (dst >= p.R)) or not p.holds()[top, dst].all():
        raise ValueError("invalid replica assignment")
    source = np.broadcast_to(src[:, None], dst.shape)
    remote = source != dst
    load = np.bincount(dst.ravel(), minlength=p.R)
    send = np.bincount(source[remote], minlength=p.R)
    recv = np.bincount(dst[remote], minlength=p.R)
    return int(load.max()), int(max(send.max(), recv.max())), int(remote.sum())


def screen(data, fast=False, observer=None):
    if fast:
        from .fast_predict import Predictor, route_fast
    if data["schema"] != "expertflow-replay/1":
        raise ValueError("unknown replay format")
    arm = data["arms"]["baseline"]
    if arm["dispatch"] != "hash":
        raise ValueError("expected recorded hash baseline")
    ranks = {q["rid"]: q["gpu"] for q in arm["requests"]}
    world, experts, k = data["world"], data["model"]["experts"], data["model"]["top_k"]
    for layer, steps in arm["routes"].items():
        p = Placement(arm["placement_slots"][layer], experts)
        if p.R != world or len(steps) != len(arm["steps"]):
            raise ValueError("inconsistent dimensions")
        tables = [build_lookup(p, rank) for rank in range(world)]
        padded = padded_tables(p)
        history = []
        states = {n: Predictor(n, world) for n in ("ema25", "ema75", "mean4", "mean16")} if fast else {}
        decide = route_fast if fast else redirect
        for i, tokens in enumerate(steps):
            if not tokens:
                continue
            top = np.asarray([r[3] for r in tokens])
            src = np.asarray([ranks[r[0]] for r in tokens])
            if top.shape != (len(src), k) or np.any((top < 0) | (top >= experts)):
                raise ValueError("bad top-k")
            if np.any((src < 0) | (src >= world)):
                raise ValueError("bad source")
            if not np.array_equal(np.bincount(src, minlength=world), arm["steps"][i][3]):
                raise ValueError("source tokens disagree with recorded step")
            table = p.replica_table()[0]
            primary = table[top, 0]
            actual = np.bincount(primary.ravel(), minlength=world) / top.size
            base = dict(scenario=data["scenario"], layer=layer, step=i, tokens=len(src),
                        assignments=top.size, prefill=any(r[1] == 0 for r in tokens))
            for policy in STATIC:
                idx = dispatch_np(policy, top, src, p, step=i)
                dst = table[top, idx]
                if policy == "hash" and not np.array_equal(dst, [r[4] for r in tokens]):
                    raise ValueError("hash reconstruction disagrees with recording")
                peak, port, remote = features(dst, src, top, p)
                if observer is not None:
                    observer(base, policy, dst, src, top, p)
                yield dict(**base, policy=policy, peak=peak, port=port, remote=remote, tv=None)
            dst = np.empty_like(top)
            for rank in np.unique(src):
                mask = src == rank
                ids = top[mask]
                ti = np.arange(len(ids))[:, None]
                idx = choose_np(tables[rank], ids, ti, i)
                dst[mask] = table[ids, idx]
            peak, port, remote = features(dst, src, top, p)
            if observer is not None:
                observer(base, "lookup", dst, src, top, p)
            yield dict(**base, policy="lookup", peak=peak, port=port, remote=remote, tv=None)
            counts = np.zeros((world, experts), dtype=np.int64)
            np.add.at(counts, (src[:, None], top), 1)
            for kind in ("alloc_local", "alloc_global"):
                for rank in np.unique(src):
                    mask = src == rank
                    ref = plan_ref(kind, top[mask].ravel(), rank, world, p.S, k, *padded, C=counts)
                    dst[mask] = ref["dst"].reshape(-1, k)
                peak, port, remote = features(dst, src, top, p)
                if observer is not None:
                    observer(base, kind, dst, src, top, p)
                yield dict(**base, policy=kind, peak=peak, port=port, remote=remote, tv=None)
            for name in FORECAST:
                pred = states[name].prediction if name in states else forecast(history, name, len(src), world)
                tv = float(np.abs(pred - actual).sum() / 2)
                for suffix, margin, bias in (("load", 0, 0), ("guard", 0.05, 0.10)):
                    dst = decide(top, src, p, pred, margin, bias)
                    peak, port, remote = features(dst, src, top, p)
                    if observer is not None:
                        observer(base, f"{name}_{suffix}", dst, src, top, p)
                    yield dict(**base, policy=f"{name}_{suffix}", peak=peak, port=port, remote=remote, tv=tv)
            for state in states.values():
                state.observe(actual)
            history.append((len(src), actual))


def aggregate(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault((r["scenario"], r["policy"]), []).append(r)
    for (scenario, policy), items in grouped.items():
        ref = grouped[scenario, "primary"]
        def totals(block):
            return np.array([sum(x[key] for x in block) for key in ("peak", "port", "remote")])
        peak, port, remote = map(int, totals(items))
        b_peak, b_port, _ = totals(ref)
        out = dict(scenario=scenario, policy=policy, layer_steps=len(items),
                   assignments=sum(x["assignments"] for x in items), peak_sum=peak, port_sum=port,
                   remote=remote, mean_tv=None if items[0]["tv"] is None else np.mean([x["tv"] for x in items]))
        for weight in (0, 0.25, 1, 4):
            out[f"proxy_ratio_w{weight}"] = (peak + weight * port) / (b_peak + weight * b_port)
        yield out


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=Path("site/data/replay"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fast", action="store_true", help="Use incremental predictors and optional CPU kernels")
    args = parser.parse_args()
    rows = []
    for name in ("single", "burst", "stream"):
        data = json.loads((args.replay / f"{name}.json").read_text(encoding="utf-8"))
        if data["scenario"] != name:
            raise ValueError("mismatched scenario")
        rows.extend(screen(data, fast=args.fast))
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "screen.csv", list(aggregate(rows)))
    write_rows(args.out / "steps.csv", rows)


if __name__ == "__main__":
    main()
