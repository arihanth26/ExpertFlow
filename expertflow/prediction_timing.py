"""Run paired CPU timings and exact forecast + destination checks on GitHub demo traces."""
from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .fast_predict import Predictor, native, route_fast
from .placement import Placement
from .replay_screen import forecast, redirect

NAMES = ("ema25", "ema75", "mean4", "mean16")


def load_cases(root):
    for name in ("single", "burst", "stream"):
        data = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
        arm = data["arms"]["baseline"]
        ranks = {q["rid"]: q["gpu"] for q in arm["requests"]}
        for layer, steps in arm["routes"].items():
            p = Placement(arm["placement_slots"][layer], data["model"]["experts"])
            table = p.replica_table()[0]
            events = []
            for batch in steps:
                if not batch:
                    continue
                top = np.asarray([r[3] for r in batch])
                src = np.asarray([ranks[r[0]] for r in batch])
                share = np.bincount(table[top, 0].ravel(), minlength=p.R) / top.size
                events.append((top, src, share))
            yield name, layer, p, events


def check(cases, name):
    n = nr = 0
    for scenario, layer, p, events in cases:
        history = []
        state = Predictor(name, p.R)
        for top, src, share in events:
            before = forecast(history, name, len(top), p.R)
            after = state.prediction
            if before.tobytes() != after.tobytes():
                raise AssertionError((name, scenario, layer, n))
            n += 1
            for margin, bias in ((0., 0.), (0.05, 0.10)):
                a = redirect(top, src, p, before, margin, bias)
                b = route_fast(top, src, p, after, margin, bias)
                np.testing.assert_array_equal(a, b)
                nr += a.size
            history.append((len(top), share))
            state.observe(share)
    return dict(predictions=n, destinations=nr)


def run(cases, name, fast, route, samples=None):
    # Timing includes initialization, forecast reads and history updates.
    # Inputs are already materialized. No device transfer or telemetry is assumed.
    begin = perf_counter_ns()
    for _, _, p, events in cases:
        if fast:
            state = Predictor(name, p.R)
        else:
            history = []
        for top, src, share in events:
            if samples is not None:
                tick = perf_counter_ns()
            pred = state.prediction if fast else forecast(history, name, len(top), p.R)
            if route:
                (route_fast if fast else redirect)(top, src, p, pred, 0.05, 0.10)
            if fast:
                state.observe(share)
            else:
                history.append((len(top), share))
            if samples is not None:
                samples.append(perf_counter_ns() - tick)
    return (perf_counter_ns() - begin) / 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=Path("site/data/replay"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("at least two pairs")
    cases = list(load_cases(args.replay))
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(native=native is not None, python=platform.python_version(), numpy=np.__version__, machine=platform.machine(),
                  pairs=args.pairs, checks={}, timing=[])
    raw = []
    for name in NAMES:
        report["checks"][name] = check(cases, name)
        n = report["checks"][name]["predictions"]
        for route in (False, True):
            kind = "predict_and_guard" if route else "predict"
            for f in (False, True):
                run(cases, name, f, route)
            times = [[], []]
            samples = [[], []]
            for i in range(args.pairs):
                for f in (bool(i % 2), not bool(i % 2)):
                    elapsed = run(cases, name, f, route) / n
                    times[f].append(elapsed)
                    raw.append((name, kind, i, "fast" if f else "original", elapsed))
            for i in range(4):
                for f in (bool(i % 2), not bool(i % 2)):
                    run(cases, name, f, route, samples[f])
            a, b = map(np.asarray, times)
            row = dict(predictor=name, scope=kind, original_us=float(np.median(a)),
                       fast_us=float(np.median(b)), median_pair_speedup=float(np.median(a / b)),
                       faster_pairs=int((a > b).sum()))
            for j, label in enumerate(("original", "fast")):
                row[label + "_step_us"] = dict(zip(("p50", "p90", "p95", "p99"),
                                                     (np.percentile(samples[j], [50, 90, 95, 99]) / 1000).tolist()))
            report["timing"].append(row)
            print(name, kind, round(row["original_us"], 3), round(row["fast_us"], 3), row["faster_pairs"], flush=True)
    with (args.out / "paired.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("predictor", "scope", "pair", "implementation", "us_per_layer_step"))
        writer.writerows(raw)
    (args.out / "timings.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
