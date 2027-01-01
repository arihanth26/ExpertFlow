# V3 handoff integration record

The V3 handoff bundle (CPU research, prototypes, benchmark and release fixes, based on public main fe09440) was
integrated on branch `v3`, which starts from the V2 integration branch. Nothing in it is a GPU measurement.

## Verification

- All 22 bundle files match `SHA256SUMS`. The three recorded replay traces in `site/data/replay/` match
  `evidence/inputs.sha256`, so the inputs are unchanged.
- Each patch was read before it was applied: no network access, no subprocess use except the optional C build
  (`tools/build_predict_cpu.py`, which compiles `expertflow/_predict_cpu.c` with `-fno-fast-math -ffp-contract=off`).
  The C source validates dtype, layout, shape and every index, and preserves first-index ties and strict margins as in
  the NumPy reference. The build output is ignored by git and is only built on cluster CPU nodes.
- Patch 05's main claim was checked independently: `transformers>=5.25` declares `requires_python >=3.11`, and the
  public CI jobs for Python 3.10 fail at installation.

## Patches

| Patch | Commit | Notes |
|---|---|---|
| 01 bench | 754cdef | Stream-integrity checks, unmeasured requests stay in the SLO denominator, multi-target rescoring CLI |
| 02 replay | eb4e572 | CPU replay screen, local-first replica lookup prototype (opt-in, not registered as a live policy), lookup timing tool |
| 03 predict | e2352ab | Incremental EMA and window-mean predictors with an optional native C reference |
| 04 audit | dd13742 | Bench `--preflight` and `--expert-load`, worker-rank exit, batch failure checks, exact dispatch bounds, whole-expert maps. One hunk expected a trailing blank line missing here; applied with that context line removed |
| 05 release | cff6048 | Python 3.11 and 3.12 only, sealed V1 shown as completed and rejected, ULP tolerance on the untouched layer of one negative-control test (the corrupted layer must still exceed 1e-4 and fail D2) |

## Reproduction on cluster CPU (Intel Xeon 6972P, Python 3.11.16, NumPy 2.3.5, GCC 11.5)

- Handoff unit suites: 31 tests passed (preflight 6, rescore 9, prediction timing 5, replay 7, audit 4).
- `replay_screen`: `screen.csv` and `steps.csv` byte-identical to the bundle evidence; the fast path equals the
  reference path byte for byte.
- `dispatch_audit`: `bounds_steps.csv` byte-identical. `bounds.csv`: all 234 rows and every integer column identical;
  632 floating-point cells differ in the last one or two digits (for example 0.9569293001664317 against
  0.9569293001664315). This is summation-order rounding on a different CPU, not a change in any bound, so `check.sh`
  stops at its byte comparison but the result is reproduced.
- Native predictors (`native: true`): all 2,848 predictions and 305,408 destination choices match the reference.
  Per-step timings here: EMA25 36.4 to 0.46 microseconds, EMA75 36.4 to 0.46, Mean4 5.1 to 1.0, Mean16 6.7 to 1.0
  (median of 16 paired runs). These are CPU reference timings of an offline tool, not engine or serving speedups.
- Full suite after integration: 269 passed, 12 skipped; packaging 5 passed; site data tests passed; ruff clean on the
  committed tree.

## How the findings are used

- The replay result (waterfill within about 0.8 percent of the exact minimum summed peak; local and lookup reach the
  minimum remote count but activate more slots) and the V2 decode profile (about 65 percent of a MoE layer is
  communication; the count exchange is mostly waiting and a host synchronization) both point at execution overhead
  rather than balance. V3 therefore builds a synchronization-free fixed-capacity execution path, where count-free
  choices such as the lookup table and whole-expert maps cost a table gather (branch `v3-engine`).
- The CPU predictors stay offline references. They are not placed in the GPU path; any GPU predictor must be
  measured end to end, including statistics collection, communication and synchronization, before it is enabled.
- Lookup timing and the Torch parity test run once per hardware type in the GPU validation job.
