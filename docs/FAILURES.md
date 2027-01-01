# Defects, failures and corrections

Every defect that affected a run, a result file or a published artifact, with its correction. Raw evidence is kept.

## Reporting: gate input flags (fixed 2026-12-31, reporting only)

- Defect: `pairs_for_gate` built `samples_ok` as `int(count_ok and p99_b and p99_c)`. Python's `and` returns its last
  operand, so the column held the candidate P99 latency (for example 339) instead of 0 or 1. `lab/gate.py` correctly
  rejected the file (`ValueError: Flags must be 0 or 1`). The committed snapshot bb491fe published that error.
- Second defect: with an incomplete sealed set, every class was silently truncated to the smallest class
  (15 valid pairs became 6), and the gate was run on that subset.
- Correction: explicit 0/1 flags through `bool()`; timing values must be finite and strictly positive or the pair is
  excluded with a recorded reason; the predeclared primary comparison (all 30 sealed pairs, 10 per class) is never
  truncated; incomplete evaluations produce `status: pending` or `incomplete` with the missing and excluded pairs
  listed; a balanced subset is reported only as a labeled secondary analysis. Absolute paths are stripped from stored
  tool output. Regression tests: `tests/test_report.py`. No thresholds changed; no GPU rerun needed.

## Selection: identical diagnostic challenger (fixed before any sealed result was used)

- The first freeze picked `D32-primary` as the diagnostic challenger, which equals the static baseline, making the
  sealed comparison an A/A test. Those A/A blocks are archived (`blocks-aa/`) and serve only as a null check. The rule
  now requires the challenger to differ from the baseline; the rerun selected round-robin replica dispatch.

## Quality: lockstep drain (fixed in release ee66d5baeeb70000)

- `zip(range(n), lockstep_forward(...))` stopped consuming the generator after a rank's own last batch, so ranks with
  fewer batches left the loop while others still issued collectives. The full MMLU block hung until the NCCL watchdog
  fired. Fixed with `enumerate`. The HellaSwag final block, which used the same code, completed because every rank had
  the same number of batches; its item count is 7685 per arm.

## Equivalence: stock reference not computed (rerun)

- The first Qwen equivalence run skipped the stock reference because `device_map` needs the `accelerate` package,
  which the cluster environment lacked. The block was rerun with a CPU bf16 reference (the model does not fit one
  48 GB slice). The superseded record is kept.

## Scheduler and hardware incidents (no effect on results)

- 16-hour jobs exceeded the QOS cap of 960 GPU-minutes per job and could never start; replanned as short shards.
- run.sbatch counted every GPU on a shared node; MIG slices needed one UUID per rank and the NCCL multi-rank flag.
- One Blackwell card had an uncorrectable ECC error; its node is excluded.

## Data preparation

- HellaSwag record ids were built from the upstream `ind` field, which is not unique: the final split holds 8035 rows
  but 7685 distinct ids. The scorer collects results in a mapping keyed by id, so each duplicated id is scored once.
  V1 HellaSwag final results therefore cover 7685 items rather than 8035. Both arms of every comparison see the same
  7685 ids, so the paired comparison is unaffected; the absolute accuracy is over that subset. The V1 prepared data is
  frozen and is not regenerated. From V2 on, ids include the row index and preparation fails on any duplicate id.

## V2 scheduling and environment incidents

- The first V2 Wave A jobs (2026-12-31 12:05 Eastern) failed within minutes: Triton writes its compile cache to
  `~/.triton` by default and the cluster home quota was full, so every block that compiled a kernel failed with
  "Disk quota exceeded". Calibration (no Triton) succeeded. The dependent Wave B jobs could never start, and the
  failure was noticed only about nine hours later. Fix: every job script now puts XDG, Triton, Inductor and
  extension caches on node-local disk; the jobs were resubmitted and ran. Completed blocks were kept.
- The A0 NCCL probe launched 8 tasks without a per-task CPU count, inheriting the job's 32 CPUs per task; the
  microbenchmark passed an index-less CUDA device to `set_device`. Both fixed (commit 655a027) and rerun.
- The large-memory CPU nodes for the correctness Phase 1 reference were in maintenance or full for over nine hours.
  It ran on a Blackwell GPU node instead (CPU computation; one MIG slice held for the allocation) and finished in
  six minutes.
- B-screen-4 (job 8156458) failed after 38 seconds: its rendezvous port (fixed at 20000 plus the job id mod 20000)
  was already in use on the shared Blackwell node (`EADDRINUSE`). No block had started, so nothing was lost but
  queue time. Fix: the V2 launchers now ask the OS for a free port in the batch step (`EF_MASTER_PORT`). The rerun
  (job 8158307) uses release `v2-dispatch-9eef361-p1`, a copy of the release the other B jobs used in which only
  `slurm/run.sbatch` changed; the Python code is byte-identical.
- The first V2-C preparation job (8158695) wrote the freeze draft, then failed while building the fresh pool: the
  pool builder read the prepared prompts with `str.splitlines()`, which also splits on U+2028 and similar separators
  that occur inside some prompts, so a JSON record was cut. The engine's own loader (`expertflow/io.py`) splits on
  newlines only and was unaffected, so no V1 or V2 workload was misread. Fix: the builder uses the same loader. The
  freeze draft was kept as written (selection made before the failure); the rerun uses release
  `v2-dispatch-655a027-p2`, which differs from `-p1` only in `expertflow/v2/fresh_data.py`.
