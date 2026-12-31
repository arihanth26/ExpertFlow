# Next actions

Ordered. Each line names who or what does it.

1. (local) Finish the local smoke run of every block type; fix anything it finds. Command: `python -m expertflow.cli smoke-local`.
2. (local) Submit the packed jobs: `python -m expertflow.cli submit` (Qwen job A, continuation B after A, Mixtral C concurrently). Verify granted TimeLimit and EndTime in `ops/ledger.jsonl`.
3. (cluster, no laptop needed) Job A: stage weights, equivalence, calibration, development stages D, M, A, J, development quality, freeze, sealed pairs, final quality, load curves. Saves after every block.
4. (cluster) Job B: continues unfinished blocks of the same run on the same GPU type. Exits quickly if nothing remains.
5. (local, after jobs) `python -m expertflow.cli status`, then `collect`, `summarize`, `build-site`.
6. (local) If blocks remain after B: `python -m expertflow.cli resume` (bounded to 3 jobs per run; reconciles ledger, scheduler and completed blocks first).
7. (local) Write the final report from `results/summary/` only. No numbers from memory or from the CPU kit.
