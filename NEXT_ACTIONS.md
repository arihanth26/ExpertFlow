# Next actions

1. V1: wait for f2-05..08; then `python -m expertflow.cli collect && python -m expertflow.cli summarize` with the fixed
   reporter, verify gate.json status and pairs.csv, push corrected summaries as a new commit.
2. Correctness: run the CPU fp32/bf16 stock reference job as soon as the v2-diag scripts pass CPU tests and the decision
   rules are committed; then the GPU EP comparison.
3. V2-A: topology probe, profiling and microbenchmarks on the first full-GPU type that can start.
4. Integrate v2-sdk, v2-server, v2-oss, v2-dispatch, v2-diag into v2; run the full CPU suite on PACE; then site.
5. Release candidate v0.1.0rc1 prepared locally; no PyPI publication and no GitHub release without authorization.
