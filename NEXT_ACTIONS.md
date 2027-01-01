# Next actions

Updated 2027-01-01 00:05 US Eastern (10:35 India).

1. When B-screen-4 (8158307) ends: the chained job 8158448 writes and submits B-expand, then the freeze job (freeze,
   fresh pool, finalize, V2-C submission). Check each stage's ledger line and the freeze selection.
2. Analyze V2-B with repeats (paired by set, geometric mean ratios with bootstrap intervals); commit via
   `python -m expertflow.v2.export` (scrubbed) and regenerate site data.
3. SDK, server, examples and handoff lookup timing on full GPUs: job 8158523. Record results in docs and RELEASE_CHECKLIST.
4. Merge agent branches into v3 after review and PACE CI: v3-engine, v3-baseline, v3-site3, v3-paper.
5. Submit the V3 engine development comparison (fixedcap vs V1/V2 primary) on Blackwell, then on full H100/H200.
6. External baseline campaign (vLLM) on full GPUs with matched settings.
7. Mixtral V2/V3 check; hardware generalization on full GPUs with P2P recorded.
8. Freeze V3 rules before any fresh held-out V3 evaluation.
9. Push to main only after full CI passes on v3 (push to main is authorized; Pages, PyPI and releases are not).
