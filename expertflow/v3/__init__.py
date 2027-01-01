"""ExpertFlow V3 engine work (opt-in; V1 and V2 code paths and defaults are unchanged).

Modules:
  plans_fc  runner plans for the fixed-capacity execution path (expertflow/fixedcap.py): equivalence,
            decode phase profile and matched timed comparisons on development data.
  fc_gpu    GPU smoke checks: fixedcap equivalence on NCCL, CUDA graph capture of a decode MoE layer,
            and a one-layer microbenchmark with Qwen3-30B-A3B-shaped random weights.
"""
