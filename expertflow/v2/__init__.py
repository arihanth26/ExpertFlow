"""ExpertFlow V2: dispatch-cost research code (opt-in; V1 code paths are unchanged).

Modules:
  core        NumPy references: integer one-pass allocation, fused assignment/packing, dispatch tables,
              cost model, stale/EMA count state. Every device implementation is tested against these.
  budget      replica budget and memory accounting.
  workloads_v2 development-split workload mixes (domain skew, drift, rank-split stress, labeled synthetic).
  microbench  dispatch-decision microbenchmarks (JSON).
  topology    GPU topology / interconnect / NCCL probe (JSON).
  profile_run runner block executors for profiled and timed V2 runs.
  plans_v2    V2 runner plans (Wave A, Wave B).
"""
