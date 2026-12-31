# Next actions

1. (cluster, automatic) Qwen and Mixtral shard waves run in dependency order. Nothing to do while they run.
2. (local) Check progress: `python -m expertflow.cli status`. Failed shards: read runs/<run>/logs/batch-<job>.log.
3. (local) After a wave ends, blocks left undone (time guard, failures): `python -m expertflow.cli resume`
   (resubmits only undone blocks not owned by a live job; at most 3 rounds per model).
4. (local) `collect`, `summarize`, then `build-site` once results exist.
5. (local) Write the final report from results/summary only.
