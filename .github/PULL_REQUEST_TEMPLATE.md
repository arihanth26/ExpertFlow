## Summary

<!-- What does this change and why? Link the issue it addresses. -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Performance work (include measurements below)
- [ ] Documentation
- [ ] Refactoring or tooling

## How was this tested?

<!-- Commands you ran and their results. State the hardware for anything that ran on GPUs. -->

- [ ] `ruff check .`
- [ ] `python -m pytest -m "not gpu"`
- [ ] `python -m pytest tests/test_dist.py` (if the distributed layer, dispatch or placement changed)
- [ ] GPU tests (`python -m pytest -m gpu`) on: <!-- hardware -->

## Correctness and claims

- [ ] Dispatch and placement changes keep the logical expert choice and weights unchanged (tested against the CPU reference)
- [ ] Any performance claim includes hardware, model and revision, workload, number of matched sets and paired statistics
- [ ] No predeclared evaluation rule, threshold or `lab/gate.py` was changed
- [ ] No weights, datasets, raw results, credentials or local paths are committed

## Documentation

- [ ] Docs updated where behavior changed
- [ ] `CHANGELOG.md` entry under `Unreleased`
