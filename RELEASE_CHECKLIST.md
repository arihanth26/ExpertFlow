# Release checklist: v0.1.0

Target: 2027-01-04 23:59 India Standard Time (13:29 US Eastern). Nothing here publishes anything by itself: pushing,
tagging, GitHub releases and PyPI uploads need an explicit decision by the maintainer.

Legend: `[x]` done and verified, `[ ]` open, `[~]` partly done (see note).

## 1. Legal and provenance

- [x] `LICENSE` is the verbatim Apache License 2.0 text
- [x] `NOTICE` and `THIRD_PARTY_NOTICES.md` list included code, website assets, dependencies, models and datasets
- [ ] Maintainer confirms the research kit's `lab/gate.py` and `lab/test_gate.py` may be released under Apache-2.0
- [ ] Website engineer confirms every asset vendored under `site/` is listed in `THIRD_PARTY_NOTICES.md`
- [x] No model weights, prepared datasets or raw result records are tracked (see `docs/RELEASE_AUDIT.md`)
- [ ] Decide the PyPI distribution name: `expertflow` is already taken on PyPI by an unrelated project (see
      `docs/installation.md`). Rename the distribution (for example `expertflow-moe`) before any upload

## 2. Repository audit

- [x] Scan tracked files for secrets, private paths, cluster user names, node names and e-mail addresses
- [ ] Regenerate `results/summary/qwen-*/gate.json` with the fixed reporter (the committed copy contains an absolute
      local path inside a stored error message); see `docs/RELEASE_AUDIT.md`
- [ ] Re-run the audit on the final release commit (all merged branches)

## 3. Code and tests

- [~] All workstream branches merged into the release branch without conflicts (a trial octopus merge of
      expertflow-v3, v2-sdk, v2-server, v2-diag, v2-dispatch and v2-oss on 2026-12-31 had no conflicts; 151 CPU tests passed)
- [~] `ruff check .` passes (passes on v2-oss; the trial merge had 7 unused-import or unused-variable errors in new
      modules: api.py, diagnostics/phase1.py, v2/core.py, tests/test_api.py, tests/test_diagnostics.py)
- [~] `mypy` passes on `expertflow/api_types.py` (yes) and the public modules (no: 35 Optional-narrowing errors in
      api.py and server/ in the trial merge; the CI step is advisory until fixed)
- [ ] `python -m pytest -m "not gpu"` passes on Python 3.10, 3.11 and 3.12 (CI)
- [ ] `tests/test_dist.py` (gloo, 1, 2, 4 ranks) passes
- [ ] GPU tests pass on the tested hardware, or are reported as not run
- [ ] Numerical correctness: equivalence verdicts for every model in `results/summary/*/equivalence.json` reviewed

## 4. Packaging

- [ ] Version in `expertflow/_version.py` set to `0.1.0` (currently `0.1.0rc1`)
- [x] `python -m build` produces a wheel and sdist; `tests/test_packaging.py` passes (PACE CPU, Python 3.11)
- [ ] Fresh virtual environment: `pip install dist/*.whl`, `expertflow version`, `ef --help`
- [ ] Clean clone install: `pip install -e ".[dev]"` and the CPU quick start in `README.md` work as written
- [ ] Container recipe builds on a machine with Docker (not verified by the release engineer, who had no Docker host)

## 5. Results and claims

- [ ] Sealed evaluation status stated exactly as in `results/summary/` (complete, pending, or incomplete)
- [ ] Every number in `README.md`, the docs and the website traces to a file in `results/summary/`
- [ ] No claim of production readiness or of a speedup that the gate did not accept
- [ ] Known limitations in `docs/limitations.md` match the final results

## 6. Documentation and website

- [ ] All links in `README.md` and `docs/` resolve (including the API, CLI, quick start, server and benchmarking docs)
- [ ] `CHANGELOG.md`: move `Unreleased` items under `0.1.0` with the release date
- [ ] `CITATION.cff` version and date updated
- [ ] GitHub Pages workflow and site build verified by the website engineer

## 7. Release (maintainer only)

- [ ] Tag `v0.1.0` on the release commit
- [ ] Push branch and tag
- [ ] Create the GitHub release with notes from `CHANGELOG.md` and the built wheel and sdist attached
- [ ] Optional: upload to PyPI under the chosen distribution name (needs a decision on the name first)
