# Release audit: v0.1.0 candidate

Audit date: 2026-12-31. Scope: every tracked file on the open-source branch, plus a trial merge of all workstream
branches committed at the time of the audit (166 tracked files), so that files added by other workstreams were also
checked. Re-run this audit on the final release commit (see `RELEASE_CHECKLIST.md`).

## Method

1. Pattern scan of every tracked text file for: absolute user paths (`/Users/`, `/home/`, `/storage/`), cluster user
   names and home directory names, compute node names (`atl1-` prefix), cluster login hosts, e-mail addresses, API
   tokens (Hugging Face `hf_`, GitHub `ghp_`, OpenAI-style `sk-`, AWS `AKIA`), private key headers, and
   environment-specific interpreter paths.
2. File type and size scan: model weights (`.safetensors`, `.bin`, `.pt`), arrays (`.npz`, `.npy`), datasets
   (`.parquet`, `.jsonl` outside tests), archives, images, and any file over 1 MB.
3. Content review of result summaries for per-item evaluation answers, prompts, completions and host names.
4. License review of every dataset in `data/manifest.json` and of the included research kit file.
5. Review of `.gitignore` coverage for private and large outputs.

## Findings

| # | Severity | Finding | Location | Action |
|---|---|---|---|---|
| 1 | Resolved (summaries regenerated with the sanitizing reporter) | A stored error message contains an absolute local path including the local user name (`/Users/<user>/Downloads/...`) | `results/summary/qwen-779f909bdab24e00/gate.json` (`stderr` field) | The reporter already strips paths (`report._sanitize`, fixed in commit abfbbf9). The committed file predates the fix. Regenerate it with `ef summarize` (owner: results and reporting workstream). Not hand-edited here, to keep result files produced only by the tools |
| 2 | Low | Cluster login host, Slurm account and QOS names appear as an example | `expertflow/cli.py` module docstring | Acceptable: no user name (the example uses `<you>`). Optional: replace with placeholders such as `<login host>` |
| 3 | Low | Cluster-specific interpreter path `$HOME/venv-vllm/bin/python` (an environment name, no user name) | `slurm/run.sbatch`, `slurm/pilot.sbatch`, `slurm/smoke-cpu.sbatch`, `expertflow/cli.py` (`doctor`) | Acceptable for research scripts; documented in `docs/configuration.md` that users must edit the Slurm scripts. Optional: make the interpreter a variable (`EF_PY`) |
| 4 | Low | Slurm `--account` and `--qos` lines name the cluster's allocation | `slurm/*.sbatch` | Acceptable (no personal data). Documented as site-specific |
| 5 | Info | Job IDs, partition names and GPU models in status files and the V1 manifest | `PROJECT_STATUS.md`, `EXPERIMENT_STATUS.md`, `docs/V1-MANIFEST.json` | Acceptable: no user names or node names. Host names in result summaries are anonymized (`node-xxxxxx`) |
| 6 | Info | `Dockerfile` contains `/home/expertflow`, the container user's home directory | `Dockerfile` | Not a private path |
| 7 | Info | Model completions for four project-authored demo prompts are stored | `results/summary/*/equivalence.json` (`demo_text`) | Acceptable: the prompts were written for this project and the models are Apache-2.0. No benchmark items or answers |

No secrets, tokens, private keys, e-mail addresses (other than GitHub no-reply commit identities), cluster user names
or compute node names were found in tracked files.

### Large and binary files

No binary files are tracked. The largest tracked file is `results/summary/qwen-779f909bdab24e00/metrics.csv`
(about 0.6 MB). No model weights, routing traces, prepared datasets or raw result records are tracked.
`.gitignore` excludes `data/raw/`, `data/prepared/`, `results/raw/`, `ops/remote.json`, `ops/commands.log`,
`ops/ledger.jsonl` and other operational files.

### Evaluation answers and restricted data

- Raw per-block records (which contain per-item answers and host names) are not tracked; only summaries are.
- Quality summaries (`quality.json`, `quality_dev.json`) hold accuracies, item counts, paired differences and
  confidence intervals only.
- `data/manifest.json` holds repository names, revisions, file names, licenses, SHA-256 hashes and counts; no dataset
  text.
- Plans hold block parameters and hashes; no prompt text.

## Licensing review

| Item | License | Redistribution of derived summary tables |
|---|---|---|
| Dolly 15k | CC-BY-SA-3.0 | Not blocked: summaries contain statistics, not dataset content. Share-alike applies only if dataset text is redistributed |
| GSM8K | MIT | Not blocked |
| MBPP | CC-BY-4.0 | Not blocked (attribution given in `THIRD_PARTY_NOTICES.md`) |
| MMLU | MIT | Not blocked |
| HellaSwag | MIT | Not blocked |
| WikiText-2 | CC-BY-SA-3.0 (card also lists GFDL) | Not blocked, as for Dolly |
| HumanEval | MIT | Downloaded only; not executed, nothing derived is published |
| Qwen3-30B-A3B-Instruct-2507, Mixtral-8x7B-Instruct-v0.1 | Apache-2.0 | Weights never redistributed; model outputs in summaries are not restricted |
| `lab/gate.py`, `lab/test_gate.py` (research kit) | To be confirmed by the maintainer (released here under Apache-2.0) | Checklist item: confirm the right to release the kit file |
| KaTeX (website) | MIT | Listed in `THIRD_PARTY_NOTICES.md`; website owner to confirm the vendored copy keeps its license header |

Nothing found blocks publishing the summary tables in `results/summary/` or on the website. Prepared data
(`data/prepared/`) must not be published; if prompt text is ever published, it must carry the source's attribution and,
for CC-BY-SA sources, the share-alike terms.

## Package name

The distribution name `expertflow` is already registered on PyPI by an unrelated project (a customized Langflow
distribution, version 1.0.7 at the time of the audit, which also installs an `expertflow` console command).
Consequences:

- `pip install expertflow` installs the other project. The documentation says so and instructs installing from source.
- Installing both in one environment would conflict on the `expertflow` command.
- Before any PyPI upload, choose a different distribution name. At the time of the audit `expertflow-moe`,
  `expertflow-engine` and `expertflow-inference` were unregistered. The import package can stay `expertflow`, but the
  name overlap with an existing company product should be weighed by the maintainer.

## Fixes made in this audit

- Added `LICENSE` (verbatim Apache-2.0), `NOTICE`, `THIRD_PARTY_NOTICES.md`.
- Documented which files are shipped where (wheel: package only; sdist: plus `lab/`, `tests/`, `docs/`,
  `data/manifest.json`, `slurm/`), so that results, plans, operational files and data never enter a package
  (`MANIFEST.in`, enforced by `tests/test_packaging.py`).
- `.dockerignore` keeps data, results, operational files and weights out of the container build context.
