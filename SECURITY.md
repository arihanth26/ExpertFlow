# Security policy

## Supported versions

ExpertFlow is pre-1.0 research software. Security fixes are made on the `main` branch and in the next release.

| Version | Supported |
|---|---|
| 0.1.x (release candidates and 0.1.0) | yes |
| older snapshots | no |

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:
https://github.com/arihanth26/ExpertFlow/security/advisories/new

Do not open a public issue, pull request or discussion for a suspected vulnerability. Include what you found, how to
reproduce it, the affected version or commit, and the impact you expect. We aim to acknowledge reports within 7 days
and to agree on a disclosure timeline with you. This is a volunteer-maintained project, so response times are best
effort.

## Scope and deployment guidance

ExpertFlow is not hardened for untrusted multi-tenant deployment. In particular:

- **Inference server.** Run `expertflow serve` behind your own authentication and TLS termination. Always set an API
  key (see [docs/server.md](docs/server.md) and [docs/container.md](docs/container.md)); do not expose the server to the
  public internet without a reverse proxy, rate limiting and request size limits.
- **Model loading.** ExpertFlow reads `safetensors` checkpoints and does not execute model code from the Hub by default
  (`trust_remote_code` is `False`). Enabling remote code runs code from the model repository on your machine.
- **Distributed runs.** `torch.distributed` (NCCL, gloo) traffic is unauthenticated. Run multi-process jobs only on
  trusted networks or inside a scheduler allocation.
- **Cluster tooling.** The research CLI (`ef`) runs commands over SSH using settings in `ops/remote.json`, which must
  never be committed. Commands are built as argument lists, not shell strings, but the remote account is fully trusted.
- **Code execution benchmarks.** HumanEval is not executed because running generated code needs a sandbox. Do not add
  code-execution benchmarks without one.

Reports about these documented limitations are still welcome if you find a way to make the defaults safer.
