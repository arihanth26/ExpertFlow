"""Export V2 development artifacts for the public repository, with cluster identifiers removed.

Copies selected JSON artifacts from the cluster run directories into ``results/v2/dev`` (or ``--out``).
String values are rewritten: node host names become ``node-<n>`` (a stable mapping per export, so equal
hosts stay equal), absolute home/storage paths become ``<path>``, the cluster user name becomes ``<user>``
and MIG or GPU UUIDs become ``gpu-<n>``. Numbers and structure are unchanged. The export fails if any
identifier pattern survives, so a new field cannot leak silently.

    python -m expertflow.v2.export --root ~/scratch/expertflow-v2 --out results/v2/dev
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

HOST = re.compile(r"\b(?:atl\d+(?:-\d+)+)(?:\.[a-z0-9.-]+)?\b|\blogin-[a-z0-9-]+(?:\.[a-z0-9.-]+)?\b")
DOMAIN = re.compile(r"\b[a-z0-9.-]*gatech\.edu\b")
PATH = re.compile(r"(?:/home/[^\s\"',;:]+|/storage/[^\s\"',;:]+|/scratch/[^\s\"',;:]+|/tmp/[^\s\"',;:]+)")
UUID = re.compile(r"\b(?:MIG|GPU)-[0-9a-fA-F]{8}-[0-9a-fA-F-]{27}\b")
PATTERNS = (HOST, DOMAIN, PATH, UUID)

# (source relative to root, destination relative to out, glob)
SELECT = [
    ("runs/v2-qwen-hx00/blocks", "blocks", "v2a-*.json"),
    ("runs/v2-qwen-hx00/blocks", "blocks", "v2b-*.json"),
    ("runs/v2-qwen-hx00/calib", "calib", "*.json"),
    ("runs/v2-a0-hx00", "a0", "*.json"),
]


class Scrubber:
    def __init__(self, user: str | None):
        self.user = user
        self.maps: dict[str, dict[str, str]] = {"node": {}, "gpu": {}}

    def _tag(self, kind: str, value: str) -> str:
        m = self.maps[kind]
        if value not in m:
            m[value] = f"{kind}-{len(m)}"
        return m[value]

    def text(self, s: str) -> str:
        s = UUID.sub(lambda mt: self._tag("gpu", mt.group(0)), s)
        s = PATH.sub("<path>", s)
        s = HOST.sub(lambda mt: self._tag("node", mt.group(0).split(".")[0]), s)
        s = DOMAIN.sub("<domain>", s)
        if self.user:
            s = s.replace(self.user, "<user>")
        return s

    def obj(self, x):
        if isinstance(x, str):
            return self.text(x)
        if isinstance(x, list):
            return [self.obj(v) for v in x]
        if isinstance(x, dict):
            return {self.text(k): self.obj(v) for k, v in x.items()}
        return x


def leaks(text: str, user: str | None) -> list[str]:
    found = [m.group(0) for p in PATTERNS for m in p.finditer(text)]
    if user and user in text:
        found.append(user)
    return found


DROP_KEYS = ("raw",)  # per-request records: kept on the cluster (sha256 of each source file in the manifest)


def _drop(x, keys):
    if isinstance(x, dict):
        return {k: _drop(v, keys) for k, v in x.items() if k not in keys}
    if isinstance(x, list):
        return [_drop(v, keys) for v in x]
    return x


def export(root: Path, out: Path, user: str | None) -> dict:
    sc = Scrubber(user)
    manifest, sources = {}, {}
    for src, dst, pattern in SELECT:
        for f in sorted((root / src).glob(pattern)):
            if ".failed." in f.name:  # failed attempts are recorded in docs/FAILURES.md, not exported
                continue
            raw_bytes = f.read_bytes()
            data = sc.obj(_drop(json.loads(raw_bytes), DROP_KEYS))
            sources[f"{dst}/{f.name}"] = hashlib.sha256(raw_bytes).hexdigest()
            text = json.dumps(data, indent=None, sort_keys=True, separators=(",", ":"))
            bad = leaks(text, user)
            if bad:
                raise SystemExit(f"{f.name}: identifiers survive scrubbing: {sorted(set(bad))[:5]}")
            target = out / dst / f.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text + "\n")
            manifest[f"{dst}/{f.name}"] = hashlib.sha256(target.read_bytes()).hexdigest()
    (out / "MANIFEST.json").write_text(json.dumps(dict(files=manifest, source_sha256=sources, dropped_keys=list(DROP_KEYS),
        note=("Development artifacts (calibration and development splits only). Host names, paths, user name and "
              "device UUIDs replaced by placeholders; per-request 'raw' records dropped (source files hashed); "
              "all other numbers unchanged.")), indent=1, sort_keys=True) + "\n")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--user", default=None, help="cluster user name to redact (default: the current user)")
    a = ap.parse_args(argv)
    import getpass
    m = export(a.root.expanduser(), a.out, a.user or getpass.getuser())
    print(f"exported {len(m)} files to {a.out}")


if __name__ == "__main__":
    main()
