"""ef: ExpertFlow command line. Run `python -m expertflow.cli <command> --help`.

Remote commands use SSH settings from ops/remote.json (kept out of Git):
  {"host": "login-ice.pace.gatech.edu", "user": "<you>", "root": "scratch/expertflow", "account": "coc", "qos": "coc-ice"}
Every remote command is logged to ops/commands.log; submissions are recorded in ops/ledger.jsonl.
Arguments are passed as argv lists (no shell string building from user data).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "ops"
LEDGER = OPS / "ledger.jsonl"
CMDLOG = OPS / "commands.log"
EASTERN = dt.timezone(dt.timedelta(hours=-5), "EST")
INDIA = dt.timezone(dt.timedelta(hours=5, minutes=30), "IST")


def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def both_tz(ts: dt.datetime):
    return f"{ts.astimezone(EASTERN):%Y-%m-%d %H:%M} US Eastern / {ts.astimezone(INDIA):%Y-%m-%d %H:%M} India"


def remote_cfg():
    p = OPS / "remote.json"
    if not p.exists():
        sys.exit("ops/remote.json missing: see `ef --help`")
    return json.loads(p.read_text())


def ssh(args: list[str], check=True, capture=True, timeout=180):
    c = remote_cfg()
    cm = Path.home() / ".ssh/cm"
    cm.mkdir(exist_ok=True)
    base = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ControlMaster=auto",
            "-o", f"ControlPath={cm}/%r@%h:%p", "-o", "ControlPersist=2h", f"{c['user']}@{c['host']}"]
    cmd = base + [shlex.join(args)]
    OPS.mkdir(exist_ok=True)
    with open(CMDLOG, "a") as f:
        f.write(f"{now_iso()} ssh {shlex.join(args)}\n")
    r = subprocess.run(cmd, capture_output=capture, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"remote command failed ({r.returncode}): {shlex.join(args)}\n{r.stderr[-2000:]}")
    return r


def rsync(src, dst, extra=()):
    c = remote_cfg()
    cm = Path.home() / ".ssh/cm"
    e = f"ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath={cm}/%r@%h:%p -o ControlPersist=2h"
    cmd = ["rsync", "-az", "-e", e, *extra, src, dst]
    with open(CMDLOG, "a") as f:
        f.write(f"{now_iso()} {shlex.join(cmd)}\n")
    subprocess.run(cmd, check=True)


_ABS = {}


def remote_abs():
    """Absolute remote project root (resolved once over SSH)."""
    if "root" not in _ABS:
        home = ssh(["printenv", "HOME"]).stdout.strip()
        _ABS["root"] = f"{home}/{remote_cfg()['root']}"
    return _ABS["root"]


def remote_path(rel=""):
    c = remote_cfg()
    return f"{c['user']}@{c['host']}:{c['root']}/{rel}"


def ledger():
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]


def ledger_add(rec):
    OPS.mkdir(exist_ok=True)
    rec = dict(t=now_iso(), **rec)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def content_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------- commands

def cmd_doctor(a):
    out = dict(t=now_iso(), local={}, remote={})
    import platform
    out["local"]["python"] = platform.python_version()
    try:
        import numpy, torch, transformers
        out["local"].update(numpy=numpy.__version__, torch=torch.__version__, transformers=transformers.__version__)
    except Exception as e:
        out["local"]["import_error"] = str(e)
    man = ROOT / "data/manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        bad = [f for f, v in m["files"].items() if not (ROOT / "data/prepared" / f).exists() or
               hashlib.sha256((ROOT / "data/prepared" / f).read_bytes()).hexdigest() != v["sha256"]]
        out["local"]["data"] = "ok" if not bad else f"missing or changed: {bad}"
    else:
        out["local"]["data"] = "not prepared (run ef prepare)"
    kit = ROOT.parent / "verify.py"
    if kit.exists():
        r = subprocess.run([sys.executable, str(kit)], capture_output=True, text=True, cwd=kit.parent)
        out["local"]["kit_verify"] = (r.stdout + r.stderr).strip()
    else:
        out["local"]["kit_verify"] = "launch kit absent: kit checks skipped"
    if not a.local_only and (OPS / "remote.json").exists():
        try:
            r = ssh(["bash", "-lc", "date -Is; sacctmgr -nP show assoc user=$USER format=account,partition,qos; "
                     "sacctmgr -nP show qos where name=coc-ice format=name,maxsubmitpu,maxtrespu,maxwall; "
                     "for p in ice-gpu ice-bw-gpu; do scontrol show partition $p | tr ' ' '\\n' | grep -E '^(PartitionName|MaxTime|AllowQos|PreemptMode)'; done; "
                     "squeue -u $USER -h -o '%i %j %T %M %l %R'; quota -s 2>/dev/null | head -4; "
                     "~/venv-vllm/bin/python -c 'import torch,transformers;print(torch.__version__,transformers.__version__)'"], timeout=120)
            out["remote"]["audit"] = r.stdout
        except Exception as e:
            out["remote"]["error"] = str(e)[:500]
    p = OPS / f"doctor-{time.strftime('%Y%m%d-%H%M%S')}.json"
    OPS.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_prepare(a):
    from .prepare_data import main
    main(str(ROOT))


def cmd_smoke_local(a):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT)
    if r.returncode:
        sys.exit("unit tests failed")
    from .smoke import run
    rc, rd, done, total, failed = run(a.dir, data_dir=str(ROOT / "data/prepared"))
    print(json.dumps(dict(rc=rc, run_dir=str(rd), done=done, total=total, failed=failed)))
    sys.exit(0 if rc == 0 and done == total and not failed else 1)


def write_plans():
    from . import plans
    out = {}
    pdir = ROOT / "plans"
    pdir.mkdir(exist_ok=True)
    for name, plan in (("qwen", plans.qwen_plan()), ("mixtral", plans.mixtral_plan())):
        h = content_hash(plan)
        p = pdir / f"{name}-{h}.json"
        p.write_text(json.dumps(plan, indent=1))
        out[name] = p.name
    return out


def cmd_plan(a):
    print(json.dumps(write_plans(), indent=1))


def release():
    """Copy code to an immutable, content-addressed release directory on the cluster."""
    files = sorted((ROOT / "expertflow").glob("*.py"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    rid = h.hexdigest()[:16]
    r = ssh(["test", "-d", f"{remote_cfg()['root']}/releases/{rid}/expertflow"], check=False)
    if r.returncode != 0:
        ssh(["mkdir", "-p", f"{remote_cfg()['root']}/releases/.tmp-{rid}/expertflow"])
        rsync(str(ROOT / "expertflow") + "/", remote_path(f"releases/.tmp-{rid}/expertflow/"), ["--exclude", "__pycache__"])
        ssh(["mv", "-T", f"{remote_cfg()['root']}/releases/.tmp-{rid}", f"{remote_cfg()['root']}/releases/{rid}"])
    return rid


def sync_inputs():
    ssh(["mkdir", "-p", *[f"{remote_cfg()['root']}/{d}" for d in ("plans", "data/prepared", "runs", "slurm")]])
    rsync(str(ROOT / "plans") + "/", remote_path("plans/"))
    rsync(str(ROOT / "data/prepared") + "/", remote_path("data/prepared/"))
    rsync(str(ROOT / "slurm") + "/", remote_path("slurm/"))


STAGES = {"calibrate": ("w1-", "w2-"), "develop": ("w1-", "w2-", "w3-"), "freeze": ("w1-", "w2-", "w3-", "w4-"),
          "evaluate": ("w1-", "w2-", "w3-", "w4-", "w5-"), "all": None}


def active_jobs():
    led = ledger()
    ids = [r["job_id"] for r in led if r.get("action") == "submit"]
    if not ids:
        return {}
    r = ssh(["squeue", "-h", "-j", ",".join(ids), "-o", "%i|%T|%P|%b|%S|%e|%r"], check=False)
    out = {}
    for line in r.stdout.splitlines():
        i, st, part, gres, start, end, reason = line.split("|")
        out[i] = dict(state=st, partition=part, gres=gres, start=start, end=end, reason=reason)
    return out


def submit_one(name, plan_file, run, gres, partitions, constraint, time_limit, mem, cpus, dependency=None, pin_peers="",
               dry=False, repo=None, revision=None, rel=None):
    c = remote_cfg()
    for rec in ledger():
        if rec.get("action") == "submit" and rec.get("name") == name and rec.get("plan") == plan_file and not rec.get("superseded"):
            st = active_jobs().get(rec["job_id"])
            if st:
                print(f"{name}: already queued or running as {rec['job_id']} ({st['state']}); not resubmitting")
                return rec["job_id"]
    root = remote_abs()
    env = ",".join([f"ALL", f"EF_ROOT={root}", f"EF_RUN={run}", f"EF_PLAN={plan_file}", f"EF_RELEASE={rel}",
                    f"EF_REPO={repo}", f"EF_REVISION={revision}", f"EF_PIN_PEERS={pin_peers}"])
    args = ["sbatch", "--parsable", f"--job-name={name}", f"--account={c['account']}", f"--qos={c['qos']}", f"--partition={partitions}",
            f"--gres={gres}", f"--time={time_limit}", f"--mem={mem}", f"--cpus-per-task={cpus}", "--ntasks=1",
            f"--chdir={root}/runs", f"--export={env}"]
    if constraint:
        args.append(f"--constraint={constraint}")
    if dependency:
        args.append(f"--dependency={dependency}")
    args.append(f"{root}/slurm/run.sbatch")
    test = ssh(["sbatch", "--test-only"] + args[2:], check=False)
    est = (test.stderr + test.stdout).strip()
    print(f"{name}: dry run -> {est}")
    if dry:
        return None
    r = ssh(args, check=True)
    jid = r.stdout.strip().split(";")[0]
    show = ssh(["scontrol", "show", "job", jid], check=False).stdout
    tl = next((w.split("=", 1)[1] for w in show.split() if w.startswith("TimeLimit=")), None)
    end = next((w.split("=", 1)[1] for w in show.split() if w.startswith("EndTime=")), None)
    rec = ledger_add(dict(action="submit", name=name, job_id=jid, plan=plan_file, run=run, release=rel, gres=gres,
                          partitions=partitions, constraint=constraint, time_requested=time_limit, time_granted=tl,
                          end_estimate=end, dependency=dependency, dry_run=est))
    print(json.dumps(rec, indent=1))
    return jid


def cmd_submit(a):
    from . import plans as P
    pl_files = write_plans()
    plan_name = pl_files["qwen"]
    plan = json.loads((ROOT / "plans" / plan_name).read_text())
    if STAGES[a.stage]:
        plan["blocks"] = [b for b in plan["blocks"] if b["id"].startswith(STAGES[a.stage])]
        plan_name = f"qwen-{a.stage}-{content_hash(plan)}.json"
        (ROOT / "plans" / plan_name).write_text(json.dumps(plan, indent=1))
    rel = release()
    sync_inputs()
    run = a.run or f"qwen-{content_hash([plan_name, rel])}"
    common = dict(gres="gpu:8", partitions=a.partitions, constraint=a.constraint, time_limit=a.time, mem=a.mem, cpus=64,
                  dry=a.dry_run, rel=rel)
    ja = submit_one("ef-qwen-a", plan_name, run, repo=P.QWEN["repo"], revision=P.QWEN["revision"], **common)
    if a.dry_run or not ja:
        return
    jb = submit_one("ef-qwen-b", plan_name, run, dependency=f"afterany:{ja}", repo=P.QWEN["repo"], revision=P.QWEN["revision"], **common)
    # job A pins its continuation B to the same GPU type when it starts (file read by run.sbatch)
    ssh(["bash", "-c", f"mkdir -p {shlex.quote(remote_abs() + '/runs/' + run)} && echo {jb} > {shlex.quote(remote_abs() + '/runs/' + run + '/pin_peers')}"], check=False)
    jc = None
    if a.mixtral:  # independent model: runs concurrently on its own allocation
        mx = dict(common, gres="gpu:4", cpus=32, mem="400G")
        jc = submit_one("ef-mixtral", pl_files["mixtral"], f"mixtral-{content_hash([pl_files['mixtral'], rel])}",
                        repo=P.MIXTRAL["repo"], revision=P.MIXTRAL["revision"], **mx)
    print(f"submitted A={ja} B={jb} (afterany:A) C={jc}")


def cmd_status(a):
    led = [r for r in ledger() if r.get("action") == "submit"]
    act = active_jobs() if led else {}
    rows = []
    for r in led:
        st = act.get(r["job_id"])
        if st is None:
            s = ssh(["sacct", "-n", "-X", "-P", "-j", r["job_id"], "-o", "State,Elapsed,Start,End,AllocTRES,NodeList"], check=False).stdout.strip()
            st = dict(state=s.split("|")[0] if s else "UNKNOWN", sacct=s)
        prog = ssh(["cat", f"{remote_cfg()['root']}/runs/{r['run']}/progress.json"], check=False)
        done = len(json.loads(prog.stdout)["done"]) if prog.returncode == 0 and prog.stdout.strip() else 0
        rows.append(dict(job=r["job_id"], name=r["name"], run=r["run"], blocks_done=done, **st))
    print(json.dumps(rows, indent=1))
    write_status(rows)


def write_status(rows):
    lines = ["# Job status", "", f"Updated {both_tz(dt.datetime.now(dt.timezone.utc))}.", "",
             "| Job | Name | State | Blocks done | Start | End/Estimate | Reason |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['job']} | {r['name']} | {r['state']} | {r['blocks_done']} | {r.get('start', '')} | {r.get('end', '')} | {r.get('reason', '')} |")
    (OPS / "STATUS-JOBS.md").write_text("\n".join(lines) + "\n")


def cmd_collect(a):
    dst = ROOT / "results/raw"
    dst.mkdir(parents=True, exist_ok=True)
    rsync(remote_path("runs/"), str(dst) + "/", ["--exclude", "*.out", "--exclude", "routes*"])
    print(f"collected into {dst}")


def cmd_summarize(a):
    from .report import summarize_all
    summarize_all(ROOT / "results/raw", ROOT / "results/summary")


def cmd_resume(a):
    """Reconcile ledger, scheduler state and completed blocks; submit a bounded continuation only
    if the last job ended, blocks remain, and no job for this run is queued or running."""
    led = [r for r in ledger() if r.get("action") == "submit" and r["name"].startswith("ef-qwen")]
    if not led:
        sys.exit("nothing submitted yet: run `ef submit`")
    act = active_jobs()
    run, plan_name = led[-1]["run"], led[-1]["plan"]
    live = [r for r in led if r["job_id"] in act and r["run"] == run]
    plan = json.loads((ROOT / "plans" / plan_name).read_text())
    prog = ssh(["cat", f"{remote_cfg()['root']}/runs/{run}/progress.json"], check=False)
    done = set(json.loads(prog.stdout)["done"]) if prog.returncode == 0 and prog.stdout.strip() else set()
    remaining = [b["id"] for b in plan["blocks"] if b["id"] not in done]
    print(json.dumps(dict(run=run, done=len(done), remaining=len(remaining), live=[r["job_id"] for r in live]), indent=1))
    if live or not remaining:
        print("no action: " + ("a job for this run is queued or running" if live else "all blocks complete"))
        return
    conts = sum(1 for r in led if r["run"] == run)
    if conts >= a.max_jobs:
        sys.exit(f"continuation cap reached ({conts} jobs for this run); inspect failures before resubmitting")
    from . import plans as P
    rel = release()
    sync_inputs()
    submit_one(f"ef-qwen-c{conts}", plan_name, run, gres="gpu:8", partitions=a.partitions, constraint=a.constraint, time_limit=a.time,
               mem=a.mem, cpus=64, rel=rel, repo=P.QWEN["repo"], revision=P.QWEN["revision"])


def cmd_build_site(a):
    from .site_data import build
    build(ROOT)


def main():
    ap = argparse.ArgumentParser(prog="ef", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("doctor"); p.add_argument("--local-only", action="store_true"); p.set_defaults(f=cmd_doctor)
    sp.add_parser("prepare").set_defaults(f=cmd_prepare)
    p = sp.add_parser("smoke-local"); p.add_argument("--dir", default=str(ROOT / ".smoke")); p.set_defaults(f=cmd_smoke_local)
    sp.add_parser("plan").set_defaults(f=cmd_plan)
    for name in ("submit", "smoke-dist", "calibrate", "develop", "freeze", "evaluate", "resume"):
        p = sp.add_parser(name)
        p.add_argument("--partitions", default="ice-gpu,ice-bw-gpu")
        p.add_argument("--constraint", default="H100|H200|RTX-Pro-Blackwell")
        p.add_argument("--time", default="16:00:00")
        p.add_argument("--mem", default="480G")
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--run", default=None)
        if name == "resume":
            p.add_argument("--max-jobs", type=int, default=3)
            p.set_defaults(f=cmd_resume)
        else:
            stage = {"submit": "all", "smoke-dist": "calibrate", "calibrate": "calibrate", "develop": "develop",
                     "freeze": "freeze", "evaluate": "evaluate"}[name]
            p.add_argument("--stage", default=stage, choices=list(STAGES))
            p.add_argument("--mixtral", action="store_true", default=(name == "submit"))
            p.set_defaults(f=cmd_submit)
    sp.add_parser("status").set_defaults(f=cmd_status)
    sp.add_parser("collect").set_defaults(f=cmd_collect)
    sp.add_parser("summarize").set_defaults(f=cmd_summarize)
    sp.add_parser("build-site").set_defaults(f=cmd_build_site)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
