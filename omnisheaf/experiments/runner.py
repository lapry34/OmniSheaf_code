"""Execute the additional-experiment plan on one machine.

Every machine runs the same command with its own ``--machine I/N``; the plan is split
deterministically (``experiments.plan.assign``), so no coordination is needed and each job
is owned end to end by exactly one machine. Run from ``omnisheaf/``::

    python -m experiments.runner plan --machines 6  # job list, estimates, makespan
    python -m experiments.runner run --machine 0/6  # this machine's share
    python -m experiments.runner status             # what W&B says is done

Job kinds:

* ``sweep`` -- create (or find, by name) a W&B sweep in the search project, run an
  agent until the trial budget is spent, then re-run the best *validation* trial at
  ``--runs 10`` into the final project. Only the confirm run is reportable.
* ``train`` -- one ``main.py`` run into the final project.

Resume: a job is done when the final project holds a finished run tagged ``job:<id>``
with the expected number of runs (or an outcome record
for a job that cannot succeed, e.g. a cell that runs out of GPU memory). This is read
from W&B, so a machine replaced by a fresh one with the same ``--machine`` picks up
exactly where the old one stopped. A sweep interrupted half way is found again by name
and only its missing trials are run.
"""

import argparse
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

from sweep_utils import (
    argparse_flags,
    build_cli,
    parse_partial_runs,
    parse_per_run_test,
    pick_best_run,
    wait_for_free_gpu,
)
from experiments import plan as E

STATE = pathlib.Path(os.environ.get("OMNISHEAF_STATE", E.PKG_DIR / "experiments_state"))
MAIN_PY = str(E.PKG_DIR / "main.py")
OOM_SIGS = ("out of memory", "cuda_error_out_of_memory", "insufficient resources")
RUN_COST = re.compile(
    r"^RUN_COST\s+\d+\s+peak_mem_MB=(\S+)\s+train_ms_per_step=(\S+)\s+"
    r"epochs=(\d+)\s+runtime_s=(\S+)",
    re.MULTILINE,
)
RUN_VAL = re.compile(r"^RUN_RESULT\s+\d+\s+test=\S+\s+val=([0-9.]+)", re.MULTILINE)
PARAM_MATCH = re.compile(r"^PARAM_MATCH (.*)$", re.MULTILINE)
LIFTING_LINE = re.compile(r"^LIFTING (.*)$", re.MULTILINE)
WANDB_URL = re.compile(r"https://wandb\.ai/\S+/runs/\w+")


def say(*parts):
    print(f"[{time.strftime('%H:%M:%S')}]", *parts, flush=True)


# ------------------------------------------------------------------------ W&B side


class WB:
    """The W&B operations the runner needs, in one place (and mockable in tests)."""

    def __init__(self):
        import wandb

        self.wandb = wandb
        self.api = wandb.Api(timeout=120)
        self.entity = os.environ.get("WANDB_ENTITY") or self.api.default_entity

    def path(self, project):
        return f"{self.entity}/{project}"

    def _fresh(self):
        """Drop wandb.Api's memoized sweeps and run lists.

        ``Api.sweep()`` and ``Api.runs()`` cache their results for the life of the Api
        object, so polling a sweep returned the same stale trial list forever and the
        best-trial pick ran on summaries that had not synced yet.
        """
        for cache in ("_sweeps", "_runs"):
            getattr(self.api, cache, {}).clear()

    def runs(self, project, **kwargs):
        """All runs of ``project``; empty (not an error) before its first run exists."""
        self._fresh()
        try:
            return list(self.api.runs(self.path(project), **kwargs))
        except ValueError as exc:
            if "Could not find project" in str(exc):
                return []
            raise

    def job_runs(self, job_id, project=None):
        """Runs of the final project tagged ``job:<id>``."""
        return self.runs(
            project or E.FINAL_PROJECT, filters={"tags": {"$in": [f"job:{job_id}"]}}
        )

    def done_index(self):
        """``{job_id: reason}`` for every job W&B already records as complete."""
        done = {}
        for run in self.runs(E.FINAL_PROJECT, per_page=500):
            tags = set(run.tags)
            jobs = [t[4:] for t in tags if t.startswith("job:")]
            if not jobs:
                continue
            if "outcome" in tags:
                # OOM / NO_TRIAL cannot change on a rerun; FAILED might (after a fix),
                # so it does not count as done.
                if run.config.get("outcome") != "FAILED":
                    done[jobs[0]] = f"outcome:{run.config.get('outcome')}"
            elif run.state == "finished":
                vec = run.summary.get("per_run_test")
                want = run.config.get("runs") or E.CONFIRM_RUNS
                if isinstance(vec, list) and len(vec) >= want:
                    done[jobs[0]] = "finished"
        return done

    def find_sweep(self, name):
        try:
            for sweep in self.api.project(E.SEARCH_PROJECT, self.entity).sweeps():
                if sweep.name == name:
                    return sweep.id
        except Exception:  # noqa: BLE001 - project may not exist yet
            return None
        return None

    def create_sweep(self, config):
        return self.wandb.sweep(
            sweep=config, project=E.SEARCH_PROJECT, entity=self.entity
        )

    def sweep(self, sweep_id):
        self._fresh()
        return self.api.sweep(f"{self.path(E.SEARCH_PROJECT)}/{sweep_id}")

    def record_outcome(self, job, outcome, detail=""):
        """A tiny run that marks a job as terminally resolved (e.g. OOM)."""
        run = self.wandb.init(
            project=E.FINAL_PROJECT,
            entity=self.entity,
            job_type="job-outcome",
            name=f"outcome-{job.id}",
            tags=[f"job:{job.id}", "outcome", f"exp:{job.exp}"],
            config={
                "outcome": outcome,
                "detail": detail[:500],
                "job": job.id,
                "exp": job.exp,
                **_job_axes(job),
            },
            reinit=True,
        )
        run.finish()

def _job_axes(job):
    """Dataset / method / lifting / maps of a job, for outcome records."""
    if job.kind == "train":
        a = job.spec["args"]
        return {
            "dname": a.get("dname"),
            "method": a.get("method"),
            "d": a.get("d"),
            "omni_maps": a.get("omni_maps", "learned"),
        }
    if job.kind == "sweep":
        p = job.spec["sweep"]["parameters"]
        return {
            "dname": p["dname"]["value"],
            "lifting": p.get("lifting", {}).get("value", "default"),
        }
    return {}


# ------------------------------------------------------------------- subprocesses


def run_logged(cmd, log_path, timeout=None, env=None):
    """Run ``cmd`` with output appended to ``log_path``; kill its group on timeout.

    Returns:
        ``(returncode, output_of_this_call)``; returncode is ``None`` on timeout.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(map(str, cmd))}\n")
        log.flush()
        start = log.tell()
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            rc = None
    with open(log_path, encoding="utf-8", errors="replace") as log:
        log.seek(start)
        return rc, log.read()


def is_oom(text):
    low = text.lower()
    return any(s in low for s in OOM_SIGS)


def trial_env():
    env = dict(os.environ)
    env["OMNISHEAF_PYTHON"] = sys.executable
    # A sweep where early trials OOM is expected on the big datasets; W&B's flapping
    # guard would otherwise stop the agent after a few crashed trials.
    env["WANDB_AGENT_DISABLE_FLAPPING"] = "true"
    env["WANDB_AGENT_MAX_INITIAL_FAILURES"] = "1000"
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    return env


# ------------------------------------------------------------------------- jobs


class Runner:
    def __init__(self, wb, cuda="0", dry_run=False, env=None, extra_tags=""):
        self.wb = wb
        self.cuda = str(cuda)
        self.dry_run = dry_run
        self.env = env  # full environment for main.py runs (None = inherit)
        self.extra_tags = extra_tags
        self.flags = argparse_flags(MAIN_PY)
        (STATE / "done").mkdir(parents=True, exist_ok=True)
        (STATE / "logs").mkdir(parents=True, exist_ok=True)

    # -- bookkeeping
    def marker(self, job):
        return STATE / "done" / job.id

    def log(self, job):
        return STATE / "logs" / f"{job.id}.log"

    def mark(self, job, outcome):
        self.marker(job).write_text(outcome + "\n", encoding="utf-8")

    def main_cmd(self, args, runs, tags):
        cmd = [sys.executable] + build_cli(
            args, self.flags, runs, self.cuda, E.FINAL_PROJECT
        )
        return cmd + [f"--wandb_tags={tags}"]

    # -- train
    def run_train(self, job, attempts=2):
        args = job.spec["args"]
        runs = int(args.get("runs", E.CONFIRM_RUNS))
        cmd = self.main_cmd(args, runs, f"job:{job.id}{self.extra_tags}")
        return self._run_main(job, cmd, runs, attempts)

    def _run_main(self, job, cmd, runs, attempts):
        if self.dry_run:
            say("   would run:", " ".join(cmd))
            return "dry-run"
        for attempt in range(1, attempts + 1):
            wait_for_free_gpu(self.cuda)
            rc, out = run_logged(
                cmd, self.log(job), timeout=self.timeout(job), env=self.env
            )
            vec = parse_per_run_test(out)
            if rc == 0 and vec is not None and len(vec) >= runs:
                self.save_result(job, "ok", cmd, out)
                return "ok"
            if is_oom(out):
                partial = parse_partial_runs(out)
                detail = f"OOM after {len(partial or [])}/{runs} runs"
                self.wb.record_outcome(job, "OOM", detail)
                self.save_result(job, "oom", cmd, out)
                return "oom"
            say(f"   attempt {attempt} failed (exit {rc}); see {self.log(job)}")
        tail = "\n".join(out.strip().splitlines()[-5:])
        self.wb.record_outcome(job, "FAILED", tail)
        self.save_result(job, "failed", cmd, out)
        return "failed"

    def save_result(self, job, outcome, cmd, out):
        """Local copy of a job's result, independent of W&B (experiments_state/)."""
        costs = [
            dict(
                zip(
                    ("peak_mem_MB", "train_ms_per_step", "epochs", "runtime_s"),
                    map(float, m),
                    strict=True,
                )
            )
            for m in RUN_COST.findall(out)
        ]
        rec = {
            "job": job.id,
            "exp": job.exp,
            "kind": job.kind,
            "outcome": outcome,
            "per_run_test": parse_per_run_test(out) or parse_partial_runs(out),
            "per_run_val": [float(v) for v in RUN_VAL.findall(out)],
            "per_run_cost": costs,
            "param_match": PARAM_MATCH.findall(out),
            "lifting": LIFTING_LINE.findall(out),
            "wandb_run": WANDB_URL.findall(out)[-1:] or None,
            "command": cmd,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "spec": job.spec
            if job.kind != "sweep"
            else {k: v for k, v in job.spec.items() if k != "sweep"},
        }
        path = STATE / "results" / f"{job.id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")

    def timeout(self, job):
        # Generous: the estimate is for sharding, not a deadline. 3x and at least 2 h.
        return int(max(2.0, 3.0 * job.hours) * 3600)

    # -- sweep
    def run_sweep(self, job):
        cfg = job.spec["sweep"]
        trials, search_runs = job.spec["trials"], job.spec["search_runs"]
        if self.dry_run:
            say(
                f"   would sweep {cfg['name']}: {trials} trials x {search_runs} runs, "
                f"then confirm at {job.spec['confirm_runs']} runs"
            )
            return "dry-run"
        registry = STATE / "sweeps.json"
        known = json.loads(registry.read_text()) if registry.exists() else {}
        sweep_id = known.get(cfg["name"]) or self.wb.find_sweep(cfg["name"])
        if sweep_id is None:
            sweep_id = self.wb.create_sweep(cfg)
            say(f"   created sweep {sweep_id}")
        else:
            say(f"   resuming sweep {sweep_id}")
        known[cfg["name"]] = sweep_id
        registry.write_text(json.dumps(known, indent=1))

        started = len(self.wb.sweep(sweep_id).runs)
        remaining = trials - started
        if remaining > 0:
            say(f"   agent: {remaining} trial(s) to go ({started} already started)")
            cmd = [
                sys.executable,
                "-m",
                "wandb",
                "agent",
                "--count",
                str(remaining),
                f"{self.wb.path(E.SEARCH_PROJECT)}/{sweep_id}",
            ]
            wait_for_free_gpu(self.cuda)
            env = trial_env()
            env["CUDA_VISIBLE_DEVICES"] = self.cuda
            rc, _ = run_logged(cmd, self.log(job), timeout=self.timeout(job), env=env)
            if rc is None:
                say("   agent timed out; confirming the best trial so far")

        sweep = self.settled_sweep(sweep_id)
        best, complete = pick_best_run(sweep, search_runs)
        if best is None or best.summary.get("avg_best_val_acc") is None:
            self.wb.record_outcome(
                job, "NO_TRIAL", f"no usable trial in sweep {sweep_id}"
            )
            return "failed"
        if not complete:
            say(
                "   WARNING: no trial completed all search runs; confirming the best "
                "partial one"
            )
        config = {k: v for k, v in best.config.items() if not k.startswith("_")}
        config["exp_name"] = job.exp
        cmd = self.main_cmd(
            config,
            job.spec["confirm_runs"],
            f"job:{job.id},confirm,sweep:{sweep_id},trial:{best.id}",
        )
        say(
            f"   confirming trial {best.id} "
            f"(val {best.summary['avg_best_val_acc']:.2f})"
        )
        return self._run_main(job, cmd, job.spec["confirm_runs"], attempts=2)

    def settled_sweep(self, sweep_id, timeout=900, poll=20):
        """The sweep once no trial is still running and every summary has synced.

        The agent exits as soon as its last trial process does, but W&B finalizes the
        run (state, summary) a few seconds to minutes later. Reading it immediately
        returned trials without ``per_run_test`` and the best-trial choice silently fell
        back to W&B's own ``best_run()``. A trial from a dead agent can stay
        ``running`` until W&B times it out, hence the deadline.
        """
        deadline = time.time() + timeout
        while True:
            sweep = self.wb.sweep(sweep_id)
            pending = [
                r.id
                for r in sweep.runs
                if r.state in ("running", "pending")
                or (r.state == "finished" and r.summary.get("per_run_test") is None)
            ]
            if not pending or time.time() > deadline:
                if pending:
                    say(f"   {len(pending)} trial(s) still unsettled; going ahead")
                return sweep
            time.sleep(poll)

    # -- dispatch
    def execute(self, job):
        say(f"== {job.id} ({job.kind}, ~{job.hours:.1f} h)")
        t0 = time.time()
        handler = {
            "train": self.run_train,
            "sweep": self.run_sweep,
        }[job.kind]
        outcome = handler(job)
        if outcome in ("ok", "oom", "partial"):
            # Terminal: a rerun would give the same answer. "failed" stays unmarked so
            # the job is retried the next time the queue runs.
            self.mark(job, outcome)
        say(f"   -> {outcome} in {(time.time() - t0) / 3600:.2f} h")
        return outcome


# --------------------------------------------------------------------------- CLI


def parse_shard(text):
    m = re.fullmatch(r"(\d+)/(\d+)", text or "")
    if not m or int(m.group(1)) >= int(m.group(2)):
        raise SystemExit(f"--machine needs I/N with 0 <= I < N, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def cmd_plan(a):
    jobs = E.build_jobs()
    by_exp = {}
    for j in jobs:
        by_exp.setdefault(j.exp, []).append(j)
    total = sum(j.hours for j in jobs)
    print(f"{len(jobs)} jobs, ~{total:.0f} GPU-hours (estimate)\n")
    for exp, js in sorted(by_exp.items()):
        kinds = {}
        for j in js:
            kinds[j.kind] = kinds.get(j.kind, 0) + 1
        print(
            f"  {exp:5s} {len(js):3d} jobs {kinds}  ~{sum(j.hours for j in js):6.1f} h"
        )
    print("\nmachines  makespan(h)  per-machine load")
    for n in range(1, a.machines + 1):
        loads = [sum(j.hours for j in s) for s in E.assign(jobs, n)]
        print(f"  {n:7d}  {max(loads):10.1f}  " + " ".join(f"{x:5.1f}" for x in loads))
    if a.verbose:
        for i, shard in enumerate(E.assign(jobs, a.machines)):
            print(f"\n-- machine {i}/{a.machines}")
            for j in shard:
                print(f"   {j.hours:6.2f} h  {j.id}")
    return 0


def cmd_retry_oom(a):
    """Re-run every train job whose only record is an OOM outcome, once, with
    ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``.

    A full training run interleaves training steps with evaluation, and the caching
    allocator can fragment until a step that fits in isolation no longer finds a
    contiguous block (seen on DSHN, roman, d=2: 2.6 GB allocated, 18 GB held).
    Expandable segments remove that failure mode; a real capacity limit still OOMs.
    Only gives the affected (baseline) cells a second chance; the retry is tagged
    ``retry:expandable`` and a finished retry supersedes the OOM record.
    """
    wb = WB()
    oom = set()
    for run in wb.runs(E.FINAL_PROJECT, filters={"tags": {"$in": ["outcome"]}}):
        if run.config.get("outcome") == "OOM":
            oom |= {t[4:] for t in run.tags if t.startswith("job:")}
    finished = {k for k, v in wb.done_index().items() if v == "finished"}
    retried = set()
    for run in wb.runs(
        E.FINAL_PROJECT, filters={"tags": {"$in": ["retry:expandable"]}}
    ):
        retried |= {t[4:] for t in run.tags if t.startswith("job:")}
    todo = [
        j
        for j in E.build_jobs()
        if j.kind == "train"
        and j.id in oom
        and j.id not in finished
        and j.id not in retried
    ]
    say(f"retry-oom: {len(todo)} job(s): {[j.id for j in todo]}")
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    runner = Runner(wb, cuda=a.cuda, env=env, extra_tags=",retry:expandable")
    outcomes = {}
    for job in todo:
        if a.dry_run:
            say(f"   would retry {job.id}")
            continue
        try:
            outcomes[job.id] = runner.execute(job)
        except Exception as exc:  # noqa: BLE001
            say(f"   !! {job.id} raised {type(exc).__name__}: {exc}")
            outcomes[job.id] = "error"
    say(f"retry-oom finished: {outcomes}")
    return 0


def cmd_run(a):
    jobs = E.build_jobs()
    i, n = parse_shard(a.machine)
    mine = E.assign(jobs, n)[i]
    if a.only:
        wanted = set(a.only.split(","))
        mine = [j for j in jobs if j.id in wanted]
    wb = WB() if not a.dry_run or a.check_wandb else None
    done = wb.done_index() if wb else {}
    runner = Runner(wb, cuda=a.cuda, dry_run=a.dry_run)

    say(f"{len(mine)} job(s) assigned; {sum(j.hours for j in mine):.1f} h estimated")
    outcomes = {}
    for job in mine:
        if job.id in done or runner.marker(job).exists():
            say(f"== {job.id}: already done ({done.get(job.id, 'local marker')})")
            continue
        try:
            outcomes[job.id] = runner.execute(job)
        except Exception as exc:  # noqa: BLE001 - one bad job must not stop the queue
            say(f"   !! {job.id} raised {type(exc).__name__}: {exc}")
            outcomes[job.id] = "error"
    bad = {k: v for k, v in outcomes.items() if v not in ("ok", "dry-run")}
    say(f"finished: {len(outcomes)} run, {len(bad)} not ok: {bad}")
    return 0 if not bad else 1


def cmd_status(a):
    jobs = E.build_jobs()
    done = WB().done_index()
    width = max(len(j.id) for j in jobs)
    for exp in sorted({j.exp for j in jobs}):
        js = [j for j in jobs if j.exp == exp]
        n_done = sum(j.id in done for j in js)
        print(f"{exp}: {n_done}/{len(js)} done")
        if a.verbose:
            for j in js:
                print(f"   {j.id:{width}s}  {done.get(j.id, '-')}")
    return 0


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan")
    pp.add_argument("--machines", type=int, default=8)
    pp.add_argument("-v", "--verbose", action="store_true")
    pr = sub.add_parser("run")
    pr.add_argument("--machine", default="0/1", help="I/N shard of the plan")
    pr.add_argument("--only", default="", help="comma-separated job ids")
    pr.add_argument("--cuda", default="0")
    pr.add_argument("--dry-run", action="store_true")
    pr.add_argument(
        "--check-wandb",
        action="store_true",
        help="with --dry-run, still read W&B to skip finished jobs",
    )
    ro = sub.add_parser("retry-oom")
    ro.add_argument("--cuda", default="0")
    ro.add_argument("--dry-run", action="store_true")
    ps = sub.add_parser("status")
    ps.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    # main.py and ./data are resolved relative to omnisheaf/.
    os.chdir(E.PKG_DIR)
    return {
        "plan": cmd_plan,
        "run": cmd_run,
        "status": cmd_status,
        "retry-oom": cmd_retry_oom,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
