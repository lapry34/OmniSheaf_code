"""Helpers for running ``main.py`` from W&B sweeps and stored configurations.

Used by ``reproduce.py`` and by the ablation runner (``experiments/runner.py``): turning
a recorded config into a ``main.py`` command line, picking the best trial of a sweep,
and reading the per-run results ``main.py`` prints.
"""

import ast
import pathlib
import re
import subprocess
import time

MAIN = "main.py"

# Never forward these from the recorded run config: we set them ourselves, or they are
# derived fields that init_wandb() adds to the config and argparse would reject.
_SKIP_KEYS = {
    "runs", "cuda", "use_wandb", "wandb_project", "wandb_entity", "config",
    "model_family", "restriction_map", "sheaf_variant", "pooling", "num_params",
}


def argparse_flags(path=MAIN):
    """Collect every ``--flag`` declared in ``main.py``.

    Used as an allowlist so a stray config key cannot make the re-run die on an
    unrecognized argument.
    """
    src = pathlib.Path(path).read_text(encoding="utf-8")
    return set(re.findall(r"add_argument\('--([A-Za-z0-9_]+)'", src))


def build_cli(config, flags, runs, cuda, project):
    """Turn a recorded W&B run config into a ``main.py`` command line."""
    cmd = [MAIN]
    for key, value in sorted(config.items()):
        if key in _SKIP_KEYS or key not in flags or value is None:
            continue
        if isinstance(value, bool):
            value = "true" if value else "false"
        cmd.append(f"--{key}={value}")
    cmd += [
        f"--runs={runs}",
        f"--cuda={cuda}",
        "--use_wandb=true",
        f"--wandb_project={project}",
    ]
    return cmd


def pick_best_run(sweep, min_runs):
    """Choose the run to confirm.

    Hyperband-pruned trials still record a real ``avg_best_val_acc`` -- from a single
    lucky seed -- so ``sweep.best_run()`` can hand back a trial that never completed.
    Prefer runs that finished all ``min_runs`` search runs, and fall back to the sweep's
    own best only if none did.

    Args:
        sweep: A ``wandb.apis.public.Sweep``.
        min_runs: Number of search runs a trial must have completed.

    Returns:
        A ``(run, complete)`` tuple; ``complete`` is False when the fallback was used.
    """
    complete = []
    for run in sweep.runs:
        vector = run.summary.get("per_run_test")
        score = run.summary.get("avg_best_val_acc")
        if score is None or vector is None:
            continue
        try:
            if len(vector) >= min_runs:
                complete.append((float(score), run))
        except TypeError:
            continue
    if complete:
        return max(complete, key=lambda pair: pair[0])[1], True
    return sweep.best_run(), False


def parse_per_run_test(stdout):
    """Extract the ``PER_RUN_TEST`` vector main.py prints, or None."""
    match = re.search(r"^PER_RUN_TEST\s+(\[.*?\])\s*$", stdout, re.MULTILINE)
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(1))
    except (ValueError, SyntaxError):
        return None
    return value if isinstance(value, list) and value else None


def parse_partial_runs(stdout):
    """Salvage the per-run vector from ``RUN_RESULT`` lines when the run died.

    ``PER_RUN_TEST`` is printed only after every run finishes, so an OOM at run 7 of 10
    used to discard the six that succeeded. main.py now emits one ``RUN_RESULT``
    line per completed run, so a partial confirmation is still worth something --
    reported with its real ``n``, never padded.

    Returns:
        The list of per-run test accuracies, or None if not even one run finished.
    """
    values = [float(m) for m in
              re.findall(r"^RUN_RESULT\s+\d+\s+test=([0-9.]+)", stdout, re.MULTILINE)]
    return values or None


def wait_for_free_gpu(cuda, timeout=900, poll=15):
    """Block until no other process holds memory on GPU ``cuda``.

    Back-to-back runs can fail with a driver-level ``CUDA error: out of memory`` even
    on datasets far too small to fill 24 GB (cora, texas, 500-node synthetics): the
    previous subprocess has not released its VRAM yet when the next one starts.
    Serialize explicitly.

    A missing or unparseable nvidia-smi is not fatal -- we simply do not wait.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--id={cuda}", "--query-compute-apps=pid,used_memory",
                 "--format=csv,noheader"],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return True
        if out.returncode != 0:
            return True
        busy = [ln for ln in out.stdout.strip().splitlines() if ln.strip()]
        if not busy:
            return True
        print(f"           waiting for GPU {cuda}: {len(busy)} process(es) still on it")
        time.sleep(poll)
    print(f"           GPU {cuda} still busy after {timeout}s; starting anyway")
    return False
