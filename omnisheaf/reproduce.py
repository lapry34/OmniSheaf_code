"""Reproduce the OmniSheaf results reported in the paper's tables.

``configs/paper.json`` holds the configuration of every OmniSheaf cell of the paper's
result tables (25 datasets, 118 cells), together with the number it reports. This script
turns a cell into a ``main.py`` command, runs it on the 10 standard splits and prints
the paper value next to the one obtained.

Usage (from inside ``omnisheaf/``)::

    python reproduce.py --list                                   # every cell
    python reproduce.py --dname roman --family OmniCopreSheafTransformer
    python reproduce.py --dname roman --family OmniCopreSheafTransformer --dry-run
    python reproduce.py --dname roman --all                      # every family on roman
"""

import argparse
import json
import pathlib
import re
import subprocess
import sys

from sweep_utils import _SKIP_KEYS, MAIN, argparse_flags

HERE = pathlib.Path(__file__).resolve().parent
CONFIGS = HERE / "configs" / "paper.json"
RESULT = re.compile(r"Average best test accuracy: ([0-9.]+)% \+/- ([0-9.]+)")


def command(config, flags, runs, cuda, wandb_project):
    """``main.py`` argv for a stored configuration (unknown keys are dropped)."""
    cmd = [sys.executable, MAIN]
    for key, value in sorted(config.items()):
        if key in _SKIP_KEYS or key not in flags or value is None:
            continue
        if isinstance(value, bool):
            value = "true" if value else "false"
        cmd.append(f"--{key}={value}")
    cmd += [f"--runs={runs}", f"--cuda={cuda}"]
    if wandb_project:
        cmd += ["--use_wandb=true", f"--wandb_project={wandb_project}"]
    else:
        cmd += ["--use_wandb=false"]
    return cmd


def run_cell(dname, family, rec, flags, a):
    cmd = command(rec["config"], flags, a.runs, a.cuda, a.wandb_project)
    paper = f"{rec['test_mean']:.2f} +- {rec['test_std']:.2f}"
    print(f"== {dname} / {family}  (paper: {paper})")
    print(" ".join(cmd[1:]), flush=True)
    if a.dry_run:
        return 0
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if proc.returncode:
        sys.stdout.write(proc.stdout[-2000:])
        sys.stderr.write(proc.stderr[-2000:])
    m = RESULT.search(proc.stdout)
    got = f"{float(m.group(1)):.2f} +- {float(m.group(2)):.2f}" if m else "no result"
    print(f"   paper {paper}   obtained {got}")
    return proc.returncode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dname")
    p.add_argument("--family", help="e.g. OmniDeepSheaf, OmniCopreSheafTransformer")
    p.add_argument("--all", action="store_true", help="every family of --dname")
    p.add_argument("--runs", type=int, default=10, help="number of splits (default 10)")
    p.add_argument("--cuda", default="0", help="GPU index, -1 for CPU")
    p.add_argument("--wandb-project", default=None, help="log to W&B (default: off)")
    p.add_argument("--list", action="store_true", help="list the stored cells")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = p.parse_args(argv)

    cells = json.loads(CONFIGS.read_text(encoding="utf-8"))["cells"]
    if a.list or not a.dname:
        for dname, fams in sorted(cells.items()):
            for fam, rec in sorted(fams.items()):
                print(
                    f"{dname:58s} {fam:26s} {rec['method']:34s} "
                    f"{rec['test_mean']:6.2f} +- {rec['test_std']:.2f}"
                )
        return 0
    if a.dname not in cells:
        p.error(f"unknown dataset {a.dname}; see --list")
    if a.all:
        todo = sorted(cells[a.dname])
    elif a.family in cells[a.dname]:
        todo = [a.family]
    else:
        p.error(f"no stored cell for {a.dname} / {a.family}; see --list")
    flags = argparse_flags(str(HERE / MAIN))
    codes = [run_cell(a.dname, fam, cells[a.dname][fam], flags, a) for fam in todo]
    return max(codes)


if __name__ == "__main__":
    sys.exit(main())
