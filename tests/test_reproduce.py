"""configs/paper.json and reproduce.py (no GPU, no W&B)."""

import json
import pathlib

import main
import reproduce
from sweep_utils import argparse_flags

CELLS = json.loads(reproduce.CONFIGS.read_text(encoding="utf-8"))["cells"]


def test_every_paper_cell_is_present():
    assert len(CELLS) == 25
    assert sum(len(f) for f in CELLS.values()) == 118


def test_paper_cells_use_known_methods_and_flags():
    flags = argparse_flags(str(pathlib.Path(main.__file__)))
    for dname, fams in CELLS.items():
        for fam, rec in fams.items():
            assert rec["method"] in main._OMNI_METHODS, (dname, rec["method"])
            assert rec["method"].startswith(fam)
            assert rec["config"]["dname"] == dname
            assert set(rec["config"]) <= flags, (dname, set(rec["config"]) - flags)


def test_command_parses_with_main_parser():
    rec = CELLS["roman"]["OmniCopreSheafTransformer"]
    flags = argparse_flags(str(pathlib.Path(main.__file__)))
    cmd = reproduce.command(rec["config"], flags, 10, "-1", None)
    args = main.build_parser().parse_args(cmd[2:])
    assert args.method == rec["method"] and args.runs == 10
    assert args.use_wandb is False
