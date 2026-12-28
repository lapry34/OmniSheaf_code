"""The additional-experiment plan: every job, its budget and its cost estimate.

Pure and deterministic: ``build_jobs()`` returns the same job list on every machine,
which is what lets ``runner.py --machine I/N`` split it without coordination. Nothing
here touches W&B or the GPU.

Experiments (numbering as in the README):

1. ``e1``  OS-Linear -- the factorized DSHN operator with OmniSheaf's predictor, tuned
   with ODS's search space and trial budget. 7 datasets x {Diag, Ortho}.
2. ``e2``  Restriction maps -- learned vs identity vs fixed random orthogonal, at the
   frozen reported configuration, parameter-matched. 5 datasets x 2 families x 3.
3. ``e3``  Lifting -- default / 2-uniform / 2-hop on roman, chameleon, cora; four
   models, one short tuning budget shared by all.
"""

import copy
import importlib.util
import json
import os
import pathlib
from dataclasses import dataclass, field

import yaml

HERE = pathlib.Path(__file__).resolve().parent
PKG_DIR = HERE.parent
SEARCH_PROJECT = os.environ.get(
    "OMNISHEAF_SEARCH_PROJECT", "OmniSheaf-experiments-search"
)
FINAL_PROJECT = os.environ.get("OMNISHEAF_EXP_PROJECT", "OmniSheaf-experiments")
CONFIRM_RUNS = 10
# Splits per search trial and trials per sweep (Appendix D.2), for every experiment.
SEARCH_RUNS = 10
TRIALS = 150


@dataclass
class Job:
    """One unit of work, owned end to end by one machine."""

    id: str
    exp: str
    kind: str  # "sweep" | "train"
    hours: float  # estimated wall clock on one L4, used only for sharding
    spec: dict
    phase: str = "A"
    deps: tuple = field(default_factory=tuple)


# --------------------------------------------------------------------------- inputs


def _load_caps():
    """``apply_heavy_caps`` from configs/apply_changes.py (not a package)."""
    path = PKG_DIR / "configs" / "apply_changes.py"
    spec = importlib.util.spec_from_file_location("apply_changes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.apply_heavy_caps


apply_heavy_caps = _load_caps()


def base_params(template):
    """``parameters`` block of ``configs/base/<template>.yaml`` (deep copy)."""
    with open(
        PKG_DIR / "configs" / "base" / f"{template}.yaml", encoding="utf-8"
    ) as fh:
        return copy.deepcopy(yaml.safe_load(fh)["parameters"])


def reported_configs():
    """The configurations of the paper's tables (``configs/paper.json``), per cell."""
    with open(PKG_DIR / "configs" / "paper.json", encoding="utf-8") as fh:
        return json.load(fh)["cells"]


# ------------------------------------------------------------------- cost estimates
# Seconds per training step of an ODS-sized model at a typical sampled configuration
# on one L4, and the relative cost of each model. Calibrated on the paper's
# 10-run confirmation runs (median avg_runtime per run): senate 5 s,
# house 24 s, EU 105 s, telegram 24 s, cora 22 s, chameleon 49 s, squirrel 58 s,
# Dataset-1 267 s, roman 180 s. Only used to balance machines.
STEP_S = {
    "senate-committees": 0.012,
    "house-committees": 0.04,
    "EU": 0.12,
    "telegram": 0.03,
    "cora": 0.03,
    "chameleon": 0.06,
    "squirrel": 0.1,
    "Dataset-1": 0.35,
    "roman": 0.2,
}
MODEL_MULT = {
    "ODS": 1.0,
    "OST": 1.6,
    "OCS-T": 2.5,
    "OPS-T": 3.5,
    "OS-Linear": 0.6,
    "DSHNLight": 1.3,
    "DSHN": 4.0,
    "GeDi": 0.6,
}
LIFT_MULT = {"default": 1.0, "2uniform": 1.3, "2hop": 2.0}
EPOCHS_EFF = 450  # 500 epochs with early stopping at 200
EVAL_FACTOR = 1.35  # per-epoch evaluation forward
PROC_OVERHEAD_S = 40  # interpreter start, dataset load, W&B init


def run_hours(dname, model, runs, lifting="default", scale=1.0):
    step = STEP_S[dname] * MODEL_MULT[model] * LIFT_MULT[lifting] * scale
    return (runs * EPOCHS_EFF * step * EVAL_FACTOR + PROC_OVERHEAD_S) / 3600


def sweep_hours(dname, model, trials, search_runs, lifting="default"):
    prune = 0.75 if search_runs > 1 else 1.0  # hyperband needs >1 point per trial
    search = trials * run_hours(dname, model, search_runs, lifting) * prune
    return search + run_hours(dname, model, CONFIRM_RUNS, lifting)


# ----------------------------------------------------------------------- job makers


def sweep_config(job_id, exp, params, method_values, dname, extra=None):
    """A complete W&B sweep config, in the conventions of configs/base/."""
    params = copy.deepcopy(params)
    params["method"] = {"values": list(method_values)}
    params["dname"] = {"value": dname}
    params["exp_name"] = {"value": exp}
    params["wandb_tags"] = {"value": f"job:{job_id},search"}
    for key, value in (extra or {}).items():
        params[key] = value
    return {
        "name": f"rb_{job_id}",
        "program": "main.py",
        # OMNISHEAF_PYTHON pins the trial interpreter; see configs/base/*.yaml.
        "command": ["${env}", "${envvar:OMNISHEAF_PYTHON}", "${program}", "${args}"],
        "method": "random",
        "metric": {"name": "avg_best_val_acc", "goal": "maximize"},
        "early_terminate": {"type": "hyperband", "min_iter": 1, "eta": 3},
        "parameters": params,
    }


def sweep_job(
    job_id, exp, params, methods, dname, trials, search_runs, hours, extra=None
):
    params = copy.deepcopy(params)
    params["runs"] = {"value": search_runs}
    cfg = sweep_config(job_id, exp, params, methods, dname, extra)
    return Job(
        job_id,
        exp,
        "sweep",
        hours,
        {
            "sweep": cfg,
            "trials": trials,
            "search_runs": search_runs,
            "confirm_runs": CONFIRM_RUNS,
        },
    )


def train_job(job_id, exp, args, hours):
    return Job(job_id, exp, "train", hours, {"args": dict(args)})


# --------------------------------------------------------------- experiment 1 (e1)
# Same trial budget as the main experiments (Appendix D.2): 150 trials of 10 runs per
# dataset.
E1_DATASETS = {
    "senate-committees": ("undirected", TRIALS),
    "house-committees": ("undirected", TRIALS),
    "EU": ("directed", TRIALS),
    "telegram": ("directed", TRIALS),
    "squirrel": ("directed", TRIALS),
    "Dataset-1": ("directed", TRIALS),
    "roman": ("directed", TRIALS),
}
# OS-Linear's own knobs: DSHN's two normalizers. Everything else is ODS's space.
E1_EXTRA = {
    "omni_exact_norm": {"values": ["left", "sym"]},
    "omni_exact_add_identity": {"values": ["false", "true"]},
}


def exp1():
    jobs = []
    for dname, (kind, trials) in E1_DATASETS.items():
        for maps in ("Diag", "Ortho"):
            # Undirected suite: the q = 0 family, searched like OmniDeepSheaf.
            # Directed: the phase family, searched like OmniPhaseSheaf (q included).
            if kind == "undirected":
                template = "OmniDeepSheaf" + ("Ortho" if maps == "Ortho" else "")
                method = f"OmniSheafLinear{maps}"
            else:
                template = "OmniPhaseSheaf" + ("Ortho" if maps == "Ortho" else "")
                method = f"OmniPhaseSheafLinear{maps}"
            params = apply_heavy_caps(base_params(template), dname)
            if maps == "Diag":
                params["d"] = {
                    "distribution": "int_uniform",
                    "min": 1,
                    "max": params["d"]["max"],
                }
            jid = f"e1-{dname}-oslinear-{maps.lower()}"
            hours = sweep_hours(dname, "OS-Linear", trials, SEARCH_RUNS)
            jobs.append(
                sweep_job(
                    jid, "e1", params, [method], dname, trials, SEARCH_RUNS, hours,
                    extra=E1_EXTRA,
                )
            )
    return jobs


# --------------------------------------------------------------- experiment 2 (e2)
# ODS everywhere, plus each dataset's attention family: OST on the undirected suite
# (the copresheaf variant needs directed incidences), OCS-T on the directed sets.
E2_CELLS = [
    ("senate-committees", "OmniDeepSheaf"),
    ("senate-committees", "OmniSheafTransformer"),
    ("house-committees", "OmniDeepSheaf"),
    ("house-committees", "OmniSheafTransformer"),
    ("roman", "OmniDeepSheaf"),
    ("roman", "OmniCopreSheafTransformer"),
    ("EU", "OmniDeepSheaf"),
    ("EU", "OmniCopreSheafTransformer"),
    ("Dataset-1", "OmniDeepSheaf"),
    ("Dataset-1", "OmniCopreSheafTransformer"),
]
E2_MAPS = ("learned", "identity", "random")
SHORT = {
    "OmniDeepSheaf": "ODS",
    "OmniSheafTransformer": "OST",
    "OmniCopreSheafTransformer": "OCS-T",
    "OmniPhaseSheafTransformer": "OPS-T",
    "OmniCopreSheaf": "OCS",
    "OmniPhaseSheaf": "OPS",
}


def exp2(reported=None):
    # Every row starts from the configuration reported in the paper's tables.
    reported = reported or reported_configs()
    jobs = []
    for dname, fam in E2_CELLS:
        rec = reported[dname][fam]
        for maps in E2_MAPS:
            args = dict(rec["config"])
            args.update(
                dname=dname,
                runs=CONFIRM_RUNS,
                exp_name="e2",
                omni_maps=maps,
                omni_param_match=maps != "learned",
            )
            jid = f"e2-{dname}-{SHORT[fam].lower()}-{maps}"
            hours = run_hours(dname, SHORT[fam], CONFIRM_RUNS)
            jobs.append(train_job(jid, "e2", args, hours))
    return jobs


# --------------------------------------------------------------- experiment 3 (e3)
# DSHN-family sweeps on roman: capped like the heavy datasets of the main experiments.
_ROMAN_SHEAF_CAPS = {
    "MLP_hidden": {"distribution": "categorical", "values": [32, 64, 128]},
    "d": {"distribution": "int_uniform", "min": 1, "max": 4},
    "sheaf_num_layers": {"distribution": "int_uniform", "min": 1, "max": 3},
}


def _baseline_params(template, dname):
    params = base_params(template)
    if dname == "roman":
        params.update(copy.deepcopy(_ROMAN_SHEAF_CAPS))
    return params


E3_DATASETS = ("roman", "chameleon", "cora")
E3_LIFTINGS = ("default", "2uniform", "2hop")
E3_TRIALS = TRIALS
# key -> (label, [(group, template, methods), ...]). The OmniSheaf models are tuned as in
# the main tables: one sweep over Diag/General maps and one over Ortho maps, and the
# better-validated of the two is reported. A group of "" means a single sweep.
E3_MODELS = {
    "ocst": (
        "OCS-T",
        [
            ("diaggeneral", "OmniCopreSheafTransformer",
             ["OmniCopreSheafTransformerDiag", "OmniCopreSheafTransformerGeneral"]),
            ("ortho", "OmniCopreSheafTransformerOrtho",
             ["OmniCopreSheafTransformerOrtho"]),
        ],
    ),
    "ods": (
        "ODS",
        [
            ("diaggeneral", "OmniDeepSheaf",
             ["OmniDeepSheafDiag", "OmniDeepSheafGeneral"]),
            ("ortho", "OmniDeepSheafOrtho", ["OmniDeepSheafOrtho"]),
        ],
    ),
    "dshnlight": ("DSHNLight", [("", "SheafGeDiDiagLight", ["SheafGeDiDiag"])]),
    "gedi": ("GeDi", [("", "GeDi", ["GeDi"])]),
}


def e3_job_ids(dname, lifting, key):
    """Job ids of the sweeps that make up one (dataset, lifting, model) cell."""
    base = f"e3-{dname}-{lifting}-{key}"
    return [f"{base}-{group}" if group else base for group, _, _ in E3_MODELS[key][1]]


def exp3():
    jobs = []
    for dname in E3_DATASETS:
        search_runs = SEARCH_RUNS
        for lifting in E3_LIFTINGS:
            for key, (model, groups) in E3_MODELS.items():
                ids = e3_job_ids(dname, lifting, key)
                for jid, (_, template, methods) in zip(ids, groups):
                    if template.startswith("SheafGeDi"):
                        params = _baseline_params(template, dname)
                    else:  # ours and GeDi: the heavy-dataset caps of configs/apply_changes.py on roman
                        params = apply_heavy_caps(base_params(template), dname)
                    hours = sweep_hours(dname, model, E3_TRIALS, search_runs, lifting)
                    jobs.append(
                        sweep_job(
                            jid,
                            "e3",
                            params,
                            methods,
                            dname,
                            E3_TRIALS,
                            search_runs,
                            hours,
                            extra={"lifting": {"value": lifting}},
                        )
                    )
    return jobs


# ------------------------------------------------------------------------ the plan
SMOKE = os.environ.get("OMNISHEAF_SMOKE") == "1"
_SMOKE_MODEL = {
    "epochs": 2,
    "early_stopping": 200,
    "MLP_hidden": 16,
    "Classifier_hidden": 16,
    "All_num_layers": 1,
    "sheaf_num_layers": 1,
}


def smoke(jobs):
    """Shrink every job to seconds for the end-to-end pipeline test.

    Same job ids, kinds, dependencies and code paths -- only the budgets change:
    2 epochs, tiny width, 2 trials of 1 run, confirm at 2 runs.
    Enabled by ``OMNISHEAF_SMOKE=1``; pair it with throwaway W&B projects.
    """
    global CONFIRM_RUNS
    for job in jobs:
        spec = job.spec
        if job.kind == "sweep":
            params = spec["sweep"]["parameters"]
            for key, value in _SMOKE_MODEL.items():
                params[key] = {"value": value}
            if "d" in params:
                params["d"] = {"value": 2}
            params.pop("AllSet_num_heads", None)
            params["AllSet_num_heads"] = {"value": 2}
            params["runs"] = {"value": 1}
            spec.update(trials=2, search_runs=1, confirm_runs=2)
        elif job.kind == "train":
            spec["args"].update(_SMOKE_MODEL, runs=2)
            if spec["args"].get("AllSet_num_heads", 1) > 2:
                spec["args"]["AllSet_num_heads"] = 2
            spec["args"]["d"] = min(int(spec["args"].get("d", 2)), 2)
        job.hours = 0.01
    CONFIRM_RUNS = 2
    return jobs


def build_jobs(reported=None):
    jobs = exp1() + exp2(reported) + exp3()
    ids = [j.id for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    return smoke(jobs) if SMOKE else jobs


def assign(jobs, machines):
    """Longest-processing-time-first assignment of phase-A jobs to machines.

    Deterministic (ties broken by job id), so every machine computes the same split.

    Returns:
        ``[[Job, ...] per machine]``, each list in execution order (longest first).
    """
    loads = [0.0] * machines
    shards = [[] for _ in range(machines)]
    for job in sorted(
        (j for j in jobs if j.phase == "A"), key=lambda j: (-j.hours, j.id)
    ):
        i = min(range(machines), key=lambda m: (loads[m], m))
        shards[i].append(job)
        loads[i] += job.hours
    return shards
