"""Build the additional-experiment tables from what the runner left in W&B.

Reads the final project (confirm / train runs, outcome records) and
``configs/paper.json`` (the results reported in the paper), and writes one Markdown
table and one CSV per experiment to ``experiments/results/``. Safe to run at any time:
missing cells are shown as ``--`` (not run yet) or the recorded outcome (``OOM``).

    python -m experiments.collect                 # all experiments
    python -m experiments.collect --exp e1,e2     # a subset

Accuracy is mean +- std of test accuracy over the 10 runs.
"""

import argparse
import csv
import math
import pathlib
import sys

from experiments import plan as E

RESULTS = pathlib.Path(__file__).resolve().parent / "results"


# ------------------------------------------------------------------------- helpers


def fmt(mean, std=None, digits=2):
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "--"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def mean_std(vec):
    if not vec:
        return None, None
    m = sum(vec) / len(vec)
    return m, (sum((v - m) ** 2 for v in vec) / len(vec)) ** 0.5


def write(name, header, rows, notes=""):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    lines = [
        f"# {name}",
        "",
        notes,
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (RESULTS / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[{name}] {len(rows)} rows -> {RESULTS / name}.md")


# -------------------------------------------------------------------------- W&B


class Store:
    """Every additional-experiment record in the final project, indexed by job id."""

    def __init__(self, project=None, entity=None):
        import wandb

        self.api = wandb.Api(timeout=120)
        self.entity = entity or self.api.default_entity
        self.project = project or E.FINAL_PROJECT
        self.runs, self.outcomes = {}, {}
        try:
            all_runs = list(
                self.api.runs(f"{self.entity}/{self.project}", per_page=500)
            )
        except ValueError as exc:  # project not created yet: nothing to collect
            if "Could not find project" not in str(exc):
                raise
            all_runs = []
        for run in all_runs:
            jobs = [t[4:] for t in run.tags if t.startswith("job:")]
            if not jobs:
                continue
            jid = jobs[0]
            if "outcome" in run.tags:
                self.outcomes[jid] = run.config.get("outcome")
            elif run.state == "finished" and isinstance(
                run.summary.get("per_run_test"), list
            ):
                prev = self.runs.get(jid)
                if prev is None or run.created_at > prev.created_at:
                    self.runs[jid] = run

    def result(self, jid):
        """``dict`` of the job's numbers, or ``{"status": ...}`` if it has none."""
        run = self.runs.get(jid)
        if run is None:
            return {"status": self.outcomes.get(jid, "--")}
        s, c = run.summary, run.config
        vec = s.get("per_run_test")
        m, sd = mean_std(vec)
        return {
            "status": "ok",
            "test": m,
            "std": sd,
            "vec": vec,
            "val": s.get("avg_best_val_acc"),
            "params": s.get("num_params"),
            "width": s.get("param_match_width", c.get("MLP_hidden")),
            "peak_MB": s.get("max_peak_mem_MB"),
            "ms": s.get("avg_train_ms_per_step"),
            "runtime_s": s.get("avg_runtime"),
            "method": c.get("method"),
            "d": c.get("d"),
            "config": c,
            "summary": s,
        }

def acc(r):
    return fmt(r.get("test"), r.get("std")) if r.get("status") == "ok" else r["status"]


# ------------------------------------------------------------------- experiments


def table_e1(st, reported):
    header = [
        "dataset",
        "OS-Linear (factorized DSHN)",
        "maps",
        "params",
        "peak MB",
        "ms/step",
        "ODS (paper)",
        "best OS (paper)",
        "family",
        "best OS - OS-Linear",
    ]
    rows = []
    for dname in E.E1_DATASETS:
        cands = [st.result(f"e1-{dname}-oslinear-{m}") for m in ("diag", "ortho")]
        ok = [c for c in cands if c["status"] == "ok"]
        lin = max(ok, key=lambda c: c["val"] or 0) if ok else cands[0]
        ref = reported[dname]
        ods = ref.get("OmniDeepSheaf", {})
        best_fam = max(ref, key=lambda f: ref[f]["test_mean"])
        best = ref[best_fam]
        gap = (best["test_mean"] - lin["test"]) if lin["status"] == "ok" else None
        rows.append(
            [
                dname,
                acc(lin),
                (lin.get("method") or "")
                .replace("OmniPhaseSheafLinear", "")
                .replace("OmniSheafLinear", "")
                or "--",
                lin.get("params") or "--",
                fmt(lin.get("peak_MB"), digits=0),
                fmt(lin.get("ms"), digits=1),
                fmt(ods.get("test_mean"), ods.get("test_std")),
                fmt(best["test_mean"], best["test_std"]),
                E.SHORT[best_fam],
                fmt(gap),
            ]
        )
    write(
        "e1_os_linear",
        header,
        rows,
        "OS-Linear = the DSHN operator evaluated through incidences, with "
        "OmniSheaf's restriction-map predictor, tuned with ODS's search space and "
        "budget (Diag and Ortho searched separately; the better-validated one is "
        "shown). Paper columns: the results reported in the paper's tables. "
        "Peak MB / ms per step: logged by the 10-run confirm on one L4.",
    )


def table_e2(st):
    header = [
        "dataset",
        "family",
        "learned",
        "identity",
        "random (orth.)",
        "Δ identity",
        "Δ random",
        "params learned / identity / random",
        "width",
    ]
    rows = []
    for dname, fam in E.E2_CELLS:
        key = f"e2-{dname}-{E.SHORT[fam].lower()}"
        r = {m: st.result(f"{key}-{m}") for m in E.E2_MAPS}
        base = r["learned"]

        def delta(m, base=base, r=r):
            if base["status"] != "ok" or r[m]["status"] != "ok":
                return "--"
            return fmt(r[m]["test"] - base["test"])

        di = delta("identity")
        dr = delta("random")
        params = " / ".join(str(r[m].get("params", "--")) for m in E.E2_MAPS)
        widths = " / ".join(str(r[m].get("width", "--")) for m in E.E2_MAPS)
        rows.append(
            [
                dname,
                E.SHORT[fam],
                acc(base),
                acc(r["identity"]),
                acc(r["random"]),
                di,
                dr,
                params,
                widths,
            ]
        )
    write(
        "e2_restriction_maps",
        header,
        rows,
        "Each row starts from the frozen reported configuration. identity: F = I; "
        "random: one Haar-random orthogonal map per incidence, fixed for the run "
        "and redrawn per run. Both are widened (--omni_param_match) to the learned "
        "model's parameter count. Δ = variant - learned.",
    )


def table_e3(st):
    labels = [v[0] for v in E.E3_MODELS.values()]
    header = ["dataset", "lifting", "hyperedges", "avg |e|"] + labels + ["best"]
    rows = []
    for dname in E.E3_DATASETS:
        for lifting in E.E3_LIFTINGS:
            res = {}
            for key, (lab, _) in E.E3_MODELS.items():
                # Several sweeps per model (Diag/General and Ortho): report the
                # better-validated one, as in the main tables.
                cands = [st.result(j) for j in E.e3_job_ids(dname, lifting, key)]
                ok = [c for c in cands if c["status"] == "ok"]
                res[lab] = max(ok, key=lambda c: c["val"] or 0) if ok else cands[0]
            ok = {k: v for k, v in res.items() if v["status"] == "ok"}
            best = max(ok, key=lambda k: ok[k]["test"]) if ok else "--"
            any_ok = next(iter(ok.values()), {})
            s = any_ok.get("summary", {}) if any_ok else {}
            rows.append(
                [
                    dname,
                    lifting,
                    s.get("lift_num_hyperedges", "default"),
                    fmt(s.get("lift_avg_edge_size")),
                    *[acc(res[lab]) for lab in labels],
                    best,
                ]
            )
    write(
        "e3_liftings",
        header,
        rows,
        f"Same tuning budget for every model and lifting ({E.E3_TRIALS} "
        f"random trials of {E.SEARCH_RUNS} runs per sweep; OCS-T and ODS sweep Diag/General "
        "and Ortho maps separately and report the better-validated one), best "
        "validation trial confirmed on 10 runs. 2uniform: one hyperedge per directed edge; 2hop: "
        "tail v, heads within two out-hops.",
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--exp", default="e1,e2,e3")
    p.add_argument("--project", default=None)
    a = p.parse_args()
    reported = E.reported_configs()
    st = Store(project=a.project)
    print(
        f"{len(st.runs)} result runs, {len(st.outcomes)} outcome records "
        f"in {st.entity}/{st.project}"
    )
    todo = set(a.exp.split(","))
    if "e1" in todo:
        table_e1(st, reported)
    if "e2" in todo:
        table_e2(st)
    if "e3" in todo:
        table_e3(st)
    return 0


if __name__ == "__main__":
    sys.exit(main())
