# OmniSheaf: Unifying Sheaf Hypergraph Networks via Efficient Universal Approximators

Code for the ICLR 2027 paper *OmniSheaf: Unifying Sheaf Hypergraph Networks via Efficient Universal Approximators*.
OmniSheaf attaches a learned cellular sheaf to the two-stage node → hyperedge → node message
passing of AllSet and learns both multiset functions. It never forms a sheaf Laplacian, so its cost
is linear in the number of incidences, and it covers undirected and directed hypergraphs.

The method, results and paper are on the project page: **https://www.gabrieleonorato.com/OmniSheaf/**

<p align="center">
  <img src="assets/sheaf_figure.png" alt="Cellular sheaf on a graph and on a hypergraph" width="90%">
</p>

## Models

| paper name | `--method` |
|---|---|
| OmniDeepSheaf | `OmniDeepSheaf{Diag,Ortho,General}` |
| OmniSheafTransformer | `OmniSheafTransformer{Diag,Ortho,General}` |
| OmniPhaseSheaf | `OmniPhaseSheaf{Diag,Ortho,General}` |
| OmniPhaseSheaf-T | `OmniPhaseSheafTransformer{Diag,Ortho,General}` |
| OmniCopreSheaf | `OmniCopreSheaf{Diag,Ortho,General}` |
| OmniCopreSheaf-T | `OmniCopreSheafTransformer{Diag,Ortho,General}` |

The suffix selects the restriction maps (diagonal, orthogonal or general) and `--d` the stalk
dimension. The models are in `omnisheaf/models/omnisheaf.py`; `main.py` also runs all the baselines
of the paper (DSHN and DSHNLight are `SheafGeDiDiag`, without and with `--light=true`).

## Setup

```bash
git clone https://github.com/lapry34/OmniSheaf_code.git
cd OmniSheaf_code
uv sync
```

Or use `pip install -r requirements.txt`.

On macOS run `export LDFLAGS="${LDFLAGS/--no-as-needed/}"` before `uv sync`. The `Ortho` maps
compile a C++ extension (`torch-householder`) on first use, so they need a C++ toolchain.

All datasets are in the repository, except `telegram`, `cornell`, `texas` and `wisconsin`, which
are downloaded on first use. The undirected datasets (`cora_und`, `citeseer_und`, `pubmed_und`,
`cora_ca`, `dblp_ca`, `senate-committees`, `house-committees`, `congress-bills`) are read from
`AllSet_all_raw_data/`; every other `--dname` is a directed dataset.

## Reproducing the results

`omnisheaf/configs/paper.json` holds the configuration of every OmniSheaf result in the paper's
tables. `reproduce.py` runs one on the 10 standard splits and prints it next to the reported number:

```bash
cd omnisheaf
uv run python reproduce.py --list
uv run python reproduce.py --dname roman --family OmniCopreSheafTransformer
uv run python reproduce.py --dname roman --all
```

GPU training is not bit-for-bit deterministic, so re-runs differ from the reported numbers by
run-to-run variation. To train a model directly:

```bash
uv run python main.py --method OmniCopreSheafTransformerOrtho --dname roman \
    --d 4 --MLP_hidden 64 --All_num_layers 2 --runs 10 --use_wandb false
```

- **Hyperparameter search:** the search spaces are in `omnisheaf/configs/base/`. Run
  `python configs/apply_changes.py` to expand them into one W&B sweep per dataset, then
  `wandb sweep` / `wandb agent` with `OMNISHEAF_PYTHON="$(which python)"`. Each sweep
  stops after 150 random trials (`run_cap`), each run on the 10 splits, as in Appendix D.2.
- **Ablations:** `omnisheaf/experiments/` runs them as one resumable plan on W&B:
  e1 OS-Linear (`--method OmniSheafLinear*`), e2 learned vs identity vs random restriction maps
  (`--omni_maps`), e3 graph-to-hypergraph liftings (`--lifting`). Use
  `python -m experiments.runner run --machine I/N`, then `python -m experiments.collect` for the
  tables.
- **Tests:** `uv run --group dev pytest` (CPU only).

## Citation

```bibtex
@inproceedings{onorato2027omnisheaf,
  title     = {{OmniSheaf}: Unifying Sheaf Hypergraph Networks via Efficient Universal Approximators},
  author    = {Onorato, Gabriele and Bastian, Nathaniel D. and Restuccia, Francesco},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=mkkTktP6Y1}
}
```

This code builds on the repositories of DSHN, Sheaf Hypergraph Networks and AllSet; please also
cite them:

```bibtex
@inproceedings{mule2026directional,
  title     = {Directional Sheaf Hypergraph Networks: Unifying Learning on Directed and Undirected Hypergraphs},
  author    = {Mule, Emanuele and Fiorini, Stefano and Purificato, Antonio and Siciliano, Federico and Coniglio, Stefano and Silvestri, Fabrizio},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=d1hQkcDy7c}
}

@inproceedings{duta2023sheaf,
 author = {Duta, Iulia and Cassar\`{a}, Giulia and Silvestri, Fabrizio and Li\'{o}, Pietro},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {A. Oh and T. Neumann and A. Globerson and K. Saenko and M. Hardt and S. Levine},
 pages = {12087--12099},
 publisher = {Curran Associates, Inc.},
 title = {Sheaf Hypergraph Networks},
 url = {https://proceedings.neurips.cc/paper_files/paper/2023/file/27f243af2887d7f248f518d9b967a882-Paper-Conference.pdf},
 doi = {10.52202/075280-0529},
 volume = {36},
 year = {2023}
}

@inproceedings{chien2022allset,
title={You are AllSet: A Multiset Function Framework for Hypergraph Neural Networks},
author={Eli Chien and Chao Pan and Jianhao Peng and Olgica Milenkovic},
booktitle={International Conference on Learning Representations},
year={2022},
url={https://openreview.net/forum?id=hpBTIv2uy_E}
}
```

## License

The OmniSheaf code is released under [CC BY-NC-ND 4.0](LICENSE). The files derived from the
[DSHN code](https://github.com/EmaMule/DirectionalSheafHypergraphs) remain under the
[Apache License 2.0](LICENSE-DSHN), and the parts that originate from the
[AllSet](https://github.com/jianhao2016/AllSet) and [ED-HNN](https://github.com/Graph-COM/ED-HNN)
code remain under the MIT License ([LICENSE-AllSet](LICENSE-AllSet),
[LICENSE-EDHNN](LICENSE-EDHNN)); [NOTICE](NOTICE) lists which files are which and credits
the other code they build on.

## Acknowledgements

The authors wish to thank Luke Braithwaite, who provided motivating context and inspired the
authors to independently explore and develop the paper. We also sincerely thank Emanuele Mule,
Fabrizio Silvestri, and Pietro Liò for the insightful discussions and valuable feedback on sheaf
networks. Special thanks to the authors of [DSHN](https://github.com/EmaMule/DirectionalSheafHypergraphs), [Sheaf Hypergraph Networks](https://github.com/IuliaDuta/sheaf_HNN), [AllSet](https://github.com/jianhao2016/AllSet), [ED-HNN](https://github.com/Graph-COM/ED-HNN) and [GeDi-HNN](https://github.com/Stefa1994/GeDi-HNN) for releasing their code.

This work was supported in part by U.S. National Science Foundation (NSF) under Grants
CNS-2312875 and OAC-2530896, Defense Advanced Research Projects Agency (DARPA) under Cooperative
Agreement D25AC00374-00, Office of Naval Research (ONR) under Award N00014-23-1-2221, and the Air
Force Office of Scientific Research (AFOSR) under Award FA9550-23-1-0261.