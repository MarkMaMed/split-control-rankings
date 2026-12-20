# Certifying Virtual Cell Rankings under Split-Control Evaluation

**Ziang Ma and Kunpeng Liu**

How much can the winner change when the benchmark uses different numbers of control cells? This repository checks expected rankings for a fixed prediction bank under split-control sampling. It includes a small-array audit for new forecasts and a replay of the archived numerical analysis.

The supplied inputs are fixed score streams, moment summaries and archived reference outputs. The replay is conditional on those inputs. It does not train models, recover individual cells or reconstruct historical run times.

## Match results to the paper

Use the [table and figure map](PAPER_MAP.md) to find each experiment. The full command writes `paper_check.json` in its result directory. The main run checks nine numerical tables. The seed schedule in Table 8 describes the original design. Reconstructing original training runs requires external inputs.

## Run from a fresh checkout

Use the repository root as the working directory. The offline analysis was tested on a CPU with CPython 3.14.3 on Windows. The requirements file pins the direct dependencies used for that test. Package installation needs an internet connection or a local wheel cache. All analysis commands below run without a network connection.

```bash
python -m venv .venv
# Activate in Bash or zsh
source .venv/bin/activate
# In Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead.
python -m pip install -r requirements.txt
python reproduce.py --quick
python reproduce.py
```

Conda users can replace the environment creation and pip steps with the following commands.

```bash
conda env create -f environment.yml
conda activate split-control-rankings
```

The quick run checks exact enumeration and zero-variance cases and writes the small diagnostic report to checks.json. The full run includes the main analyses and figure generation. Each successful run writes a new directory under `outputs/`. Use `--output` to select a different parent. The runner copies the tracked inputs to a temporary directory before executing the analysis. Tracked inputs are left unchanged.

```bash
python reproduce.py --check-only
python reproduce.py --output outputs
```

If installation fails, check that the environment uses CPython 3.14 and that pip has binary wheels available for your platform. The integrity check uses only Python's standard library. Run with assertions enabled. If it fails after a download, check for missing files or line-ending conversions before investigating numerical differences.

## What to check

| Result | File in the run directory | Expected result |
|---|---|---|
| Main Norman comparison | `analysis/ranking/summary.json` | 2,111 of 2,280 decisions certified before sampling and 2,253 after 1,024 permutations |
| Budget dependence | `analysis/ranking/budget_value.json` and `checks.json` in the same folder | At 1,024 draws the budget-aware deficit bound is about 0.000634 |
| Panel and allocation sensitivity | `analysis/ranking/gridreport.json` and `roles_summary.json` | Width grid and disjoint control roles |
| Calibration | `analysis/calibration/grid.json` | Validation-based rescaling |
| Independent workflow | `analysis/transfer/joint_report.json` | Matched model comparisons across folds |
| Figures 1–3 | `figures/decision.pdf`, `limits.pdf`, `transfer.pdf` | Three vector figures |

The full verifier checks 80 feature settings, compares recalculated floating-point summaries with absolute and relative tolerances of 1e-10, compares Boolean outputs exactly, and checks 11 external moment banks. The output folders contain both the verified summaries and their supporting records. A change of rendering library can affect PDF bytes.

## Apply the rank audit to your own forecasts

Run the following small example in the active environment. It creates synthetic inputs for a smoke test. The example is independent of the reported experiments.

```bash
python -c "import numpy as np; from pathlib import Path; Path('inputs').mkdir(exist_ok=True); r=np.random.default_rng(4); np.savez('inputs/demo.npz', P=r.normal(size=(3,8,32)), Y=r.normal(size=(8,32)), C=r.normal(size=(80,32)))"
python analysis/ranking/rank_audit.py inputs/demo.npz --sizes 20 40 --draws 128 --seed 42 --alpha 0.05 --epsilon 0.005
```

The arrays must be aligned on the same feature scale. `P` has dimensions models × conditions × features, `Y` has conditions × features, and `C` has controls × features. Two disjoint groups of size `m` require at least `2m` controls. The reference implementation uses dense Gram matrices and requires nonzero lengths. Declare sizes before drawing permutations. Output model indices start at zero. An unresolved comparison does not establish a tie.

## Data and statistical scope

The main benchmark uses the [Zenodo prediction archive](https://zenodo.org/records/16092690) and [processed measurements](https://doi.org/10.6084/m9.figshare.24049200.v3). The matched workflow uses the [rep4rev-v1 release](https://github.com/xinyizhanglab/perturbation-decomposition/releases/tag/rep4rev-v1). Other transfer banks include [Replogle-Nadig-Models](https://huggingface.co/datasets/arcinstitute/Replogle-Nadig-Models) and [PT-RAG](https://huggingface.co/datasets/difra00/PT-RAG). The manuscript describes filtering, alignment, predictors and overlaps between splits.

`moments/`, `witness/`, `paired_scores/` and `feature_panels/` provide aggregate inputs. The files in `analysis/` include the sequential checks, plots, archived checkpoints and expected summaries. `verify.py` is an internal driver for `reproduce.py`. It requires the temporary layout created by the runner. This release does not include the historical raw input staging scripts or source model weights.

## Check before sharing

Use `python reproduce.py --release-check` on a freshly extracted release before creating an environment, or after staging the initial Git commit. It compares the exact inventory and, in Git, the staged bytes against this release. It reports missing and extra files. Run `--check-only` for a normal integrity check after installation. A file inventory cannot check permissions granted by a provider.

The documentation credits the two manuscript authors. Raw measurements, individual prediction archives, fitted weights, private working directories and new run outputs are outside this release. Keep new data and external replays outside the repository. The public inputs are study-derived scores, aggregate statistics or protocol metadata. See the original providers for access terms.

## Citation and data use

See [CITATION.cff](CITATION.cff) for the authors and title. Record the commit used for each analysis. Use of third-party datasets and pretrained models remains subject to the terms of the original providers. Keep private inputs and credentials outside the repository.
