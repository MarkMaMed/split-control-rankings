# User guide · Split-control ranking audit

[Overview](README.md) · [Reviewer guide](REVIEW.md) · [Table and figure index](PAPER_MAP.md) · [User guide](USAGE.md)

## Installation

Start with a clean clone or a downloaded ZIP extracted to a writable directory. Run commands from the directory containing [reproduce.py](reproduce.py). The [quick start](README.md#quick-start) uses a virtual environment. If you prefer Conda, use the following commands instead of the virtual environment and pip steps.

```bash
conda env create -f environment.yml
conda activate split-control-rankings
```

Internet access or a local package cache is needed for installation. The standard replay and the example below run offline. The test environment used CPython 3.14.3 on Windows and the packages listed in [requirements.txt](requirements.txt).

## Try the rank audit

```bash
python examples/audit_forecasts.py
```

The [example](examples/audit_forecasts.py) constructs three synthetic forecasts for eight conditions, runs the [audit](analysis/ranking/rank_audit.py) with 128 permutations and removes the temporary input. It intentionally gives the first forecast an advantage.

```text
m=20  selected=0  leaders=[0]  eligible=[0]
m=40  selected=0  leaders=[0]  eligible=[0]
```

Indices start at zero. `selected` minimizes the upper bound on the deficit. `leaders` lists models with a strictly positive lower bound against every competitor. `eligible` lists those whose deficit bound is at most `epsilon`. A selected model can have an unresolved lead.

## Audit your own predictions

Store a NumPy archive outside the checkout with three aligned, numeric arrays. Match feature order and scale across all three arrays, and match condition order between forecasts and targets.

| Key | Axes | Example shape |
|---|---|---|
| `P` | models × conditions × features | `3 × 8 × 32` |
| `Y` | conditions × features | `8 × 32` |
| `C` | control cells × features | `80 × 32` |

```bash
python analysis/ranking/rank_audit.py ../forecasts.npz --sizes 20 40 --draws 128 --seed 42 --alpha 0.05 --epsilon 0.005
```

The command prints JSON. Inspect `rows` for each control-group size `m`. Compare `deterministic` with `refined` for the effect of sampling. Declare sizes before sampling and provide at least `2m` controls for each disjoint pair. The reference implementation uses dense Gram matrices. Start small. If the nonzero-length check fails, inspect constant or degenerate centered vectors before interpreting a ranking.

## Run and verify

| Command | Purpose |
|---|---|
| `python reproduce.py --check-only` | Check the SHA-256 digest of each listed file with Python's standard library. |
| `python reproduce.py --quick` | Enumerate small control pools, test zero variance and inspect `checks.json`. |
| `python reproduce.py` | Run the complete offline analysis and write `paper_check.json` and figures. |
| `python reproduce.py --output ../analysis-runs` | Use a different output parent for the full run. |

The driver copies listed inputs to temporary storage. Successful runs create separate folders under the output parent. Follow the path printed on the final line. Keep original inputs unchanged so that checksums remain verifiable.

## Data access

The main benchmark uses the [Zenodo prediction archive](https://zenodo.org/records/16092690) and [processed measurements](https://doi.org/10.6084/m9.figshare.24049200.v3). The matched workflow uses the [rep4rev-v1 release](https://github.com/xinyizhanglab/perturbation-decomposition/releases/tag/rep4rev-v1). Other transfer banks include [Replogle-Nadig-Models](https://huggingface.co/datasets/arcinstitute/Replogle-Nadig-Models) and [PT-RAG](https://huggingface.co/datasets/difra00/PT-RAG). The manuscript describes filtering, alignment, predictors and overlaps between splits.

`moments/`, `witness/`, `paired_scores/` and `feature_panels/` provide aggregate inputs. The files in `analysis/` include the sequential checks, plots, archived checkpoints and expected summaries. `verify.py` is an internal driver for `reproduce.py`. It requires the temporary layout created by the runner. This release does not include the historical raw input staging scripts or source model weights.

Access to third-party datasets and pretrained models depends on the terms of their original providers. Keep external archives, credentials and private outputs outside the checkout.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Installation cannot resolve a pinned package | Check `python --version`, the active environment and wheel availability for your platform. Try `python -m pip check` after installation. |
| An input is missing or its checksum differs | Run `python reproduce.py --check-only` in a clean copy. Check for local edits, line-ending changes and incomplete downloads. |
| Assertions are disabled | Start a normal Python process without `-O` or `PYTHONOPTIMIZE`. |
| The quick run has no `paper_check.json` | Run `python reproduce.py` for the full paper comparison. |
| A numerical check fails | Use the first failing script and the [index](PAPER_MAP.md) to isolate the table. Compare the same input bank, budget and units. |
| A PDF looks slightly different | Inspect the plotted values, labels and geometry. Fonts and PDF metadata can differ across systems. |

For a pristine archive or a clean Git checkout, `python reproduce.py --release-check` also checks the file inventory. On a ZIP extraction, run this before creating an environment or other files inside the extracted folder.
