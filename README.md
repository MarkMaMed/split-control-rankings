# Certifying Virtual Cell Rankings under Split-Control Evaluation

**Ziang Ma and Kunpeng Liu**  ·  [Cite this work](CITATION.cff)  ·  [Data sources](USAGE.md#data-access)

How often can a ranking be certified before drawing new control splits? On the Norman benchmark, the audit certifies 2,111 of 2,280 decisions before sampling and 2,253 after 1,024 permutations.

| Start here | What you can do |
|---|---|
| [Review the paper](REVIEW.md) | Trace the main result from the archived inputs to the numerical checks. |
| [Look up a table or figure](PAPER_MAP.md) | 9 numerical tables · 332 selected fields · 3 figures |
| [Use the code](USAGE.md) | Audit a small set of aligned forecasts and interpret a certified lead. |

## Quick start

The offline workflow runs on a CPU without raw cell data, trained weights or a GPU. The tested environment used CPython 3.14.3 on Windows. Run these commands in a terminal with Python 3.14 available as `python`.

```bash
git clone https://github.com/MarkMaMed/split-control-rankings.git
cd split-control-rankings
python -m venv .venv
```

Activate with `source .venv/bin/activate` in Bash or zsh, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the following commands.

```bash
python -m pip install -r requirements.txt
python reproduce.py --quick
```

Enumerate small control pools, test zero variance and inspect `checks.json`. The command prints the new directory under `outputs/quick_*`. See [installation and troubleshooting](USAGE.md#installation) for Conda and integrity checks.

## Choose your next step

| Goal | Command |
|---|---|
| Try the example in the [user guide](USAGE.md) | `python examples/audit_forecasts.py` |
| Verify the downloaded files | `python reproduce.py --check-only` |
| Reproduce the paper results from bundled inputs | `python reproduce.py` |

A successful full run prints its destination under `outputs/full_*`. Open `paper_check.json` there and match each result with the [table and figure index](PAPER_MAP.md). The analysis starts from fixed forecasts summarized as scores and moments. Table 8 records the sampling design. The time column in Table 1 uses historical timings.

## Explore the code

[Forecast audit](analysis/ranking/rank_audit.py) · [Norman results](analysis/ranking/summary.json) · [Table comparison](paper_tables.py)

[Reproduction driver](reproduce.py) · [Pinned dependencies](requirements.txt) · [Conda environment](environment.yml) · [File checksums](SHA256SUMS)

## Citation and support

Cite the accompanying manuscript and record the commit from `git rev-parse HEAD`. For a reproducibility issue, include the commit, operating system, Python version, command and first failing check. Remove local paths and private inputs before posting.
