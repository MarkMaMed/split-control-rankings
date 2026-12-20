# Table and figure index

[Overview](README.md) · [Reviewer guide](REVIEW.md) · [Table and figure index](PAPER_MAP.md) · [User guide](USAGE.md)

The full run assembles 57 rows with 332 fields across nine tables. The sources below are relative to the output analysis/ folder. The verification driver independently recomputes the analysis summaries in temporary storage and compares them to the archived summaries. The output folder contains verified copies. Table 1 uses recorded stage durations. Table 8 describes historical random streams and has no recomputed rows. Table 9 uses updated runs for the open sizes. A star indicates a conditional feature panel. Intervals use outward rounding and lower guarantees use downward rounding.

Run the full workflow with `python reproduce.py`. Open `paper_check.json` in the new full run directory. A failed numerical comparison stops the run. The quick mode runs a subset only. The mappings follow the accompanying manuscript. The table labels identify the LaTeX source even if a future edition changes the numbering.

## Tables

| Table | Source label | Evidence | Comparison |
|---|---|---|---|
| 1 | `timing` | Decisions, split counts and historical seconds · [`ranking/summary.json`](analysis/ranking/summary.json), [`ranking/meta.json`](analysis/ranking/meta.json) | 8 rows, 40 fields |
| 2 | `scale` | Slopes and certified leads · [`calibration/grid.json`](analysis/calibration/grid.json) | 5 rows, 35 fields |
| 3 | `roles` | Changes under distinct controls · [`split_anchor/summary.json`](analysis/split_anchor/summary.json) | 4 rows, 16 fields |
| 4 | `adam` | Adamson bounds · [`calibration/adamson_grid_v3.json`](analysis/calibration/adamson_grid_v3.json) | 4 rows, 20 fields |
| 5 | `jurkat` | Jurkat gaps and displacements · [`transfer/joint_report.json`](analysis/transfer/joint_report.json) | 5 rows, 30 fields |
| 6 | `cost` | Expected loss contrasts · [`transfer/fresh_results.json`](analysis/transfer/fresh_results.json) | 3 rows, 15 fields |
| 7 | `all` | Scheduled comparisons and near ties · [`ranking/summary.json`](analysis/ranking/summary.json), [`ranking/mixtures.json`](analysis/ranking/mixtures.json) | 8 rows, 56 fields |
| 8 | `seeds` | Sampling units and seed schedules · Historical design in manuscript Table 8 | Study design |
| 9 | `width` | Feature widths, open sizes and gaps · [`ranking/gridreport.json`](analysis/ranking/gridreport.json) | 8 rows, 72 fields |
| 10 | `allranges` | Full, disjoint and unique ranges · [`ranking/overlap.json`](analysis/ranking/overlap.json) | 12 rows, 48 fields |

## Figures

| Figure | File under figures/ | Generator |
|---|---|---|
| 1 | `decision.pdf` | [`analysis/ranking/figures.py`](analysis/ranking/figures.py) |
| 2 | `limits.pdf` | [`analysis/ranking/figures.py`](analysis/ranking/figures.py) |
| 3 | `transfer.pdf` | [`analysis/ranking/figures.py`](analysis/ranking/figures.py) |

Plot rendering may vary with font selection and PDF processing. Compare data labels, values and geometry before comparing file bytes.

The script `paper_tables.py` uses the checked records to build each numeric row independently of `paper_reference.json`. The latter stores the selected fields extracted from the manuscript in row order. Numeric formatting, row headings and other prose are excluded. Use the `computed` arrays in the report to investigate a difference. Table and row indices in failure messages start at one.
