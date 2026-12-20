# Reviewer guide · Split-control ranking audit

[Overview](README.md) · [Reviewer guide](REVIEW.md) · [Table and figure index](PAPER_MAP.md) · [User guide](USAGE.md)

The analysis starts from fixed forecasts summarized as scores and moments. Table 8 records the sampling design. The time column in Table 1 uses historical timings. The offline workflow evaluates the archived study inputs. Training from raw cells is outside its scope.

## Reproduce the paper

Follow the [installation instructions](README.md#quick-start). From the repository root, run these commands in the active environment. The full command also works on its own.

```bash
python reproduce.py --check-only
python reproduce.py --quick
python reproduce.py
```

- **Quick check.** Enumerate small control pools, test zero variance and inspect `checks.json`.
- **Full check.** Open `paper_check.json` in the directory printed after `PASS. Results`. In `matched` expect 9 tables, 57 rows and 332 selected fields. Use `computed` for the numeric rows in manuscript order.
- **Trace a result.** The [table index](PAPER_MAP.md#tables) links to the evidence for each table. The [figure index](PAPER_MAP.md#figures) lists the PDF names and rendering scripts. Paths to generated files below are relative to the new run directory.

## Follow the Norman result

1. Open the [stored ranking summary](analysis/ranking/summary.json). In `norman`, read the permutation count `b` and the first element of `refined[0]` for each checkpoint.
2. Inspect the [replay implementation](analysis/ranking/replay.py), [moment calculations](moments/intervals.py) and [verification driver](verify.py). The runner verifies the summaries in temporary storage and copies the checked records to the output directory.
3. After the full run, inspect `analysis/ranking/summary.json` in the new directory. Use `paper_check.json` for the manuscript comparison. The [table assembler](paper_tables.py) builds rows before reading the [reference fields](paper_reference.json).

| Permutations | Certified | Remaining out of 2,280 |
|---:|---:|---:|
| 0 | 2,111 | 169 |
| 32 | 2,197 | 83 |
| 128 | 2,224 | 56 |
| 512 | 2,240 | 40 |
| 1,024 | 2,253 | 27 |

The checkpoints come from one sequence. A decision still open at a checkpoint is unresolved. The quick test checks 14 pool sizes and 1,706 ordered pairs in `checks.json` under `exact`. It does not perform the full Norman comparison.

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

## Reporting a discrepancy

Include the first failed check and the commit from `git rev-parse HEAD`. See [data access](USAGE.md#data-access) for original providers and [troubleshooting](USAGE.md#troubleshooting) for platform differences. Run the comparisons with the packaged checksums intact.
