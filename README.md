# A maternal whole-blood transcriptomic clock of pregnancy

Code for the paper *"A maternal whole-blood transcriptomic clock of pregnancy: evaluation in three external cohorts and suggestive acceleration before spontaneous preterm birth"* (manuscript under review).

The scripts train an elastic-net gestational-age (GA) clock on maternal whole-blood microarrays from women who delivered at term, apply it to three external cohorts on different array platforms, and test whether women who later have a spontaneous preterm birth (sPTB) look "older" than their calendar GA at mid-pregnancy. Every number, table and figure in the paper comes from these scripts and public GEO data.

## Data

All expression data are public in the Gene Expression Omnibus. `code/00_download.py` fetches them; nothing else is needed.

| Cohort | GEO | Platform | Used for | Samples analysed |
|---|---|---|---|---|
| Detroit | [GSE149440](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149440) | Affymetrix HTA 2.0 | Training (term women), internal testing, sPTB | 577 arrays, 127 women |
| Calgary | [GSE59491](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE59491) | Affymetrix HuGene 2.1 ST | External GA test, sPTB | 326 arrays, 165 women |
| New York | [GSE108497](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE108497) | Illumina HumanHT-12 v4 | External GA test (healthy women only) | 147 arrays, 43 women |
| VDAART | [GSE85307](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE85307) | Affymetrix HuGene 1.0 ST | External GA test, 10–19 weeks | 157 arrays, 157 women |

The download also includes the GEO platform annotations GPL10558 and GPL6244 and the MSigDB Hallmark gene sets (release 2023.2.Hs, Entrez IDs). About 340 MB in total.

Detroit excludes women with early preeclampsia and any array drawn on the day of delivery. New York keeps only the women without lupus.

## Requirements

- Python 3.10 (other 3.9+ versions should work)
- Packages in `requirements.txt` (numpy, pandas, scikit-learn, scipy, statsmodels, matplotlib, joblib)
- No GPU. A normal laptop with 8 CPU cores and 8 GB RAM runs everything; R is not needed.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

Run the scripts in order from the repository root:

```bash
python code/00_download.py                          # GEO + MSigDB files -> data/raw/
python code/01_prepare.py                           # gene-level matrices -> data/processed/
N_REPEATS=5 python code/02_analysis.py              # main analysis, ~30 min on 8 cores
python code/03_figures.py                           # Figures 1-3 -> results/figures/
N_PERM=1000 N_REP=5 python code/05_permutation.py   # permutation test, ~2.5 h on 8 cores
```

On Windows PowerShell, set the variables first, e.g. `$env:N_REPEATS=5; python code/02_analysis.py`. The defaults are already 5 repeats and 1,000 permutations, so the variables can be left out.

The random seed is fixed (20261204). `05_permutation.py` reads a cache written by `02_analysis.py`, so run 02 first.

## What each script does

| Script | Description |
|---|---|
| `00_download.py` | Downloads the input files listed above; skips files already present. |
| `01_prepare.py` | Parses the series matrices, maps probes to Entrez genes (highest-mean probe per gene) and writes expression and tidy metadata per cohort. New York values are floored at 0, offset by 16, log2-transformed, quantile-normalised and batch-centred. |
| `02_analysis.py` | Keeps the 9,159 genes expressed in all four cohorts; maps every cohort onto the training scale with an outcome-blind, GA-window-matched anchor (and a naive z-score version for comparison); trains the elastic-net clock with nested cross-validation grouped by woman (5 folds x 5 repeats); scores the external cohorts once; runs the held-out anchor check (200 splits), the own-cohort-mean baseline, GA acceleration vs sPTB at 17–23 weeks (T1) and 27–33 weeks (T2) with fixed-effect pooling, within-woman pace, marker-based cell-type scores, cell-only and cell-adjusted clocks, and Hallmark enrichment of the clock genes. |
| `03_figures.py` | Draws the three figures from the result tables. |
| `05_permutation.py` | Permutation test of the whole pipeline: shuffles outcome labels between Detroit women, retrains the clock on the pseudo-term women with the same out-of-fold scheme (5 repeats, penalty fixed at the tuned value), shuffles Calgary labels and recomputes the pooled z statistic. |

The two primary analyses, written into `02_analysis.py`, are (P1) the clock's MAE in Calgary term women and (P2) the pooled OR for sPTB per week of acceleration at T1. Everything else is secondary.

## Outputs

`results/` is included in the repository so the numbers can be checked without re-running anything.

- `results/run_log.txt`, `results/run_info.json`: log of the main run, final model settings (124 genes, alpha, l1 ratio, seed)
- `results/tables/clock_performance.csv`: MAE, RMSE, r, bias and slope for each model and cohort (Table 2)
- `results/tables/heldout_anchor_summary.csv`, `heldout_anchor_splits.csv`: held-out anchor check
- `results/tables/baseline_constant.csv`: own-cohort-mean and training-mean baselines
- `results/tables/acceleration.csv`, `acceleration_samples_main.csv`: acceleration vs sPTB by cohort, window and subtype, plus the per-woman values (Table 3)
- `results/tables/permutation_5repeat.csv`, `results/perm_log_5repeat.txt`: permutation test with five cross-validation repeats, as in the main analysis (T1 P = 0.037, T2 P = 0.036). `permutation.csv` is the same table under the name the script writes. The null distribution of this run was not kept; re-running `05_permutation.py` recreates it.
- `results/tables/permutation_1repeat.csv`, `permutation_null_1repeat.csv`, `results/perm_log_1repeat.txt`: the earlier one-repeat version (`N_REP=1`; T1 P = 0.077, T2 P = 0.040) with its null distribution. Both versions are reported in the paper.
- `results/tables/pace.csv`, `pace_women.csv`: within-woman pace
- `results/tables/predictions.csv`: predicted and true GA for every array
- `results/tables/clock_top_genes.csv`, `clock_all_genes.csv`: clock coefficients
- `results/tables/hallmark_enrichment.csv`: Hallmark over-representation
- `results/tables/cellscores_*.csv`, `cell_trajectories.csv`: cell-type scores and their GA trends
- `results/tables/cohorts.csv`, `window_counts.csv`: sample counts
- `results/figures/fig1_clock`, `fig2_acceleration`, `fig3_cells` (PDF and PNG)

## Notes and limitations

- The anchor mapping uses each external cohort's sampling-GA window (never outcome), so the external results describe a clock with cohort-level recalibration, not a fully frozen model.
- The sPTB association is modest (OR about 1.07 per week) and should be read as suggestive; it is not meant for individual prediction.
- Calgary records GA at sampling in whole weeks.

## Citation

If you use this code, please cite the paper (details will be added on publication) and the original studies that generated the data: Tarca et al. 2021 (GSE149440), Heng et al. 2016 (GSE59491), Hong et al. 2019 (GSE108497) and Mirzakhani et al. 2023 / Litonjua et al. 2016 (GSE85307).

## License

Code released under the MIT License. The expression data remain under the terms of their original GEO submissions.
