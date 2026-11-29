# Local Time-Series Explanations with LASTS

A reproducible pilot study on local explanations for the **ElectricDevices** time-series classification dataset. The project examines whether shapelet presence, position, distance, and pairwise temporal order help a local surrogate better approximate a seven-class black-box model while keeping its rules understandable.

This repository contains (1) a single-instance run of original LASTS, (2) a multi-output regression-tree prototype that approximates all seven class probabilities, and (3) a five-arm feature-encoding ablation. The regression-tree prototype is **LIMETREE-inspired**, not an exact reproduction of LIMETREE.

See [the current research progress](docs/progress.md) for the question, method, preliminary findings, limitations, and next steps.

## Project structure

```text
.
├── data/
│   ├── README.md
│   └── raw/ElectricDevices/       # Archive files; official TRAIN/TEST TXT used
├── docs/
│   └── progress.md               # Current research progress
├── environment/
│   └── requirements-macos-arm64.txt
├── results/
│   ├── pilot/original_lasts/      # Original LASTS one-case outputs and neighborhood
│   ├── pilot/multioutput_regression/
│   ├── encoding_ablation/         # Five-arm results, tables, figures, saved samples
│   └── logs/
├── src/
│   ├── run_original_lasts_pilot.py
│   ├── run_multioutput_regression_pilot.py
│   ├── run_encoding_ablation.py
│   └── compare_search_results.py
├── references/
│   └── references.bib            # BibTeX references
└── third_party/
    ├── README.md                  # Upstream commit and local patch record
    ├── lasts_official/            # Upstream LASTS checkout with one documented patch
    └── patches/                   # Patch to reproduce the local LASTS adjustment
```

## Research question

Does adding position-, distance-, and order-aware shapelet features improve the held-out fidelity and explanatory specificity of a LASTS-style local surrogate for a multi-class time-series classifier?

The primary fidelity measure is held-out MAE between the surrogate and the black box's seven-class probability vectors. MSE is reported as a complementary measure that assigns more weight to larger probability errors. Interpretability is currently assessed through tree complexity and example rules; a direct rule-specificity analysis remains future work.

## Dataset

The project uses the official UCR/UEA [ElectricDevices](https://www.timeseriesclassification.com/description.php?Dataset=ElectricDevices) split. Each case is a univariate series with 96 time steps and one of seven classes. The official split contains 8,926 training and 7,711 test series. All downloaded archive formats are retained under `data/raw/ElectricDevices/`; the experiments read `ElectricDevices_TRAIN.txt` and `ElectricDevices_TEST.txt`.

## Reproduction

The pinned dependency file targets Python 3.9 on Apple Silicon macOS. It pins Optuna 4.5.0 for the Bayesian tree search; newer Optuna releases require newer Python versions.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-macos-arm64.txt
export MPLCONFIGDIR=/private/tmp/electricdevices_mpl

# Run in order: the second pilot reuses artifacts from the first.
python src/run_original_lasts_pilot.py
python src/run_multioutput_regression_pilot.py

# Five-arm position/distance/order feature ablation.
python src/run_encoding_ablation.py
```

The ablation defaults to 10 test cases per true dataset class (70 total), 500 decoded local samples per case, a 350/150 fit/held-out split, and 20 Bayesian tree-search trials per case and encoding. Use `--help` on the script to inspect configurable run parameters. The local target is always the black-box prediction; a test case may be misclassified relative to its dataset label.

## Experimental protocol

A one-dimensional CNN is the black-box classifier. LASTS uses a VAE latent neighborhood generator to produce local samples around a selected test series. The ablation fits one multi-output regression tree for each representation, predicting all seven black-box class probabilities.

The five representations are:

1. Binary shapelet presence.
2. Binary + normalized best-match position.
3. Binary + fit-set-scaled minimum distance.
4. Binary + position + distance.
5. Binary + position + distance + pairwise order.

For each case, all five arms share the decoded local neighborhood, fit/held-out indices, shapelet templates, presence threshold, and tree-search protocol. Shapelets and distance scales are fit using the fitting subset only. The regression-tree scripts use Optuna's TPE Bayesian sampler to minimize five-fold cross-validated MAE. The search uses 20 trials by default over `max_depth` 2–6 and `min_samples_split` / `min_samples_leaf` 0.01–0.05. MSE is an evaluation metric on the same held-out predictions, not a separate MSE-tuned model. The original LASTS classifier baseline retains its own GridSearchCV implementation for reference; therefore, the single-case tree-type comparison also differs in search algorithm and CV objective.

Position records where the closest match begins, scaled to the valid start range. Distance records how close the closest match is, scaled by that shapelet's fitting-set 95th percentile. Pairwise order is +1 or -1 when both shapelets are present, depending on which begins first, and 0 when either is absent or the starts tie. Order features describe precedence and do not establish causality.

## Results and artifacts

- `results/pilot/original_lasts/`: original LASTS feasibility-run result, local neighborhood, split, fitted shapelet tree, and figure.
- `results/pilot/multioutput_regression/`: seven-output regression-tree prototype result, fitted tree, predictions, and figure.
- `results/encoding_ablation/encoding_ablation_result.json`: per-case metrics, aggregate MAE/MSE, paired differences, and bootstrap intervals.
- `results/encoding_ablation/encoding_ablation_summary.csv`: compact five-arm summary.
- `results/encoding_ablation/gridsearch_prior/`: preserved outputs from the earlier GridSearchCV run.
- `results/encoding_ablation/search_method_comparison.csv` and `.json`: paired GridSearchCV-vs-TPE comparison, bootstrap intervals, and exact shared-data verification.
- `results/encoding_ablation/encoding_ablation_mae.png` and `encoding_ablation_mse.svg`: mean held-out MAE and MSE plots; error bars show between-case standard deviation.
- `results/encoding_ablation/encoding_ablation_paired_delta.svg`: paired MAE changes with 95% bootstrap confidence intervals.
- `results/encoding_ablation/encoding_ablation_local_data.npz`: saved local series, black-box labels/probabilities, case IDs, and fit/held-out splits.
- `results/logs/`: captured logs from the completed pilot runs.

The current `encoding_ablation_result.json` and summary table contain the completed TPE Bayesian-search run. The earlier GridSearchCV results are kept separately under `gridsearch_prior/`. Recreate the paired search-method summary with:

```bash
python src/compare_search_results.py
```

## Third-party method provenance

`third_party/lasts_official/` is based on [fspinna/lasts](https://github.com/fspinna/lasts), commit `95cef75c6908f6942c7d870e5093c256eac660f6`. It contains a local change in `lasts/neighgen/counter_generator.py` to handle binary class counts safely, cap forced-balancing attempts, and raise a clear error if both labels cannot be generated. The exact local diff is saved in `third_party/patches/lasts_counter_generator.patch`.

## References

The bibliography is in [`references/references.bib`](references/references.bib). The project builds on LASTS (Spinnato et al., 2023; [DOI](https://doi.org/10.1145/3624480)) and uses ElectricDevices from the [UCR/UEA Time Series Classification Archive](https://www.timeseriesclassification.com/description.php?Dataset=ElectricDevices).
