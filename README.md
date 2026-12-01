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
│   ├── figures/                   # Dataset and feature illustrations
│   └── logs/
├── src/
│   ├── run_original_lasts_pilot.py
│   ├── run_multioutput_regression_pilot.py
│   ├── run_encoding_ablation.py
│   ├── create_electricdevices_examples_figure.py
│   └── tree_search.py             # Bayesian regression-tree search
├── references/
│   └── references.bib            # BibTeX references
└── third_party/
    ├── README.md                  # Upstream commit and local adaptation record
    ├── lasts_official/            # Upstream LASTS with local adaptations
    └── patches/                   # Patch to reproduce the local LASTS adjustment
```

## Research question

Does adding position-, distance-, and order-aware shapelet features improve the held-out fidelity and explanatory specificity of a LASTS-style local surrogate for a multi-class time-series classifier?

The primary fidelity measure is held-out MAE between the surrogate and the black box's seven-class probability vectors. MSE is reported as a complementary measure that assigns more weight to larger probability errors. Interpretability is currently assessed through tree complexity and example rules; a direct rule-specificity analysis remains future work.

## Dataset

The project uses the UCR/UEA [ElectricDevices benchmark](https://www.timeseriesclassification.com/description.php?Dataset=ElectricDevices). The archive lists 8,926 training series and 7,711 test series, each with 96 time steps, one dimension, and one of seven classes. The archive's source description traces the measurements to electricity-use readings from 251 households, sampled every two minutes as part of the UK's Powering the Nation study. The project uses the benchmark's 96-point representation; labels are the dataset's seven class IDs, not named appliance categories. The experiments read `ElectricDevices_TRAIN.txt` and `ElectricDevices_TEST.txt` from `data/raw/ElectricDevices/`.

### Why position and distance features matter

Binary shapelet encoding records only whether a series has a sufficiently close match. The examples below use one 10-point subsequence from the training split and show two kinds of information that a single 0/1 value hides:

![ElectricDevices examples showing the information added by position- and distance-aware shapelet features](results/figures/electricdevices_position_distance_examples.png)

In the **position** pair, training rows 8,739 and 2,783 both match the shapelet with distance 1.52, so both receive `b=1`. Their closest matches occur at opposite ends of the series (`ρ=0.00` and `ρ=1.00`). Presence alone treats them as identical; position records where the motif occurs.

In the **distance** pair, rows 1,011 and 7,456 both receive `b=1` and their closest matches occur in a similar region (`ρ=0.40` and `ρ=0.48`). However, one match is exact (`d=0.00`) and the other is close to the inclusion threshold (`d=4.03`). Distance features preserve this difference in match quality.

These are illustrative matches computed from the actual training series using raw Euclidean distance over every valid 10-point window. For the illustration, `τ=4.03` is the 35th percentile of minimum distances across the training split, and `b=1[d≤τ]`. This illustrative threshold is separate from the thresholds learned in the local experiments. Dataset class IDs are shown to identify rows; the example does not claim that either pair changes the CNN's prediction or establishes causality. Recreate the figure with `python src/create_electricdevices_examples_figure.py`. The figure's template is a literal 10-point window from row 1,011 for visual demonstration; the experiment instead learns shapelet templates from each case's fitting local samples, so they need not be verbatim slices from a series.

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

The ablation defaults to 10 test cases per true dataset class (70 total), 500 decoded local samples per case, a 350/150 fit/held-out split, and 20 Bayesian trials for each tree search. Use `--help` on the script to inspect configurable run parameters. The local target is always the black-box prediction; a test case may be misclassified relative to its dataset label.

## Experimental protocol

A one-dimensional CNN is the black-box classifier. LASTS uses a VAE latent neighborhood generator to produce local samples around a selected test series. The ablation fits one multi-output regression tree for each representation, predicting all seven black-box class probabilities.

### Shapelet learning and feature construction

For each selected test case, the local neighborhood contains 500 decoded series of length 96. We split these rows into a fitting set and a held-out set. A supervised `tslearn.shapelets.LearningShapelets` model is fitted on the fitting rows using their black-box target-vs-rest labels. The Grabocka heuristic (`l=0.1`, `r=2`, `n_shapelets_per_size="heuristic"`) determines the number and lengths of shapelets; the templates are optimized with SGD (`weight_regularizer=0.01`, `max_iter=30`). Thus, experimental shapelets are learned templates, not necessarily literal 10-point excerpts. The literal 10-point excerpt in the dataset figure is only an illustration.

For a local series `X_i` and learned shapelet `S_j` of length `L_j`, the shapelet model compares the template with valid windows of `X_i`. It returns the minimum matching distance and the start index of that best-matching window:

```text
d_ij  = min_t D(S_j, X_i[t : t + L_j - 1])
t*_ij = argmin_t D(S_j, X_i[t : t + L_j - 1])
```

For a 96-step series and a 10-step shapelet, this means scanning 87 windows. The experiment uses the same fit-learned templates to transform all local rows. A presence threshold `τ` is selected from distance quantiles `{0.3, 0.5, 0.7}` by five-fold cross-validation on the fitting rows; the search maximizes target-vs-rest accuracy. Presence is encoded as `b_ij = 1[d_ij < τ]` (the implementation uses a strict `<`).

Two additional continuous values are computed for each shapelet:

- **Position:** `ρ_ij = clip(t*_ij / (T − L_j), 0, 1)`, where `t*` is zero-based. A value near 0 means the best match starts near the beginning; a value near 1 means it starts near the last valid position.
- **Distance:** `d̄_ij = d_ij / (q^fit_{0.95,j} + 10^{-8})`, where `q^fit_{0.95,j}` is the 95th percentile of shapelet `j`'s distances on fitting rows. Lower values mean closer matches.

Position and distance are gated by presence: `b_ij ρ_ij` and `b_ij d̄_ij` are set to zero when `b_ij = 0`. For `J` shapelets, the tree receives the concatenated feature vectors:

```text
Binary:                           [b_i1, ..., b_iJ]
Binary + Position:                [b_i1, ..., b_iJ, b_i1*rho_i1, ..., b_iJ*rho_iJ]
Binary + Distance:                [b_i1, ..., b_iJ, b_i1*dbar_i1, ..., b_iJ*dbar_iJ]
Binary + Position + Distance:     [b, b*rho, b*dbar]
```

The regression tree is trained on these encoded fitting rows to approximate the black box's seven-class probability vectors. Held-out local rows are transformed with the same fixed templates, threshold, and fit-derived distance scales before fidelity is measured. The pilot's reported MAE is over these held-out decoded neighborhood rows. A point-specific rule for the original query series additionally requires encoding that series with the same fixed transform and routing it through the fitted tree.

The five representations are:

1. Binary shapelet presence.
2. Binary + normalized best-match position.
3. Binary + fit-set-scaled minimum distance.
4. Binary + position + distance.
5. Binary + position + distance + pairwise order.

All tree hyperparameter tuning uses Optuna's TPE Bayesian sampler, with 20 trials by default (8 TPE startup trials). The shared tree search space is `max_depth` ∈ {2,…,6}, `min_samples_split` ∈ [0.01, 0.05], and `min_samples_leaf` ∈ [0.01, 0.05]. The latter two are fractions of the fitting rows.

The original LASTS target-vs-rest classifier and shapelet-presence threshold are tuned together. The threshold quantile is selected from {0.3, 0.5, 0.7}; each of five shuffled stratified folds estimates the threshold from its training fold, then scores classifier accuracy on its validation fold. TPE maximizes mean fold accuracy. Shapelet templates are learned on the local fitting partition before this CV and remain fixed during the folds; the held-out partition is never used in template fitting, threshold selection, or tree search.

For each encoding, the multi-output regression tree predicts all seven black-box probabilities. TPE minimizes mean seven-output MAE over five shuffled KFold splits of the fitting partition; the selected tree is then refit on all fitting rows. The five encoding arms share the same fit-only shapelets, selected presence threshold, neighborhood, and fit/held-out indices. MSE is measured on the same held-out predictions as a secondary outcome, not used to select the tree.

Position records where the closest match begins, scaled to the valid start range. Distance records how close the closest match is, scaled by that shapelet's fitting-set 95th percentile. Pairwise order is +1 or -1 when both shapelets are present, depending on which begins first, and 0 when either is absent or the starts tie. Order features describe precedence and do not establish causality.

## Results and artifacts

- `results/pilot/original_lasts/`: original LASTS feasibility-run result, local neighborhood, split, fitted shapelet tree, and figure.
- `results/pilot/multioutput_regression/`: seven-output regression-tree prototype result, fitted tree, predictions, and figure.
- `results/encoding_ablation/encoding_ablation_result.json`: per-case metrics, aggregate MAE/MSE, paired differences, and bootstrap intervals.
- `results/encoding_ablation/encoding_ablation_summary.csv`: compact five-arm summary.
- `results/encoding_ablation/encoding_ablation_mae.png` and `encoding_ablation_mse.svg`: mean held-out MAE and MSE plots; error bars show between-case standard deviation.
- `results/encoding_ablation/encoding_ablation_paired_delta.svg`: paired MAE changes with 95% bootstrap confidence intervals.
- `results/encoding_ablation/encoding_ablation_local_data.npz`: saved local series, black-box labels/probabilities, case IDs, and fit/held-out splits.
- `results/figures/electricdevices_position_distance_examples.png`: real-series example of information hidden by binary shapelet presence.
- `results/logs/`: captured logs from the completed pilot runs.

The result JSON records the search method, search ranges, cross-validation rules, selected hyperparameters, and held-out metrics for each case.

## Third-party method provenance

`third_party/lasts_official/` is based on [fspinna/lasts](https://github.com/fspinna/lasts), commit `95cef75c6908f6942c7d870e5093c256eac660f6`. Local adaptations include a safer binary counter generator and shared TPE Bayesian search for LASTS tree surrogates. Details are recorded in [`third_party/README.md`](third_party/README.md).

## References

The bibliography is in [`references/references.bib`](references/references.bib). The project builds on LASTS (Spinnato et al., 2023; [DOI](https://doi.org/10.1145/3624480)) and uses ElectricDevices from the [UCR/UEA Time Series Classification Archive](https://www.timeseriesclassification.com/description.php?Dataset=ElectricDevices).
