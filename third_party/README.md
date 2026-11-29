# Third-party source

`lasts_official/` is the upstream [LASTS repository](https://github.com/fspinna/lasts), checked out at commit `95cef75c6908f6942c7d870e5093c256eac660f6`.

The working tree contains two local adaptations:

1. `lasts/neighgen/counter_generator.py` safely counts binary labels, caps forced-balancing sampling at 30 attempts, and raises a clear error if both target and non-target labels cannot be generated. The change is recorded in `patches/lasts_counter_generator.patch`.
2. `lasts/surrogates/tree_search.py` provides shared Optuna TPE Bayesian tuning for classification and shapelet-threshold selection in LASTS tree surrogates. The original shapelet and SAX tree classes use this helper instead of a finite parameter grid. Project runs use 20 trials, `max_depth` 2–6, and `min_samples_split` / `min_samples_leaf` 0.01–0.05. Shapelet threshold quantiles are selected from {0.3, 0.5, 0.7}.

The checked-out source in this project already includes these adaptations. To recreate the counter-generator change from a clean upstream checkout at the pinned commit, apply the patch from inside this directory:

```bash
# Starting from a clean checkout at the commit above:
git -C lasts_official apply ../patches/lasts_counter_generator.patch
```

The experiment should be described as a LASTS-based adaptation. The local modifications and surrogate extensions mean it is not an untouched reproduction of upstream LASTS.
