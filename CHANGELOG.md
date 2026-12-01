# Changes in 0.1.0 (December 2026)

- Replaced legacy argument-object interface with `fit` and named `FitResult` fields.
- Retained all six method identifiers and original biexponential and empirical-prior formulations.
- Fixed missing joblib imports, fixed-S0 LSQ parameter-count mismatch, invalid Bayesian wrapper calls, and inconsistent Bayesian signal normalization.
- Applied common user-supplied bounds to MAP instead of hardcoded limits; require nonoverlapping D/Dstar bounds. This changes behavior for custom bounds.
- Added parameter scaling, clipped initial guesses and finite residual floor in Bayesian log likelihood.
- Removed interactive plotting, debugger calls, bare exception handling, and hardcoded pickle dependency. Segmented-LSQ now computes its initialization directly and clips 10D to Dstar bounds.
- Failed fits now produce NaNs and a success mask rather than zeros or silent fallback; initial LSQ results remain available in Bayesian output.
- Segmented residual-based joint fast-amplitude variant is preserved rather than silently changing its mathematical objective.
- Added arbitrary spatial dimensions, optional mask, predictions, MSE and R², with consistent original-unit S0 and metrics.
- Updated attribution: supplied header linked DOI 10.1002/mrm.27910 to Kaandorp; that DOI corresponds to Barbieri. Kaandorp paper DOI is 10.1002/mrm.28852.
- Added synthetic tests, example, package metadata and GitHub Actions workflow. No real MRI data or regression comparison against corrected legacy code has been performed.
