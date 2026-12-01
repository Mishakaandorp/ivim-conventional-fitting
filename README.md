# IVIM fitting

Python tools for voxelwise intravoxel incoherent motion (IVIM) parameter estimation using nonlinear least squares, segmented fitting and empirical Bayesian maximum a posteriori (MAP) estimation. Adapted from the supplied `fitting_algorithms.py` by Oliver Gurney-Champion, based on Sebastiano Barbieri's work.

## Installation

Requires Python 3.10 or newer. From the repository root:

```bash
python -m pip install .
```

For development and testing:

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python examples/synthetic.py
```

## Quick start

```python
import numpy as np
from ivim_fitting import fit, ivim

b = np.array([0, 10, 20, 40, 80, 150, 250, 400, 600, 800])
signal = ivim(b, D=0.001, f=0.2, Dstar=0.04, S0=1000)
result = fit(b, signal, method='lsq', fit_s0=True)
print(result.D, result.f, result.Dstar, result.S0)
print(result.success, result.r2, result.mse)
print(result.predict(b))
```

The signal model is

$$S(b)=S_0[(1-f)e^{-bD}+fe^{-bD^*}].$$

| Parameter | Meaning | Unit |
|---|---|---|
| `D` | Tissue diffusion coefficient | mm²/s |
| `f` | Perfusion fraction | dimensionless (0 to 1) |
| `Dstar` | Pseudodiffusion coefficient | mm²/s |
| `S0` | Signal at b=0 | Original signal units |
| `bvalues` | Diffusion weighting | s/mm² |

## Methods

| `method` | Algorithm |
|---|---|
| `lsq` | Bounded nonlinear least squares of the full IVIM model |
| `seg` | Fit D and slow amplitude at b > cutoff, infer f, then fit Dstar to residual |
| `seg_heavy_constrained_Dp` | Same segmented model, initializing Dstar at 10D |
| `seg_constrained_F_Dp_fit` | Fit D and initial f at high b, then jointly fit fast amplitude and Dstar to residual with slow amplitude fixed |
| `segmented_lsq` | Segmented initialization followed by full nonlinear least squares, with Dstar initialized at 10D |
| `bayes` | Fit LSQ across voxels, estimate independent empirical priors, then minimize negative log posterior |

The residual-based joint fast-amplitude variant intentionally preserves the original second-stage model. Its final f need not equal one minus the first-stage slow amplitude. Predictions and metrics use the standard IVIM model with the final parameters, so this variant is not equivalent to jointly fitting f and Dstar in the full signal model.

The Bayesian method uses lognormal priors for D and Dstar, a beta prior for f, and optionally a beta prior on normalized S0 scaled to (0, 2). The objective retains the original likelihood term `(n_b + 1)/2 * log(RSS)` with a numerical floor. This is empirical MAP estimation, not posterior sampling or uncertainty quantification. Use a heterogeneous group of voxels; at least three valid nondegenerate LSQ estimates are required, and more are advisable. Exact repeated or noiseless parameter sets can yield degenerate priors.

## Fit options

```python
result = fit(b, data, method='bayes', fit_s0=True,
             bounds=((0, 0, 0.005, 0.7), (0.005, 0.7, 0.2, 1.3)),
             cutoff=200, n_jobs=1, mask=None)
```

- `data`: array of shape `(..., n_b)`, e.g. `(n_voxels, n_b)` or `(x, y, z, n_b)`. One signal is also accepted for non-Bayesian fits.
- `bvalues`: finite nonnegative 1D array matching the last data axis, with at least one exact zero.
- `fit_s0`: defaults to False. LSQ, Bayesian and final segmented-LSQ stages can fit normalized S0. Pure segmented methods always fix normalized S0 to 1.
- `bounds`: lower and upper bounds in order D, f, Dstar, normalized S0. The default separates D from Dstar to avoid label swapping. Overlapping diffusivity bounds are rejected. Choose appropriate tissue-specific bounds; defaults are not universal.
- `cutoff`: segmented first stage uses strictly greater b-values, requiring at least two distinct values above cutoff.
- `n_jobs`: joblib worker count (default 1; -1 uses all available CPUs). On Windows, guard scripts with `if __name__ == '__main__':`.
- `mask`: optional boolean array matching all spatial axes, excluding the b axis.

Each signal is divided by its mean measured b=0 intensity before fitting. Returned S0 is multiplied back into original signal units. No NIfTI loading, registration or preprocessing is performed. Negative measured intensities are not clipped. Nonfinite signals and nonpositive baselines are excluded.

## Results

`FitResult` contains `D`, `f`, `Dstar`, `S0`, `success`, `r2`, `mse`, `method`, and `initial`. Spatial dimensions are preserved, including scalar-shaped results for one signal. For Bayesian and segmented-LSQ methods, `initial` contains the preliminary fit. R² is undefined for a constant signal and is returned as NaN. MSE uses original signal units squared. Masked, invalid and failed fits return NaN and `success=False`. Optimizer success does not guarantee physical identifiability or accuracy.

Save results without pickle:

```python
np.savez_compressed('fit_results.npz', D=result.D, f=result.f,
                    Dstar=result.Dstar, S0=result.S0,
                    success=result.success, r2=result.r2, mse=result.mse)
```

## Changes from the supplied script

See [CHANGELOG.md](CHANGELOG.md). The new API replaces `fit_dats` and the old `arg` object; it is not a drop-in replacement. Parameter estimates may differ due to corrected normalization, initialization, constraints, optimizer scaling and failure handling. No claim of numerical equivalence to the legacy script is made.

## Attribution and licensing

Original code: Oliver Gurney-Champion, September 2020 (https://github.com/oliverchampion/IVIMNET), based on Sebastiano Barbieri (https://github.com/sebbarb/deep_ivim). Refactored December 2026.

Relevant publications:

- Kaandorp et al., *Improved unsupervised physics-informed deep learning for intravoxel incoherent motion modeling and evaluation in pancreatic cancer patients*, Magnetic Resonance in Medicine (2021). https://doi.org/10.1002/mrm.28852
- Barbieri et al., *Deep learning how to fit an intravoxel incoherent motion model to diffusion-weighted MRI*, Magnetic Resonance in Medicine. https://doi.org/10.1002/mrm.27910 (also https://arxiv.org/abs/1903.00095).
- Earlier Bayesian reference cited in the supplied code: https://doi.org/10.1002/mrm.25765.

**Before public release:** upstream IVIMNET is marked GPL-3.0. Confirm the exact source revision, copyright permissions for all modifications, and applicable license notices (including the earlier deep_ivim source). No new license grant is asserted by this draft. Add the verified license and any required notices before publishing. Do not substitute an MIT license without permission.

## Research use

Synthetic tests check implementation behavior, not clinical validity. Validate against your acquisition protocol, noise model, and reference data before scientific or clinical interpretation. Not validated for clinical decision-making.
