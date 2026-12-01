"""Voxelwise IVIM fitting. Adapted from the supplied fitting_algorithms.py.
Original implementation: Oliver Gurney-Champion (September 2020),
based on Sebastiano Barbieri's deep_ivim. See README for attribution.
Refactored and modified December 2026.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy import stats
from joblib import Parallel, delayed

__all__ = ['fit', 'ivim', 'FitResult', 'DEFAULT_BOUNDS']
DEFAULT_BOUNDS = ((0., 0., .005, .7), (.005, .7, .2, 1.3))


def ivim(bvalues, D, f, Dstar, S0=1.):
    """Biexponential signal; b in s/mm², diffusivities in mm²/s."""
    b = np.asarray(bvalues, dtype=float)
    return S0 * ((1-f)*np.exp(-b*D) + f*np.exp(-b*Dstar))


@dataclass
class FitResult:
    """Parameter arrays follow the input spatial shape; S0 is in input units."""
    D: np.ndarray
    f: np.ndarray
    Dstar: np.ndarray
    S0: np.ndarray
    success: np.ndarray
    r2: np.ndarray
    mse: np.ndarray
    method: str
    initial: 'FitResult | None' = None

    def predict(self, bvalues):
        """Predict signals with b-values on the last axis."""
        return ivim(bvalues, self.D[..., None], self.f[..., None],
                    self.Dstar[..., None], self.S0[..., None])


def _clip(p, lo, hi):
    return np.clip(p, lo, hi)


def _lsq(b, y, lo, hi, fit_s0, p0=None):
    n = 4 if fit_s0 else 3
    p = np.array([.001, .1, .01, 1.] if p0 is None else p0)[:n]
    model = ivim if fit_s0 else lambda b, D, f, Dstar: ivim(b, D, f, Dstar)
    p, _ = curve_fit(model, b, y, p0=_clip(p, lo[:n], hi[:n]),
                     bounds=(lo[:n], hi[:n]), x_scale=[.001,.1,.01,1.][:n], maxfev=5000)
    return p if fit_s0 else np.r_[p, 1.]


def _seg(b, y, lo, hi, cutoff, variant):
    high = b > cutoff
    lower = [lo[0], 1-hi[1]]
    upper = [hi[0], 1-lo[1]]
    (D, a), _ = curve_fit(lambda b, D, a: a*np.exp(-b*D), b[high], y[high],
                          p0=_clip([.001, 1.], lower, upper), bounds=(lower, upper), maxfev=5000)
    f = 1-a
    remaining = y - a*np.exp(-b*D)
    guess = .01 if variant == 'seg' else 10*D
    if variant == 'seg_constrained_F_Dp_fit':
        # Preserve original residual-based second stage: slow amplitude stays fixed.
        lower, upper = [lo[2], lo[1]], [hi[2], hi[1]]
        (Ds, f), _ = curve_fit(lambda b, Ds, f: f*np.exp(-b*Ds), b, remaining,
                              p0=_clip([guess, f], lower, upper), bounds=(lower, upper), maxfev=5000)
    else:
        (Ds,), _ = curve_fit(lambda b, Ds: f*np.exp(-b*Ds), b, remaining,
                             p0=_clip([guess], lo[2], hi[2]), bounds=([lo[2]], [hi[2]]), maxfev=5000)
    return np.array([D, f, Ds, 1.])


def _prior(p, fit_s0):
    valid = np.all(np.isfinite(p), axis=1) & (p[:,0]>1e-8) & (p[:,0]<1-1e-8) & (p[:,2]>1e-8) & (p[:,2]<1-1e-8) & (p[:,1]>1e-8) & (p[:,1]<1-1e-8)
    if fit_s0:
        valid &= (p[:,3]>1e-8) & (p[:,3]<2-1e-8)
    p = p[valid]
    n = 4 if fit_s0 else 3
    if len(p)<3 or np.any(np.ptp(p[:,:n], axis=0)<1e-10):
        raise ValueError('Bayesian fitting needs at least three valid, nondegenerate LSQ parameter sets.')
    ds = stats.lognorm.fit(p[:,0], floc=0)
    fs = stats.beta.fit(p[:,1], floc=0, fscale=1)
    ps = stats.lognorm.fit(p[:,2], floc=0)
    ss = stats.beta.fit(p[:,3], floc=0, fscale=2) if fit_s0 else None
    def penalty(x):
        densities = [stats.lognorm.pdf(x[0], *ds), stats.beta.pdf(x[1], *fs), stats.lognorm.pdf(x[2], *ps)]
        if fit_s0:
            densities.append(stats.beta.pdf(x[3]/2, ss[0], ss[1]))
        return -np.log(np.asarray(densities)+1e-8).sum() + (1e8 if x[2]<x[0] else 0.)
    return penalty


def _map(b, y, lo, hi, fit_s0, p0, prior):
    n = 4 if fit_s0 else 3
    scale = np.array([.001,.1,.01,1.])[:n]
    def objective(z):
        p = z*scale
        residual = ivim(b, *p) - y
        return .5*(len(b)+1)*np.log(max(np.dot(residual,residual), 1e-30)) + prior(p)
    out = minimize(objective, _clip(p0[:n],lo[:n],hi[:n])/scale,
                   bounds=list(zip(lo[:n]/scale, hi[:n]/scale)), method='L-BFGS-B')
    if not out.success or not np.all(np.isfinite(out.x)):
        raise RuntimeError(str(out.message))
    p = out.x*scale
    return p if fit_s0 else np.r_[p,1.]


def fit(bvalues, data, method='lsq', *, fit_s0=False, bounds=DEFAULT_BOUNDS,
        cutoff=200., n_jobs=1, mask=None):
    """Fit signals with shape (..., n_b). See README for methods and failure policy.

    Normalizes each voxel by its mean b=0 signal. Bounds use normalized S0.
    Segmented methods always fix normalized S0 to one. Invalid/failed voxels
    return NaN with success=False; Bayesian prior errors raise ValueError.
    """
    methods = ('lsq','seg','bayes','seg_heavy_constrained_Dp','seg_constrained_F_Dp_fit','segmented_lsq')
    if method not in methods:
        raise ValueError(f'method must be one of {methods}')
    b = np.asarray(bvalues, dtype=float)
    data = np.asarray(data, dtype=float)
    if b.ndim != 1 or not np.all(np.isfinite(b)) or np.any(b<0) or not np.any(b==0):
        raise ValueError('bvalues must be finite, nonnegative, one-dimensional and include zero.')
    if data.ndim<1 or data.shape[-1]!=len(b):
        raise ValueError('Last data axis must match bvalues.')
    if len(np.unique(b)) < (4 if fit_s0 else 3):
        raise ValueError('Insufficient distinct b-values.')
    if method.startswith('seg') and len(np.unique(b[b>cutoff]))<2:
        raise ValueError('Segmented fitting requires two distinct b-values above cutoff.')
    lo, hi = np.asarray(bounds, dtype=float)
    if lo.shape!=(4,) or hi.shape!=(4,) or np.any(~np.isfinite(lo)) or np.any(np.isnan(hi)) or np.any(lo>=hi) or np.any(lo<0) or hi[1]>1:
        raise ValueError('bounds must contain four ordered physical lower/upper bounds.')
    if hi[0]>lo[2]:
        raise ValueError('Require upper D <= lower Dstar to avoid component swapping.')
    if not fit_s0 or method in methods[1:2]+methods[3:5]:
        if not lo[3]<=1<=hi[3]:
            raise ValueError('Fixed normalized S0=1 must lie within bounds.')
    shape = data.shape[:-1]
    y = data.reshape(-1,len(b))
    baseline = y[:,b==0].mean(axis=1)
    valid = np.all(np.isfinite(y),axis=1) & (baseline>0)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape!=shape:
            raise ValueError('mask must match spatial data shape.')
        valid &= mask.reshape(-1)
    indices = np.flatnonzero(valid)
    def run(fn):
        def one(i):
            try:
                p = fn(i,y[i]/baseline[i])
                return p if np.all(np.isfinite(p)) else np.full(4,np.nan)
            except (RuntimeError, ValueError, FloatingPointError):
                return np.full(4,np.nan)
        out = np.full((len(y),4),np.nan)
        if len(indices):
            out[indices] = Parallel(n_jobs=n_jobs)(delayed(one)(i) for i in indices)
        return out
    def result(p, name, initial=None):
        p = p.copy(); p[:,3] *= baseline
        prediction = ivim(b, *[p[:,i,None] for i in range(4)])
        ss = np.sum((prediction-y)**2,axis=1)
        total = np.sum((y-y.mean(axis=1,keepdims=True))**2,axis=1)
        r2 = np.full(len(y),np.nan)
        np.divide(ss,total,out=r2,where=total>0)
        return FitResult(*(p[:,i].reshape(shape) for i in range(4)),
                         np.all(np.isfinite(p),axis=1).reshape(shape), (1-r2).reshape(shape),
                         (ss/len(b)).reshape(shape),name,initial)
    if method=='lsq':
        return result(run(lambda i,v:_lsq(b,v,lo,hi,fit_s0)),method)
    if method=='bayes':
        p = run(lambda i,v:_lsq(b,v,lo,hi,fit_s0))
        prior = _prior(p,fit_s0)
        q = run(lambda i,v:_map(b,v,lo,hi,fit_s0,p[i],prior))
        return result(q,method,result(p,'lsq'))
    if method=='segmented_lsq':
        p = run(lambda i,v:_seg(b,v,lo,hi,cutoff,'seg_heavy_constrained_Dp'))
        def refine(i,v):
            start = p[i].copy(); start[2] = 10*start[0]
            return _lsq(b,v,lo,hi,fit_s0,start)
        return result(run(refine),method,result(p,'seg'))
    return result(run(lambda i,v:_seg(b,v,lo,hi,cutoff,method)),method)
