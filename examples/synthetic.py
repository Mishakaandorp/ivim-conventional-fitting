import numpy as np
from ivim_fitting import fit, ivim

if __name__ == '__main__':
    rng = np.random.default_rng(42)
    b = np.array([0, 10, 20, 40, 80, 150, 250, 400, 600, 800])
    D = rng.uniform(.0007,.0015,30)
    f = rng.uniform(.1,.3,30)
    Ds = rng.uniform(.025,.065,30)
    signals = ivim(b,D[:,None],f[:,None],Ds[:,None],1000)
    signals += rng.normal(0, 5, signals.shape)
    for method in ('lsq','seg','bayes','segmented_lsq'):
        result = fit(b,signals,method=method)
        print(method, 'successful:', result.success.sum(), 'median D:', np.nanmedian(result.D))
