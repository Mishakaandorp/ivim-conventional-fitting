import numpy as np
import pytest
from ivim_fitting import fit, ivim

B = np.array([0,10,20,40,80,150,250,400,600,800])

@pytest.mark.parametrize('free',[False,True])
def test_lsq(free):
    y = ivim(B,.001,.2,.04,800)
    r = fit(B,y,fit_s0=free)
    assert r.success
    np.testing.assert_allclose([r.D,r.f,r.Dstar,r.S0],[.001,.2,.04,800],rtol=1e-4)
    np.testing.assert_allclose(r.predict(B),y,rtol=1e-4)

@pytest.mark.parametrize('method',['seg','seg_heavy_constrained_Dp','seg_constrained_F_Dp_fit','segmented_lsq'])
def test_segmented(method):
    r = fit(B,ivim(B,.001,.2,.04,800),method)
    assert r.success
    np.testing.assert_allclose([r.D,r.f,r.Dstar],[.001,.2,.04],rtol=.03)

def test_mask_and_parallel():
    y = ivim(B,.001,.2,.04,800)
    data = np.stack([y,y,np.zeros_like(y),y]).reshape(2,2,-1)
    r = fit(B,data,mask=[[True,False],[True,True]],n_jobs=2)
    assert r.success.tolist()==[[True,False],[False,True]]
    assert np.isnan(r.D[0,1])

@pytest.mark.parametrize('free',[False,True])
def test_bayes(free):
    rng = np.random.default_rng(42)
    y = ivim(B,rng.uniform(.0007,.0015,(30,1)),rng.uniform(.1,.3,(30,1)),rng.uniform(.025,.065,(30,1)),1000)
    y += rng.normal(0,5,y.shape)
    r = fit(B,y,'bayes',fit_s0=free)
    assert r.initial is not None
    assert r.success.sum()>=25
    assert np.all(r.Dstar[r.success]>=r.D[r.success])
    assert np.nanmedian(r.S0)>900

def test_invalid_b():
    with pytest.raises(ValueError):
        fit(B[1:],np.ones(len(B)-1))

def test_degenerate_prior():
    with pytest.raises(ValueError):
        fit(B,ivim(B,.001,.2,.04),'bayes')
