"""Optional check against output saved from the MATLAB implementation.

Skipped unless tests/data/matlab_reference.mat exists. Create it in MATLAB:

    data  = <channels x samples double>;  srate = 250;  line_frequencies = 60;
    clean = <output of BLASST Standalone v1.0.0 on data with default options>;
    save('tests/data/matlab_reference.mat', 'data', 'srate', 'line_frequencies', 'clean', '-v7');
"""
from pathlib import Path

import numpy as np
import pytest

import blasst

FIXTURE = Path(__file__).parent / "data" / "matlab_reference.mat"


@pytest.mark.skipif(not FIXTURE.exists(), reason="no MATLAB reference fixture")
def test_matches_matlab_output():
    from scipy.io import loadmat

    m = loadmat(FIXTURE)
    data = np.atleast_2d(np.asarray(m["data"], dtype=float))
    clean, _, _ = blasst.blasst(data, float(m["srate"].squeeze()),
                                line_frequencies=np.ravel(m["line_frequencies"]))
    want = np.atleast_2d(np.asarray(m["clean"], dtype=float))
    assert np.abs(clean - want).max() <= 1e-9 * np.abs(data).max()
