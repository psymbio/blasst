"""The package must reproduce the frozen original port to roundoff."""
import warnings

import numpy as np
import pytest

import blasst
from conftest import make_eeg

import _reference_v1 as reference

# Largest allowed |new - reference| relative to max |data|. Observed: ~5e-16.
TOL = 1e-11


def _cases():
    x, _ = make_eeg(2, 60, 250, seed=0)
    yield "defaults", x, 250.0, {}
    x, _ = make_eeg(1, 60, 500, seed=2, harmonics=(1, 2))
    yield "two_frequencies", x, 500.0, dict(line_frequencies=[60, 120], half_bandwidths=[2, 1.5])
    x, _ = make_eeg(1, 60, 250, line=50, seed=3)
    yield "50hz_narrow", x, 250.0, dict(line_frequencies=50, half_bandwidths=1)
    x, _ = make_eeg(1, 60, 250, seed=4, line_amp=400)
    yield "many_iterations", x, 250.0, {}
    x, _ = make_eeg(1, 60, 250, seed=5, line_amp=0.0)
    yield "no_line_noise", x, 250.0, {}
    x, _ = make_eeg(2, 60, 250, seed=6)
    yield "float32", x.astype(np.float32), 250.0, {}
    x = np.stack([make_eeg(1, 40, 250, seed=s)[0] for s in (7, 8)], axis=2)
    yield "trials_3d", x, 250.0, {}
    x, _ = make_eeg(1, 150, 250, seed=10)
    yield "boundary_cuts", x, 250.0, dict(boundary_cuts=[15000, 17000])
    x, _ = make_eeg(1, 130.4, 250, seed=11)
    yield "segmented", x, 250.0, dict(segment_seconds=50)
    x, _ = make_eeg(1, 45, 250, seed=12)
    yield "legacy", x, 250.0, dict(implementation="legacy")
    x, _ = make_eeg(1, 60, 173.61, seed=13)
    yield "non_smooth_scale", x, 173.61, {}
    x, _ = make_eeg(1, 45, 256, seed=14)
    yield "256hz", x, 256.0, {}
    x, _ = make_eeg(1, 45, 250, seed=15)
    yield "resolution3_scale2", x, 250.0, dict(resolution=3, scale_seconds=2)
    x, _ = make_eeg(3, 45, 250, seed=16)
    x[1] = 3.0
    yield "channel_subset_flat", x, 250.0, dict(channels=[2, 1])
    x, _ = make_eeg(1, 32.004, 250, seed=17)
    yield "minimum_length", x, 250.0, {}
    x, _ = make_eeg(1, 90, 250, seed=18)
    x[0, 5000:14000] = 0.0
    yield "zeros_stretch", x, 250.0, {}
    x, _ = make_eeg(1, 45, 250, seed=19)
    yield "single_thread", x, 250.0, dict(n_jobs=1)
    x, _ = make_eeg(1, 45, 250, seed=20)
    yield "volt_scale", x * 1e-6, 250.0, {}


CASES = list(_cases())


@pytest.mark.parametrize("name,x,srate,kwargs", CASES, ids=[c[0] for c in CASES])
def test_matches_reference(name, x, srate, kwargs, capsys):
    ref_kwargs = {k: v for k, v in kwargs.items() if k != "n_jobs"}
    c0, r0, p0 = reference.blasst(x, srate, **ref_kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c1, r1, p1 = blasst.blasst(x, srate, **kwargs)
    np.testing.assert_array_equal(p1["accepted_iterations"], p0["accepted_iterations"])
    np.testing.assert_array_equal(p1["accepted_iterations_by_segment"],
                                  p0["accepted_iterations_by_segment"])
    scale = np.abs(x).max()
    assert c1.dtype == c0.dtype and c1.shape == c0.shape
    assert np.abs(c1 - c0).max() <= TOL * scale
    assert np.abs(r1 - r0).max() <= TOL * scale
    for key in ("scale_samples", "minimum_samples_required", "skipped_sample_count"):
        assert p1[key] == p0[key]
