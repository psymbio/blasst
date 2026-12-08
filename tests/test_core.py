import numpy as np
import pytest

import blasst
from blasst import _core
from conftest import make_eeg


# ---------------------------------------------------------------- behaviour
def test_removes_line_noise_and_preserves_background():
    x, bg = make_eeg(2, 90, 250, seed=1)
    clean, removed, report = blasst.blasst(x, 250, line_frequencies=60)
    before = np.sqrt(np.mean((x - bg) ** 2))
    after = np.sqrt(np.mean((clean - bg) ** 2))
    assert after < 0.2 * before
    np.testing.assert_allclose(clean + removed, x, rtol=0, atol=1e-9)
    assert (report["accepted_iterations"] >= 1).all()
    # What was removed is confined to the search band.
    spec = np.abs(np.fft.rfft(removed, axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1 / 250)
    assert spec[:, (f >= 58) & (f <= 62)].sum() > 0.999 * spec.sum()


def test_clean_data_is_left_untouched():
    x, _ = make_eeg(1, 60, 250, seed=5, line_amp=0.0)
    clean, removed, report = blasst.blasst(x, 250)
    assert report["accepted_iterations"].sum() == 0
    np.testing.assert_array_equal(clean, x)
    assert not removed.any()


def test_input_is_not_modified_and_shapes_dtypes_kept():
    x, _ = make_eeg(2, 40, 250, seed=6)
    for arr in (x, x.astype(np.float32), np.stack([x, x[::-1]], axis=2)):
        before = arr.copy()
        clean, removed, _ = blasst.blasst(arr, 250)
        np.testing.assert_array_equal(arr, before)
        assert clean.shape == removed.shape == arr.shape
        assert clean.dtype == removed.dtype == arr.dtype


def test_amplitude_units_do_not_matter():
    x, _ = make_eeg(1, 45, 250, seed=20)
    c_uv, _, p_uv = blasst.blasst(x, 250)
    c_v, _, p_v = blasst.blasst(x * 1e-6, 250)
    np.testing.assert_array_equal(p_uv["accepted_iterations"], p_v["accepted_iterations"])
    np.testing.assert_allclose(c_v * 1e6, c_uv, rtol=0, atol=1e-9 * np.abs(x).max())


def test_thread_count_does_not_change_the_result():
    x, _ = make_eeg(2, 45, 250, seed=21)
    c1, _, p1 = blasst.blasst(x, 250, n_jobs=1)
    c3, _, p3 = blasst.blasst(x, 250, n_jobs=3)
    np.testing.assert_array_equal(c1, c3)
    assert p1["n_threads"] == 1 and p3["n_threads"] == 3


def test_channel_subset_copies_other_channels():
    x, _ = make_eeg(3, 40, 250, seed=7)
    clean, removed, _ = blasst.blasst(x, 250, channels=[2])
    np.testing.assert_array_equal(clean[:2], x[:2])
    assert not removed[:2].any() and removed[2].any()


def test_boundary_cuts_isolate_segments_and_warn_on_short_ones():
    x, _ = make_eeg(1, 150, 250, seed=10)
    with pytest.warns(RuntimeWarning, match="shorter than"):
        clean, _, report = blasst.blasst(x, 250, boundary_cuts=[15000, 17000])
    np.testing.assert_array_equal(clean[:, 15000:17000], x[:, 15000:17000])
    assert report["skipped_sample_count"] == 2000
    # Each long interval equals processing that interval on its own.
    alone, _, _ = blasst.blasst(x[:, :15000], 250)
    np.testing.assert_array_equal(clean[:, :15000], alone)


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("kwargs,match", [
    (dict(line_frequencies=124), "Nyquist"),
    (dict(line_frequencies=5, half_bandwidths=2), "Nyquist"),
    (dict(half_bandwidths=[1, 2]), "must match"),
    (dict(resolution=1.5), "resolution"),
    (dict(max_iterations=0), "max_iterations"),
    (dict(channels=[0, 0]), "channels"),
    (dict(channels=[5]), "channels"),
    (dict(implementation="fast"), "implementation"),
    (dict(boundary_cuts=[0]), "boundary_cuts"),
    (dict(segment_seconds=5), "segment_seconds"),
    (dict(n_jobs=0), "n_jobs"),
    (dict(scale_seconds=0.001), "scale"),
])
def test_bad_arguments_raise(kwargs, match):
    x, _ = make_eeg(1, 40, 250, seed=0)
    with pytest.raises(ValueError, match=match):
        blasst.blasst(x, 250, **kwargs)


def test_bad_data_raises():
    x, _ = make_eeg(1, 40, 250, seed=0)
    with pytest.raises(ValueError, match="float"):
        blasst.blasst(x.astype(int), 250)
    with pytest.raises(ValueError, match="float"):
        blasst.blasst(x[0], 250)
    with pytest.raises(ValueError, match="NaN"):
        bad = x.copy()
        bad[0, 3] = np.nan
        blasst.blasst(bad, 250)
    with pytest.raises(ValueError, match="srate"):
        blasst.blasst(x, -1)
    with pytest.raises(ValueError, match="required at scale"):
        blasst.blasst(x[:, :5000], 250)
    with pytest.raises(ValueError, match="continuous"):
        blasst.blasst(np.stack([x, x], axis=2), 250, boundary_cuts=[5000])


# ------------------------------------------------------------------ helpers
def test_boundary_cuts_from_latencies():
    np.testing.assert_array_equal(
        blasst.boundary_cuts_from_latencies([0.5, 100.5, 100.5, 2500.5, 37.5], 2500), [37, 100])
    np.testing.assert_array_equal(blasst.boundary_cuts_from_latencies(100.5, 2500), [100])
    with pytest.raises(ValueError):
        blasst.boundary_cuts_from_latencies([3000.5], 2500)


def test_matlab_round_and_colon():
    np.testing.assert_array_equal(_core._mround([0.5, 1.5, 2.5, -0.5, -1.5]), [1, 2, 3, -1, -2])
    np.testing.assert_array_equal(_core._colon(1, 1, 5), [1, 2, 3, 4, 5])
    np.testing.assert_allclose(_core._colon(0, 0.1, 0.5), [0, 0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-15)
    assert _core._colon(0, 1 / 2000, 0.5).size == 1001
    assert _core._colon(0, 1 / 2000, 0.5)[-1] == 0.5
    assert _core._colon(3, 1, 2).size == 0


def test_exact_binning_matches_binary_search():
    rng = np.random.default_rng(0)
    v = rng.standard_normal(20000) * 3
    inner = np.linspace(v.min(), v.max(), 60)[1:-1]
    inner = inner + np.spacing(np.abs(inner))
    v[:300] = rng.choice(inner, 300)                    # values exactly on edges
    v[300:600] = np.nextafter(rng.choice(inner, 300), -np.inf)
    v[600:610] = [np.inf, -np.inf, np.nan, 1e300, -1e300, 0, v.min(), v.max(), np.inf, np.nan]
    ext = np.concatenate(([-np.inf], inner, [np.inf]))
    np.testing.assert_array_equal(_core._bin_index(v, inner, ext),
                                  np.searchsorted(inner, v, side="right"))


def test_fft_length_choice():
    for n_min, unit in ((316001, 8000), (316001, 1), (76001, 2000), (5, 1), (997, 1), (123457, 2048)):
        nn = _core._fast_len(n_min, unit)
        assert nn >= n_min and nn % unit == 0 and _core._is_smooth7(nn)
        assert nn <= 1.26 * max(n_min, unit) + unit


def test_shifted_window_spectrum_equals_direct_filter_spectrum():
    # The one-spectrum shortcut must give the same band power as the direct
    # FFT of every atom.
    x, _ = make_eeg(1, 40, 250, seed=3)
    band = _core._get_band(60.0, 2.0, 250.0, 1000)
    fast = _core._Context(True, 1)
    assert _core._Plan(band, x.shape[1], fast).shifted
    got = _core._log_band_power(x[0], band, "reference", fast)
    nn = band.n + x.shape[1]
    C = np.fft.ifft(np.fft.fft(x[0], nn)[None, :] * np.fft.fft(band.test_wavelets, nn, axis=1), axis=1)
    want = np.log(np.abs(C[:, band.n2:band.n2 + x.shape[1]]) ** 2)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-7)


def test_cache_controls():
    x, _ = make_eeg(1, 40, 173.61, seed=1)   # scale that uses per-atom spectra
    blasst.blasst(x, 173.61)
    assert _core._BAND_CACHE and _core._FFT_CACHE
    blasst.set_cache_limit(0)
    assert not _core._FFT_CACHE
    blasst.set_cache_limit(768)
    blasst.clear_cache()
    assert not _core._BAND_CACHE
    with pytest.raises(ValueError):
        blasst.set_cache_limit(-1)


def test_public_api():
    assert blasst.__version__
    for name in blasst.__all__:
        assert hasattr(blasst, name)
