import numpy as np
import pytest

mne = pytest.importorskip("mne")

import blasst  # noqa: E402
from conftest import make_eeg  # noqa: E402


def _raw(seconds=40, seed=1, line_freq=None):
    x, _ = make_eeg(4, seconds, 250, seed=seed)
    info = mne.create_info(["Fz", "Cz", "Pz", "EOG"], 250.0, ["eeg", "eeg", "eeg", "eog"])
    raw = mne.io.RawArray(x * 1e-6, info, verbose=False)
    if line_freq is not None:
        with raw.info._unlock():
            raw.info["line_freq"] = line_freq
    return raw


def test_default_picks_clean_eeg_only_in_place():
    raw = _raw()
    before = raw.get_data()
    out, report = blasst.apply_to_mne_raw(raw, line_frequencies=60)
    assert out is raw
    after = raw.get_data()
    np.testing.assert_array_equal(after[3], before[3])          # EOG untouched
    assert not np.array_equal(after[:3], before[:3])
    assert report["ch_names"] == ["Fz", "Cz", "Pz"]
    want, _, _ = blasst.blasst(before[:3], 250.0, line_frequencies=60)
    np.testing.assert_array_equal(after[:3], want)


@pytest.mark.parametrize("picks,names", [
    (["Fz", "Pz"], ["Fz", "Pz"]),
    (np.array([0, 2]), ["Fz", "Pz"]),
    ([1], ["Cz"]),
    ("all", ["Fz", "Cz", "Pz", "EOG"]),
])
def test_picks_forms(picks, names):
    raw = _raw()
    before = raw.get_data()
    _, report = blasst.apply_to_mne_raw(raw, picks=picks, line_frequencies=60)
    assert report["ch_names"] == names
    changed = [n for n, a, b in zip(raw.ch_names, raw.get_data(), before) if not np.array_equal(a, b)]
    assert changed == names


def test_copy_leaves_original_untouched():
    raw = _raw()
    before = raw.get_data()
    out, _ = blasst.apply_to_mne_raw(raw, copy=True, line_frequencies=60)
    assert out is not raw
    np.testing.assert_array_equal(raw.get_data(), before)
    assert not np.array_equal(out.get_data(), before)


def test_line_frequency_from_info():
    _, report = blasst.apply_to_mne_raw(_raw(line_freq=50.0))
    np.testing.assert_array_equal(report["line_frequencies"], [50.0])
    _, report = blasst.apply_to_mne_raw(_raw(line_freq=50.0), line_frequencies=60)
    np.testing.assert_array_equal(report["line_frequencies"], [60.0])


def test_requires_preload(tmp_path):
    raw = _raw()
    path = tmp_path / "x_raw.fif"
    raw.save(path, verbose=False)
    lazy = mne.io.read_raw_fif(path, preload=False, verbose=False)
    with pytest.raises(RuntimeError, match="load the data"):
        blasst.apply_to_mne_raw(lazy)


def test_boundaries_detected_from_annotations():
    a, b = _raw(40, seed=1), _raw(50, seed=2)
    raw = mne.concatenate_raws([a.copy(), b.copy()], verbose=False)
    _, report = blasst.apply_to_mne_raw(raw.copy(), line_frequencies=60)
    np.testing.assert_array_equal(report["boundary_cuts"], [10000])
    # Same after cropping (first_samp != 0) and with a measurement date.
    cropped = raw.copy().crop(tmin=4.0)
    _, report = blasst.apply_to_mne_raw(cropped, line_frequencies=60)
    np.testing.assert_array_equal(report["boundary_cuts"], [9000])
    dated = raw.copy()
    dated.set_meas_date(1_000_000_000)
    dated.crop(tmin=4.0)
    _, report = blasst.apply_to_mne_raw(dated, line_frequencies=60)
    np.testing.assert_array_equal(report["boundary_cuts"], [9000])
    # Each side equals cleaning that recording on its own.
    out, _ = blasst.apply_to_mne_raw(raw.copy(), line_frequencies=60)
    alone, _ = blasst.apply_to_mne_raw(a.copy(), line_frequencies=60)
    np.testing.assert_array_equal(out.get_data()[:, :10000], alone.get_data())
    # Opting out treats the file as one continuous stretch.
    _, report = blasst.apply_to_mne_raw(raw.copy(), boundary_cuts=None, line_frequencies=60)
    assert report["boundary_cuts"].size == 0
    with pytest.raises(ValueError, match="boundary_cuts"):
        blasst.apply_to_mne_raw(raw.copy(), boundary_cuts="detect")
