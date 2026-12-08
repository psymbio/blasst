"""Optional MNE-Python convenience wrapper. MNE is imported only when used.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import numpy as np

from ._core import blasst


def boundary_cuts_from_annotations(raw):
    """Cut positions implied by a Raw object's discontinuity annotations.

    Uses annotations whose description contains "boundary" (as written by
    ``mne.concatenate_raws`` and the EEGLAB reader) and ``BAD_ACQ_SKIP``.
    For annotations with a duration, both ends are treated as cuts.
    """
    ann = raw.annotations
    keep = [i for i, d in enumerate(ann.description)
            if "boundary" in d.lower() or d == "BAD_ACQ_SKIP"]
    if not keep:
        return np.zeros(0, dtype=int)
    times = np.concatenate((ann.onset[keep], ann.onset[keep] + ann.duration[keep]))
    idx = raw.time_as_index(times, use_rounding=True, origin=ann.orig_time)
    if ann.orig_time is None:
        idx = idx - raw.first_samp
    idx = np.unique(idx)
    return idx[(idx >= 1) & (idx < raw.n_times)]


def apply_to_mne_raw(raw, picks="eeg", boundary_cuts="auto", copy=False, **kwargs):
    """Run BLASST on a preloaded ``mne.io.Raw``.

    Parameters
    ----------
    raw : mne.io.Raw
        Continuous data, loaded into memory (``preload=True`` or
        ``raw.load_data()``).
    picks : str | list | array
        Channels to clean, in any form MNE accepts (default ``"eeg"``; bad
        channels are included).
    boundary_cuts : "auto" | sequence of int | None
        ``"auto"`` (default) takes cuts from the recording's boundary
        annotations, so atoms are never fitted across a discontinuity left by
        concatenation or segment removal. Pass explicit sample indices, or
        ``None`` to treat the recording as one continuous stretch.
    copy : bool
        If True, operate on and return a copy; otherwise modify ``raw`` in
        place (default).
    **kwargs
        Passed to :func:`blasst.blasst`. If ``line_frequencies`` is not given
        and ``raw.info["line_freq"]`` is set, that value is used.

    Returns
    -------
    raw : mne.io.Raw
        The cleaned recording.
    report : dict
        The report from :func:`blasst.blasst`, plus ``ch_names``.
    """
    if not getattr(raw, "preload", False):
        raise RuntimeError("BLASST: load the data first (preload=True or raw.load_data()).")
    if copy:
        raw = raw.copy()
    if isinstance(boundary_cuts, str):
        if boundary_cuts != "auto":
            raise ValueError("BLASST: boundary_cuts must be 'auto', None, or sample indices.")
        boundary_cuts = boundary_cuts_from_annotations(raw)
    if "line_frequencies" not in kwargs and raw.info.get("line_freq") is not None:
        kwargs["line_frequencies"] = raw.info["line_freq"]

    result = {}

    def _clean(data):
        clean, _, report = blasst(data, raw.info["sfreq"], boundary_cuts=boundary_cuts, **kwargs)
        result["report"] = report
        return clean

    raw.apply_function(_clean, picks=picks, channel_wise=False, verbose=False)
    report = result["report"]
    report["ch_names"] = _picked_names(raw, picks)
    return raw, report


def _picked_names(raw, picks):
    """Channel names selected by ``picks``, resolved through MNE's public API."""
    import mne

    # A one-sample stand-in with the same channel info: lets MNE resolve the
    # picks without copying the recording.
    stub = mne.io.RawArray(np.zeros((len(raw.ch_names), 1)), raw.info.copy(), verbose=False)
    return stub.pick(picks, exclude=(), verbose=False).ch_names
