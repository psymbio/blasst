# FROZEN REFERENCE -- do not edit.
# The original single-file Python port of BLASST Standalone v1.0.0, kept verbatim
# below as the regression oracle for tests/test_parity.py. The package in
# src/blasst must reproduce its output to floating-point roundoff.
# ---------------------------------------------------------------------------
"""BLASST line-noise removal -- Python port of BLASST Standalone v1.0.0.

Port of the MATLAB packages +blasstcore / +blasstoptACH / +blasstdispatch and
blasst_standalone.m (adapted from Kenneth R. Ball's 2015 BLASST, Apache-2.0).

References
----------
Ball et al. (2017), IEEE Trans Biomed Eng. DOI: 10.1109/TBME.2016.2632119
Maruyama et al. (2026), Cortex. DOI: 10.1016/j.cortex.2026.11.005

Quick start
-----------
    from blasst import blasst
    clean, removed, report = blasst(data, srate, line_frequencies=60)

``data`` is channels x samples (or channels x samples x trials).

Notes on the two MATLAB implementations
---------------------------------------
``implementation='optimized'`` (default) pads FFTs to the next 7-smooth length,
as +blasstoptACH does. ``implementation='legacy'`` uses the exact
filter+signal length, as +blasstcore does. All other steps are shared: the
optimized atom-amplitude formula (|<x, g>| - modulator) is algebraically the
same quantity the legacy code computes by building every phase-aligned real
atom, so only floating-point roundoff differs.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from functools import lru_cache

import numpy as np
import scipy.fft as sfft
from scipy.special import erf

__version__ = "1.0.0"
__all__ = ["blasst", "apply_to_mne_raw", "boundary_cuts_from_latencies"]

_EPS = np.finfo(float).eps
_FFT_CACHE_MAX_BYTES = 768 * 1024**2  # same bound as the MATLAB filter cache


# --------------------------------------------------------------------------
# MATLAB-compatibility helpers
# --------------------------------------------------------------------------
def _mround(x):
    """MATLAB round(): halves away from zero (NumPy rounds halves to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _colon(a, d, b):
    """MATLAB ``a:d:b`` for d > 0, reproducing its endpoint/roundoff rules."""
    a, d, b = float(a), float(d), float(b)
    if d <= 0 or a > b:
        return np.zeros(0)
    tol = 2.0 * _EPS * max(abs(a), abs(b))
    if a == math.floor(a) and d == 1:
        n = int(math.floor(b) - a)
    elif a == math.floor(a) and d == math.floor(d):
        q = math.floor(a / d)
        r = a - q * d
        n = int(math.floor((b - r) / d) - q)
    else:
        n = int(_mround((b - a) / d))
        if (a + n * d - b) > tol:
            n -= 1
    c = a + n * d
    if (c - b) > -tol:
        c = b
    v = np.zeros(n + 1)
    k = np.arange(n // 2 + 1)
    v[k] = a + k * d
    v[n - k] = c - k * d
    if n % 2 == 0:
        v[n // 2] = (a + c) / 2
    return v


def _next_smooth7(n):
    """Smallest integer >= n whose only prime factors are 2, 3, 5, 7."""
    n = int(n)
    while True:
        r = n
        for p in (2, 3, 5, 7):
            while r % p == 0:
                r //= p
        if r == 1:
            return n
        n += 1


def _compatible_hist(y, spec):
    """Column-wise histogram with MATLAB ``hist`` bin edges.

    y : (n_samples, n_columns). spec : bin count (int) or vector of centers.
    Returns counts (n_bins, n_columns) and centers (n_bins,).
    """
    y = np.asarray(y, dtype=float)
    if np.isscalar(spec):
        nbins = int(spec)
        miny, maxy = y.min(), y.max()
        if not (np.isfinite(miny) and np.isfinite(maxy)):
            fin = y[np.isfinite(y)]
            if fin.size == 0:
                miny = maxy = 0.0
            else:
                miny, maxy = fin.min(), fin.max()
        if miny == maxy:
            miny = miny - math.floor(nbins / 2) - 0.5
            maxy = maxy + math.ceil(nbins / 2) - 0.5
        edges = np.linspace(miny, maxy, nbins + 1)
        centers = edges[:-1] + (edges[1] - edges[0]) / 2
    else:
        centers = np.asarray(spec, dtype=float).ravel()
        nbins = centers.size
        edges = np.concatenate(([-np.inf], centers[:-1] + np.diff(centers) / 2, [np.inf]))
    inner = edges[1:-1]
    inner = inner + np.spacing(np.abs(inner))  # hist's one-ULP edge shift
    counts = np.zeros((nbins, y.shape[1]))
    for j in range(y.shape[1]):
        idx = np.searchsorted(inner, y[:, j], side="right")  # bins are [e_i, e_i+1)
        counts[:, j] = np.bincount(idx, minlength=nbins)
    return counts, centers


# --------------------------------------------------------------------------
# Gabor dictionary for one line frequency
# --------------------------------------------------------------------------
def _complex_gabor(f, s, u, t):
    """Complex Gabor atoms; rows = frequencies (cycles/sample), cols = time."""
    f = np.atleast_1d(np.asarray(f, dtype=float))[:, None]
    tt = np.asarray(t, dtype=float)[None, :] - u
    carrier = np.exp(1j * 2 * np.pi * f * tt)
    if np.isinf(s):
        return carrier
    g1 = 2 ** (1 / 4) / np.sqrt(s) * np.exp(-np.pi / s**2 * tt**2)
    return g1 * carrier


class _Band:
    """Target/reference atoms for one (frequency, half-width, srate, scale)."""

    def __init__(self, f, r, srate, scale):
        self.scale = scale
        self.n2 = scale * 2
        self.n = 2 * self.n2 + 1
        win = np.arange(-self.n2, self.n2 + 1)
        grid = srate * _colon(0, 1 / (2 * scale), 0.5)
        self.fs = grid[(grid >= f - r) & (grid <= f + r)]
        tfsl = grid[(grid >= f - 3 * r) & (grid <= f - 2 * r)]
        tfsr = grid[(grid >= f + 2 * r) & (grid <= f + 3 * r)]
        self.tfs = np.concatenate((tfsl, tfsr))
        if self.fs.size == 0 or self.tfs.size == 0:
            raise ValueError("BLASST: no Gabor frequencies in target or reference band.")
        self.wavelets = _complex_gabor(self.fs / srate, scale, 0, win)
        self.test_wavelets = _complex_gabor(self.tfs / srate, scale, 0, win)
        w = np.abs(1.0 / (self.fs[:, None] - self.tfs[None, :]))
        self.weights = w / w.sum(axis=1, keepdims=True)  # (n_target, n_reference)
        self._fft_cache: OrderedDict = OrderedDict()

    def _filter_fft(self, which, nn):
        key = (which, nn)
        if key in self._fft_cache:
            self._fft_cache.move_to_end(key)
            return self._fft_cache[key]
        filt = self.wavelets if which == "target" else self.test_wavelets
        fF = sfft.fft(filt, nn, axis=1, workers=-1)
        if fF.nbytes <= _FFT_CACHE_MAX_BYTES:
            while self._fft_cache and sum(v.nbytes for v in self._fft_cache.values()) + fF.nbytes > _FFT_CACHE_MAX_BYTES:
                self._fft_cache.popitem(last=False)
            self._fft_cache[key] = fF
        return fF

    def convolve(self, which, y, smooth):
        """multiConvolveFFT: full linear convolution cropped to len(y)."""
        L = self.n
        nn = L + y.size
        if smooth:
            nn = _next_smooth7(nn)
        yF = sfft.fft(y, nn, workers=-1)
        C = sfft.ifft(yF[None, :] * self._filter_fft(which, nn), axis=1, workers=-1)
        start = int(math.floor(L / 2 + 1)) - 1
        return C[:, start:start + y.size]


@lru_cache(maxsize=8)
def _get_band(f, r, srate, scale):
    return _Band(f, r, srate, scale)


# --------------------------------------------------------------------------
# Numerical kernels
# --------------------------------------------------------------------------
def _build_power_modulator(xpad, band, smooth):
    """Weighted geometric mean of reference-band power at each target freq."""
    C = band.convolve("reference", xpad, smooth)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(np.exp(band.weights @ np.log(np.abs(C) ** 2)))


def _stop_criterion(x, band, smooth):
    """Bhattacharyya distance between target- and reference-band log power."""
    N = x.size
    C = np.abs(band.convolve("target", x, smooth))
    D = np.abs(band.convolve("reference", x, smooth))
    nbins = int(math.ceil(2 * N ** (1 / 3)))
    with np.errstate(divide="ignore"):
        logD = np.log(D**2).T
        logC = np.log(C**2).T
    d_hists, centers = _compatible_hist(logD, nbins)
    d_compare = (d_hists / N @ band.weights.T).mean(axis=1)
    c_hists, _ = _compatible_hist(logC, centers)
    c_compare = (c_hists / N).mean(axis=1)
    max_flag = int(np.argmax(c_compare)) == nbins - 1
    bdist = -np.log(np.sum(np.sqrt(d_compare * c_compare)) + 1e-8)
    return bdist, max_flag


def _atomic_iteration(x, band, rez, manual_offset, smooth):
    """One matching-pursuit pass. Returns (removed, cleaned)."""
    N = x.size
    scale, n2, n = band.scale, band.n2, band.n
    time_jump = scale / rez / math.sqrt(math.pi)
    R = np.arange(-(rez * 10), rez * 10 + 1)
    scaling = 1.0 / np.sum(np.exp(-(R**2) / rez**2))
    pad = 2 * n

    xpad = np.concatenate((np.zeros(pad), x, np.zeros(pad)))
    modulator = _build_power_modulator(xpad, band, smooth)

    # Atom centers (1-based sample positions, as in the MATLAB source).
    centers = list(_colon(1 + manual_offset, time_jump, N))
    if len(centers) < 3:
        raise ValueError("BLASST: too few atom centers; increase recording length.")
    left = [centers[0]]
    centers = centers[1:]
    while _mround(left[0]) > -n2 + 1:
        left.insert(0, left[0] - time_jump)
    while _mround(left[-1]) < n2:
        left.append(left[-1] + time_jump)
        centers = centers[1:]
    right = [centers[-1]]
    centers = centers[:-1]
    while _mround(right[-1]) < N + n2:
        right.append(right[-1] + time_jump)
    while _mround(right[0]) > N - n2:
        right.insert(0, right[0] - time_jump)
        centers = centers[:-1]
    centers = _mround(np.array(left + centers + right))
    weights = (erf(math.sqrt(math.pi) * (N - centers) / scale)
               - erf(math.sqrt(math.pi) * (1 - centers) / scale)) / 2
    weights = weights[1:-1]
    centers = centers[1:-1].astype(np.int64) + pad  # 1-based in padded signal

    win = np.arange(-n2, n2 + 1)
    mod_off = _colon(-scale / (2 * rez), 1, scale / (2 * rez))
    X = np.empty((centers.size, n))
    pM = np.empty((centers.size, modulator.shape[0]))
    for j, c in enumerate(centers):
        X[j] = xpad[win + c - 1]
        idx = _mround(mod_off + c).astype(np.int64) - 1
        pM[j] = modulator[:, idx].mean(axis=1)

    inner = X @ band.wavelets.T
    phase = -np.angle(inner)
    amplitude = np.maximum(0.0, np.abs(inner) - pM)
    which = np.argmax(amplitude, axis=1)
    amps = amplitude[np.arange(centers.size), which]
    gain = scaling * amps / weights * math.sqrt(2)

    y = np.zeros_like(xpad)
    for j, c in enumerate(centers):
        if gain[j] == 0:
            continue
        atom = gain[j] * np.real(np.exp(1j * phase[j, which[j]]) * band.wavelets[which[j]])
        sl = slice(c - 1 - n2, c + n2)
        xpad[sl] -= atom
        y[sl] += atom
    return y[pad:-pad], xpad[pad:-pad]


def _denoise_record(x, frequencies, widths, srate, scale, resolution, max_iterations, smooth):
    x = np.asarray(x, dtype=float).ravel().copy()
    removed = np.zeros_like(x)
    counts = np.zeros(len(frequencies), dtype=int)
    manual_offset = math.log2(scale) + 1
    for k, (f, r) in enumerate(zip(frequencies, widths)):
        band = _get_band(float(f), float(r), float(srate), int(scale))
        prev, _ = _stop_criterion(x, band, smooth)
        for it in range(1, max_iterations + 1):
            cand_removed, cand = _atomic_iteration(
                x, band, resolution, (it - 1) * manual_offset, smooth)
            nxt, max_flag = _stop_criterion(cand, band, smooth)
            if nxt >= prev and not max_flag:
                break  # never accept the pass that first worsens the criterion
            prev = nxt
            removed += cand_removed
            x = cand
            counts[k] = it
    return x, removed, counts


def _denoise_segmented(raw, frequencies, widths, srate, scale, resolution,
                       max_iterations, segment_samples, smooth):
    """Independent extended segments. Not equivalent to whole-record BLASST."""
    raw = np.asarray(raw, dtype=float).ravel()
    N = raw.size
    clean = np.zeros(N)
    counts = np.zeros(len(frequencies), dtype=int)
    context = int(max(4 * scale, _mround(10 * srate)))
    for core_start in range(0, N, segment_samples):
        core_end = min(core_start + segment_samples, N)
        ext_start = max(0, core_start - context)
        ext_end = min(N, core_end + context)
        local, _, local_counts = _denoise_record(
            raw[ext_start:ext_end], frequencies, widths, srate, scale,
            resolution, max_iterations, smooth)
        clean[core_start:core_end] = local[core_start - ext_start:core_end - ext_start]
        counts = np.maximum(counts, local_counts)
    return clean, raw - clean, counts


def _denoise_channel(channel, starts, ends, active, frequencies, widths, srate,
                     scale, resolution, max_iterations, segment_samples, smooth):
    """Process each boundary-separated interval of one channel."""
    clean = channel.copy()
    removed = np.zeros_like(channel)
    counts = np.zeros(len(frequencies), dtype=int)
    by_segment = np.zeros((len(frequencies), len(starts)), dtype=int)
    for s in active:
        sl = slice(starts[s], ends[s])
        raw = channel[sl].astype(float)
        if np.all(raw == raw[0]):
            continue
        if np.isinf(segment_samples) or raw.size <= segment_samples:
            out, dropped, seg_counts = _denoise_record(
                raw, frequencies, widths, srate, scale, resolution, max_iterations, smooth)
        else:
            out, dropped, seg_counts = _denoise_segmented(
                raw, frequencies, widths, srate, scale, resolution,
                max_iterations, int(segment_samples), smooth)
        if not (np.all(np.isfinite(out)) and np.all(np.isfinite(dropped))):
            raise FloatingPointError(f"BLASST: nonfinite result for interval {s}.")
        clean[sl] = out.astype(channel.dtype)
        removed[sl] = dropped.astype(channel.dtype)
        counts = np.maximum(counts, seg_counts)
        by_segment[:, s] = seg_counts
    return clean, removed, counts, by_segment


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def boundary_cuts_from_latencies(latencies, n_samples):
    """Convert EEGLAB boundary latencies (K+0.5, 1-based) to cut indices K.

    A cut K means the recording is split into samples [0, K) and [K, N).
    """
    cuts = []
    for lat in latencies:
        if not (np.isfinite(lat) and 0.5 <= lat <= n_samples + 0.5):
            raise ValueError("BLASST: boundary latency out of range.")
        k = int(math.floor(lat))
        if 1 <= k < n_samples:
            cuts.append(k)
    return np.unique(np.array(cuts, dtype=int))


def blasst(data, srate, line_frequencies=60, half_bandwidths=2, scale_seconds=4,
           resolution=2, max_iterations=50, channels=None, segment_seconds=np.inf,
           boundary_cuts=None, implementation="optimized", n_jobs=1,
           show_progress=False):
    """Channel-wise BLASST line-noise removal.

    Parameters
    ----------
    data : array, (channels, samples) or (channels, samples, trials), float.
    srate : sampling rate in Hz.
    line_frequencies : target frequency/frequencies in Hz.
    half_bandwidths : search half-width in Hz (scalar or one per frequency).
    scale_seconds : Gabor scale in seconds.
    resolution : Gabor placement density (integer >= 1).
    max_iterations : upper bound of passes per channel and frequency.
    channels : channel indices to process (default all); others are copied.
    segment_seconds : finite core segment length, or inf for whole-record.
    boundary_cuts : integer cut positions K (split into [0, K) and [K, N));
        atoms are never fitted across a cut. Too-short intervals are left
        unchanged. Continuous (single-trial) data only.
    implementation : 'optimized' (7-smooth FFT) or 'legacy' (exact FFT length).
    n_jobs : number of worker processes for channels (1 = serial).
    show_progress : print one line per completed channel.

    Returns
    -------
    clean, removed : arrays shaped and typed like ``data``.
    report : dict with effective parameters and accepted iteration counts.
    """
    data = np.asarray(data)
    if not (np.issubdtype(data.dtype, np.floating) and data.ndim in (2, 3)):
        raise ValueError("BLASST: data must be a real float channels x samples (x trials) array.")
    if data.size == 0 or data.shape[1] < 2:
        raise ValueError("BLASST: at least two samples are required.")
    if not (np.isfinite(srate) and srate > 0):
        raise ValueError("BLASST: srate must be a positive finite scalar.")
    if not np.all(np.isfinite(data)):
        raise ValueError("BLASST: input contains NaN or Inf.")
    implementation = str(implementation).lower()
    if implementation not in ("optimized", "legacy"):
        raise ValueError("BLASST: implementation must be 'optimized' or 'legacy'.")
    smooth = implementation == "optimized"

    squeeze = data.ndim == 2
    data3 = data[:, :, None] if squeeze else data
    n_chan, N, n_trials = data3.shape

    freqs = np.atleast_1d(np.asarray(line_frequencies, dtype=float)).ravel()
    widths = np.atleast_1d(np.asarray(half_bandwidths, dtype=float)).ravel()
    if widths.size == 1:
        widths = np.repeat(widths, freqs.size)
    if (widths.size != freqs.size or np.any(~np.isfinite(widths)) or np.any(widths <= 0)
            or np.any(~np.isfinite(freqs)) or np.any(freqs <= 0)):
        raise ValueError("BLASST: frequency centers and positive half-widths must match.")
    if np.any(freqs + 3 * widths >= srate / 2) or np.any(freqs - 3 * widths <= 0):
        raise ValueError("BLASST: target and flanking bands must fit inside (0, Nyquist).")
    if resolution < 1 or int(resolution) != resolution:
        raise ValueError("BLASST: resolution must be an integer >= 1.")
    if max_iterations < 1 or int(max_iterations) != max_iterations:
        raise ValueError("BLASST: max_iterations must be an integer >= 1.")
    resolution, max_iterations = int(resolution), int(max_iterations)

    channels = np.arange(n_chan) if channels is None else np.asarray(channels, dtype=int).ravel()
    if (np.any(channels < 0) or np.any(channels >= n_chan)
            or np.unique(channels).size != channels.size):
        raise ValueError("BLASST: channels must be unique valid indices.")

    scale = int(_mround(scale_seconds * srate))
    if scale < 2:
        raise ValueError("BLASST: Gabor scale must contain at least two samples.")
    min_samples = int(max(8 * scale + 1, _mround(10 * srate)))

    cuts = np.zeros(0, dtype=int) if boundary_cuts is None else np.asarray(boundary_cuts).ravel()
    if cuts.size and (np.any(cuts != np.floor(cuts)) or np.any(cuts < 1) or np.any(cuts >= N)):
        raise ValueError("BLASST: boundary_cuts must be integers in [1, N-1].")
    cuts = np.unique(cuts.astype(int))
    if cuts.size and n_trials != 1:
        raise ValueError("BLASST: boundary_cuts are supported only for continuous data.")
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [N]))
    seg_len = ends - starts
    skipped = seg_len < min_samples
    if cuts.size == 0 and skipped.any():
        raise ValueError(
            f"BLASST: at least {min_samples} samples ({min_samples / srate:.3f} s) "
            f"required at scale {scale_seconds:.3f} s.")
    if skipped.any():
        print(f"BLASST warning: {skipped.sum()}/{starts.size} boundary-separated segments are "
              f"shorter than {min_samples} samples; leaving {seg_len[skipped].sum()}/{N} "
              f"samples unchanged.")
    active = np.flatnonzero(~skipped)

    if np.isfinite(segment_seconds):
        segment_samples = int(math.floor(segment_seconds * srate))
        if segment_samples < min_samples:
            raise ValueError(f"BLASST: segment_seconds must span at least {min_samples / srate:.3f} s.")
    else:
        segment_samples = np.inf

    clean = data3.copy()
    removed = np.zeros_like(data3)
    iterations = np.zeros((n_chan, freqs.size, n_trials), dtype=int)
    iterations_by_segment = np.zeros((n_chan, freqs.size, starts.size, n_trials), dtype=int)
    args = (starts, ends, active, freqs, widths, float(srate), scale, resolution,
            max_iterations, segment_samples, smooth)
    jobs = [(ch, tr) for tr in range(n_trials) for ch in channels]
    t0 = time.time()

    def store(ch, tr, result, k):
        c, r, counts, by_seg = result
        clean[ch, :, tr] = c
        removed[ch, :, tr] = r
        iterations[ch, :, tr] = counts
        iterations_by_segment[ch, :, :, tr] = by_seg
        if show_progress:
            print(f"BLASST {k}/{len(jobs)} ch {ch}, trial {tr}; accepted iterations "
                  f"{int(by_seg.sum())}; total {time.time() - t0:.1f} s", flush=True)

    if n_jobs == 1:
        for k, (ch, tr) in enumerate(jobs, 1):
            store(ch, tr, _denoise_channel(data3[ch, :, tr], *args), k)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=None if n_jobs in (-1, None) else n_jobs) as pool:
            futures = [pool.submit(_denoise_channel, data3[ch, :, tr], *args) for ch, tr in jobs]
            for k, ((ch, tr), fut) in enumerate(zip(jobs, futures), 1):
                store(ch, tr, fut.result(), k)

    report = dict(
        version=__version__, algorithm="Ball BLASST", implementation=implementation,
        srate=srate, line_frequencies=freqs, half_bandwidths=widths,
        scale_seconds=scale_seconds, scale_samples=scale, resolution=resolution,
        max_iterations=max_iterations, channels=channels,
        segment_seconds=segment_seconds, segment_samples=segment_samples,
        boundary_cuts=cuts, minimum_samples_required=min_samples,
        continuous_segment_ranges=np.c_[starts, ends],
        processed_segment_ranges=np.c_[starts[~skipped], ends[~skipped]],
        skipped_segment_ranges=np.c_[starts[skipped], ends[skipped]],
        skipped_sample_count=int(seg_len[skipped].sum()),
        accepted_iterations=iterations[:, :, 0] if squeeze else iterations,
        accepted_iterations_by_segment=(iterations_by_segment[..., 0] if squeeze
                                        else iterations_by_segment),
        elapsed_seconds=time.time() - t0,
    )
    if squeeze:
        clean, removed = clean[:, :, 0], removed[:, :, 0]
    return clean, removed, report


def apply_to_mne_raw(raw, picks="eeg", **kwargs):
    """Run BLASST in place on a preloaded ``mne.io.Raw``; returns (raw, report).

    Recording discontinuities are not detected here: pass ``boundary_cuts``
    yourself if the file was concatenated or had segments removed.
    """
    import mne
    idx = mne.pick_types(raw.info, eeg=True, exclude=[]) if picks == "eeg" \
        else mne.io.pick._picks_to_idx(raw.info, picks)
    clean, _, report = blasst(raw.get_data(picks=idx), raw.info["sfreq"], **kwargs)
    raw._data[idx] = clean
    return raw, report