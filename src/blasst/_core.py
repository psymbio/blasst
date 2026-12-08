"""BLASST numerical core and the NumPy-level public function.

Port of the MATLAB packages +blasstcore / +blasstoptACH / +blasstdispatch and
blasst_standalone.m (adapted from Kenneth R. Ball's 2015 BLASST, Apache-2.0).

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import math
import os
import threading
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import scipy.fft as sfft
from scipy.special import erf

_EPS = np.finfo(float).eps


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


def _is_smooth7(n):
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n == 1


def _next_smooth7(n):
    """Smallest integer >= n whose only prime factors are 2, 3, 5, 7."""
    n = int(n)
    while not _is_smooth7(n):
        n += 1
    return n


# Measured cost of a complex FFT per sample and per prime factor (pocketfft /
# ducc, the SciPy backend): factors of 2 are the cheapest per bit.
_FACTOR_COST = {2: 1.3, 3: 3.0, 5: 4.9, 7: 5.6}


def _factor_cost(n):
    """Per-sample FFT cost of length ``n``; inf unless n is 7-smooth."""
    cost = 0.0
    for p, c in _FACTOR_COST.items():
        while n % p == 0:
            n //= p
            cost += c
    return cost if n == 1 else math.inf


def _smooth7_between(lo, hi):
    """All 7-smooth integers in [lo, hi]."""
    out = []
    p7 = 1
    while p7 <= hi:
        p5 = p7
        while p5 <= hi:
            p3 = p5
            while p3 <= hi:
                v = p3
                while v < lo:
                    v *= 2
                while v <= hi:
                    out.append(v)
                    v *= 2
                p3 *= 3
            p5 *= 5
        p7 *= 7
    return out


@lru_cache(maxsize=256)
def _fast_len(n_min, unit=1):
    """Cheapest 7-smooth multiple of ``unit`` that is >= ``n_min``.

    Any length >= n_min gives the same linear convolution, so the choice only
    affects speed (and floating-point roundoff). Looks up to 25 % past the
    smallest admissible length, where a length with better factors can be
    faster than a shorter one. ``unit`` must itself be 7-smooth.
    """
    q0 = -(-int(n_min) // unit)
    base = _factor_cost(unit)
    candidates = _smooth7_between(q0, q0 + max(q0 // 4, 1))
    if not candidates:  # tiny inputs only
        return unit * _next_smooth7(q0)
    return unit * min(candidates, key=lambda q: (q * (base + _factor_cost(q)), q))


# --------------------------------------------------------------------------
# Execution context: thread pool + per-thread FFT scratch buffers
# --------------------------------------------------------------------------
def _available_cpus():
    if hasattr(os, "process_cpu_count"):  # Python >= 3.13, honours affinity
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


class _Context:
    """Runs independent per-filter work items on a thread pool.

    NumPy and SciPy release the GIL inside the FFT and element-wise loops, so
    threads scale without the pickling and memory cost of processes.
    """

    def __init__(self, smooth, n_threads):
        self.smooth = smooth
        self.n_threads = n_threads
        self._pool = ThreadPoolExecutor(n_threads) if n_threads > 1 else None
        self._local = threading.local()

    def map(self, fn, n_items):
        if self._pool is None or n_items < 2:
            for i in range(n_items):
                fn(i)
        else:
            for _ in self._pool.map(fn, range(n_items)):
                pass  # iterating re-raises worker exceptions

    def scratch(self, nn):
        buf = getattr(self._local, "buf", None)
        if buf is None or buf.size != nn:
            buf = self._local.buf = np.empty(nn, dtype=complex)
        return buf

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()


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
        self.key = (f, r, srate, scale)
        self.scale = scale
        self.n2 = scale * 2
        self.n = 2 * self.n2 + 1
        win = np.arange(-self.n2, self.n2 + 1)
        grid = srate * _colon(0, 1 / (2 * scale), 0.5)
        index = np.arange(grid.size)  # grid[j] = srate * j / (2 * scale)
        target = (grid >= f - r) & (grid <= f + r)
        left = (grid >= f - 3 * r) & (grid <= f - 2 * r)
        right = (grid >= f + 2 * r) & (grid <= f + 3 * r)
        self.fs = grid[target]
        self.tfs = np.concatenate((grid[left], grid[right]))
        if self.fs.size == 0 or self.tfs.size == 0:
            raise ValueError("BLASST: no Gabor frequencies in target or reference band.")
        self.bins = {"target": index[target],
                     "reference": np.concatenate((index[left], index[right]))}
        self.wavelets = _complex_gabor(self.fs / srate, scale, 0, win)
        self.test_wavelets = _complex_gabor(self.tfs / srate, scale, 0, win)
        w = np.abs(1.0 / (self.fs[:, None] - self.tfs[None, :]))
        self.weights = w / w.sum(axis=1, keepdims=True)  # (n_target, n_reference)
        # Real and imaginary parts side by side: the atom inner products become
        # one real matrix product instead of a complex one.
        self.wavelets_ri = np.ascontiguousarray(
            np.concatenate((self.wavelets.real, self.wavelets.imag), axis=0).T)

    def atoms(self, which):
        return self.wavelets if which == "target" else self.test_wavelets


_BAND_CACHE: OrderedDict = OrderedDict()
_BAND_CACHE_MAX = 8
_FFT_CACHE: OrderedDict = OrderedDict()
_FFT_CACHE_LIMIT = [768 * 1024**2]  # bytes; same bound as the MATLAB filter cache
_CACHE_LOCK = threading.Lock()


def _get_band(f, r, srate, scale):
    key = (f, r, srate, scale)
    with _CACHE_LOCK:
        band = _BAND_CACHE.get(key)
        if band is not None:
            _BAND_CACHE.move_to_end(key)
            return band
    band = _Band(f, r, srate, scale)
    with _CACHE_LOCK:
        _BAND_CACHE[key] = band
        while len(_BAND_CACHE) > _BAND_CACHE_MAX:
            _BAND_CACHE.popitem(last=False)
    return band


def _trim_fft_cache(keep_recent=0):
    """Evict least-recently-used spectra beyond the byte limit."""
    with _CACHE_LOCK:
        while (len(_FFT_CACHE) > keep_recent
               and sum(v.nbytes for v in _FFT_CACHE.values()) > _FFT_CACHE_LIMIT[0]):
            _FFT_CACHE.popitem(last=False)


def _cached_fft(key, compute):
    with _CACHE_LOCK:
        if key in _FFT_CACHE:
            _FFT_CACHE.move_to_end(key)
            return _FFT_CACHE[key]
    value = compute()
    with _CACHE_LOCK:
        _FFT_CACHE[key] = value
    # The two newest entries are the pair in use by the current record; keeping
    # them costs no extra peak memory and avoids recomputing them every pass.
    _trim_fft_cache(keep_recent=2)
    return value


def clear_cache():
    """Release the cached Gabor dictionaries and filter spectra."""
    with _CACHE_LOCK:
        _BAND_CACHE.clear()
        _FFT_CACHE.clear()


def set_cache_limit(megabytes):
    """Set the memory bound (in MB) for filter spectra kept between calls.

    The default is 768 MB. Spectra for the record being processed are always
    kept while it runs; this limit governs what survives for reuse afterwards.
    """
    megabytes = float(megabytes)
    if not (megabytes >= 0):
        raise ValueError("BLASST: cache limit must be a non-negative number of megabytes.")
    _FFT_CACHE_LIMIT[0] = int(megabytes * 1024**2)
    _trim_fft_cache()


# --------------------------------------------------------------------------
# Band power of a signal: log |x * g_k|^2 for every atom k of a band
# --------------------------------------------------------------------------
class _Plan:
    """How to convolve a length-``n_signal`` signal with a band's atoms."""

    def __init__(self, band, n_signal, ctx):
        self.band = band
        n_min = band.n + n_signal  # linear-convolution length used by BLASST
        unit = 2 * band.scale
        self.shifted = ctx.smooth and _is_smooth7(unit)
        if self.shifted:
            # Atom k is the Gaussian window modulated to grid frequency
            # j_k / (2 * scale). When the FFT length is a multiple of 2 * scale
            # that frequency is an exact FFT bin, so every atom spectrum is the
            # window spectrum circularly shifted by j_k * q bins (times a unit
            # phase factor that power discards). One spectrum serves all atoms.
            self.nn = _fast_len(n_min, unit)
            self.q = self.nn // unit
        else:
            self.nn = _fast_len(n_min) if ctx.smooth else n_min

    def spectrum(self, which, ctx):
        band = self.band
        if self.shifted:
            return _cached_fft(
                ("window", band.scale, self.nn),
                lambda: sfft.fft(np.abs(band.wavelets[0]), self.nn))
        return _cached_fft(
            (band.key, which, self.nn),
            lambda: sfft.fft(band.atoms(which), self.nn, axis=1, workers=ctx.n_threads))


def _log_band_power(y, band, which, ctx, out=None):
    """``log(abs(multiConvolveFFT(atoms, y)) ** 2)``, one row per atom.

    Full linear convolution cropped to ``len(y)``, as in the MATLAB source.
    Zero power gives -inf, exactly as the reference computation does.
    """
    n_rows = band.atoms(which).shape[0]
    N = y.size
    plan = _Plan(band, N, ctx)
    nn = plan.nn
    F = plan.spectrum(which, ctx)
    yF = sfft.fft(y, nn)
    start = band.n2  # floor(L / 2 + 1) - 1 for the odd atom length L
    if out is None:
        out = np.empty((n_rows, N))
    shifts = (band.bins[which] * plan.q) % nn if plan.shifted else None

    def row(k):
        buf = ctx.scratch(nn)
        if shifts is None:
            np.multiply(yF, F[k], out=buf)
        else:
            s = int(shifts[k])
            np.multiply(yF[s:], F[:nn - s], out=buf[s:])
            np.multiply(yF[:s], F[nn - s:], out=buf[:s])
        c = sfft.ifft(buf, overwrite_x=True)
        o = out[k]
        np.abs(c[start:start + N], out=o)
        np.multiply(o, o, out=o)
        with np.errstate(divide="ignore"):
            np.log(o, out=o)

    ctx.map(row, n_rows)
    return out


# --------------------------------------------------------------------------
# MATLAB ``hist``-compatible histograms of the rows of a matrix
# --------------------------------------------------------------------------
def _bin_index(v, inner, ext):
    """``np.searchsorted(inner, v, side='right')`` for near-uniform edges.

    Guesses the bin arithmetically, verifies every guess against the actual
    edges, and falls back to a binary search for any value that fails, so the
    result is exactly the binary-search result (NaN and infinities included).
    """
    m = inner.size
    span = inner[-1] - inner[0] if m > 1 else 0.0
    if not (span > 0 and np.isfinite(span)):
        return np.searchsorted(inner, v, side="right")
    k = (m - 1) / span
    g = v * k
    g += 1.0 - inner[0] * k
    with np.errstate(invalid="ignore"):
        idx = g.astype(np.intp)  # garbage for NaN/inf: caught by the check
    ok = v >= ext.take(idx, mode="clip")  # bin i is [ext[i], ext[i + 1])
    ok &= v < ext[1:].take(idx, mode="clip")
    ok &= idx >= 0
    ok &= idx <= m
    if not ok.all():
        bad = np.flatnonzero(~ok)
        idx[bad] = np.searchsorted(inner, v[bad], side="right")
    return idx


def _hist_rows(Y, spec, ctx):
    """Histogram each row of Y with MATLAB ``hist`` bin edges.

    Y : (n_rows, n_samples). spec : bin count (int) or vector of centers.
    Returns counts (n_bins, n_rows) and centers (n_bins,).
    """
    n_rows = Y.shape[0]
    if np.isscalar(spec):
        nbins = int(spec)
        lo = np.empty(n_rows)
        hi = np.empty(n_rows)

        def extrema(k):
            lo[k] = Y[k].min()
            hi[k] = Y[k].max()

        ctx.map(extrema, n_rows)
        miny, maxy = lo.min(), hi.max()
        if not (np.isfinite(miny) and np.isfinite(maxy)):
            fin = Y[np.isfinite(Y)]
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
    ext = np.concatenate(([-np.inf], inner, [np.inf]))  # bin i is [ext[i], ext[i+1])
    counts = np.zeros((nbins, n_rows))

    def count(k):
        counts[:, k] = np.bincount(_bin_index(Y[k], inner, ext), minlength=nbins)

    ctx.map(count, n_rows)
    return counts, centers


# --------------------------------------------------------------------------
# Numerical kernels
# --------------------------------------------------------------------------
def _margin(band, rez):
    """Samples of reference-band power needed beyond each end of the record.

    Atom centers reach at most ``n2 - 1`` samples past either end, and the
    power modulator is averaged over +-scale / (2 * rez) samples around each.
    """
    return band.n2 + int(math.ceil(band.scale / (2 * rez))) + 2


def _evaluate(x, band, rez, ctx):
    """Stop criterion of ``x`` and the reference-band power the next pass needs.

    Returns (bdist, max_flag, log_ref) where ``bdist`` is the Bhattacharyya
    distance between target- and reference-band log power, and ``log_ref`` is
    the log reference-band power of ``x`` extended by ``_margin`` zeros per
    side. The stop criterion reads the part of ``log_ref`` inside the record;
    the next matching-pursuit pass builds its power modulator from all of it.
    (The MATLAB code convolves the reference band twice for these two uses,
    and pads by two full atom lengths; the values are the same.)
    """
    N = x.size
    pad = _margin(band, rez)
    xpad = np.zeros(N + 2 * pad)
    xpad[pad:pad + N] = x
    log_ref = _log_band_power(xpad, band, "reference", ctx)
    log_tgt = _log_band_power(x, band, "target", ctx)
    nbins = int(math.ceil(2 * N ** (1 / 3)))
    d_hists, centers = _hist_rows(log_ref[:, pad:pad + N], nbins, ctx)
    d_compare = (d_hists / N @ band.weights.T).mean(axis=1)
    c_hists, _ = _hist_rows(log_tgt, centers, ctx)
    c_compare = (c_hists / N).mean(axis=1)
    max_flag = int(np.argmax(c_compare)) == nbins - 1
    bdist = -np.log(np.sum(np.sqrt(d_compare * c_compare)) + 1e-8)
    return bdist, max_flag, log_ref


def _atomic_iteration(x, band, rez, manual_offset, log_ref, ctx):
    """One matching-pursuit pass. Returns (removed, cleaned)."""
    N = x.size
    scale, n2, n = band.scale, band.n2, band.n
    time_jump = scale / rez / math.sqrt(math.pi)
    R = np.arange(-(rez * 10), rez * 10 + 1)
    scaling = 1.0 / np.sum(np.exp(-(R**2) / rez**2))
    pad = 2 * n

    xpad = np.concatenate((np.zeros(pad), x, np.zeros(pad)))

    # Power modulator: weighted geometric mean of reference-band power at each
    # target frequency, sqrt(exp(weights @ log |C|^2)).
    modulator = band.weights @ log_ref

    def root(i):
        np.exp(modulator[i], out=modulator[i])
        np.sqrt(modulator[i], out=modulator[i])

    ctx.map(root, modulator.shape[0])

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

    mod_off = _colon(-scale / (2 * rez), 1, scale / (2 * rez))
    shift = pad - _margin(band, rez)  # modulator column 0 is padded sample `shift`
    X = np.empty((centers.size, n))
    pM = np.empty((centers.size, modulator.shape[0]))
    for j, c in enumerate(centers):
        X[j] = xpad[c - 1 - n2:c + n2]
        idx = _mround(mod_off + c).astype(np.int64) - 1 - shift
        if idx[0] < 0 or idx[-1] >= modulator.shape[1]:
            raise RuntimeError("BLASST internal error: atom center outside the modulator margin.")
        pM[j] = modulator[:, idx].mean(axis=1)

    n_t = band.wavelets.shape[0]
    ri = X @ band.wavelets_ri  # <x, g> real and imaginary parts
    amplitude = np.maximum(0.0, np.hypot(ri[:, :n_t], ri[:, n_t:]) - pM)
    which = np.argmax(amplitude, axis=1)
    rows = np.arange(centers.size)
    amps = amplitude[rows, which]
    phase = -np.arctan2(ri[rows, n_t + which], ri[rows, which])
    gain = scaling * amps / weights * math.sqrt(2)

    y = np.zeros_like(xpad)
    for j, c in enumerate(centers):
        if gain[j] == 0:
            continue
        atom = gain[j] * np.real(np.exp(1j * phase[j]) * band.wavelets[which[j]])
        sl = slice(c - 1 - n2, c + n2)
        xpad[sl] -= atom
        y[sl] += atom
    return y[pad:-pad], xpad[pad:-pad]


def _denoise_record(x, frequencies, widths, srate, scale, resolution, max_iterations, ctx):
    x = np.asarray(x, dtype=float).ravel().copy()
    removed = np.zeros_like(x)
    counts = np.zeros(len(frequencies), dtype=int)
    manual_offset = math.log2(scale) + 1
    for k, (f, r) in enumerate(zip(frequencies, widths)):
        band = _get_band(float(f), float(r), float(srate), int(scale))
        prev, _, log_ref = _evaluate(x, band, resolution, ctx)
        for it in range(1, max_iterations + 1):
            cand_removed, cand = _atomic_iteration(
                x, band, resolution, (it - 1) * manual_offset, log_ref, ctx)
            del log_ref
            nxt, max_flag, log_ref = _evaluate(cand, band, resolution, ctx)
            if nxt >= prev and not max_flag:
                break  # never accept the pass that first worsens the criterion
            prev = nxt
            removed += cand_removed
            x = cand
            counts[k] = it
        del log_ref
    return x, removed, counts


def _denoise_segmented(raw, frequencies, widths, srate, scale, resolution,
                       max_iterations, segment_samples, ctx):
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
            resolution, max_iterations, ctx)
        clean[core_start:core_end] = local[core_start - ext_start:core_end - ext_start]
        counts = np.maximum(counts, local_counts)
    return clean, raw - clean, counts


def _denoise_channel(channel, starts, ends, active, frequencies, widths, srate,
                     scale, resolution, max_iterations, segment_samples, ctx):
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
                raw, frequencies, widths, srate, scale, resolution, max_iterations, ctx)
        else:
            out, dropped, seg_counts = _denoise_segmented(
                raw, frequencies, widths, srate, scale, resolution,
                max_iterations, int(segment_samples), ctx)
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
    for lat in np.atleast_1d(latencies):
        if not (np.isfinite(lat) and 0.5 <= lat <= n_samples + 0.5):
            raise ValueError("BLASST: boundary latency out of range.")
        k = int(math.floor(lat))
        if 1 <= k < n_samples:
            cuts.append(k)
    return np.unique(np.array(cuts, dtype=int))


def blasst(data, srate, line_frequencies=60, half_bandwidths=2, scale_seconds=4,
           resolution=2, max_iterations=50, channels=None, segment_seconds=np.inf,
           boundary_cuts=None, implementation="optimized", n_jobs=None,
           show_progress=False):
    """Channel-wise BLASST line-noise removal.

    Parameters
    ----------
    data : ndarray, shape (channels, samples) or (channels, samples, trials)
        Real floating-point data. The input is not modified.
    srate : float
        Sampling rate in Hz.
    line_frequencies : float or sequence of float
        Target frequency or frequencies in Hz (e.g. ``60`` or ``[60, 120]``).
    half_bandwidths : float or sequence of float
        Search half-width in Hz around each target (scalar or one per
        frequency). The band from ``f - 3 * w`` to ``f + 3 * w`` must lie
        inside (0, Nyquist).
    scale_seconds : float
        Gabor atom scale in seconds. Each continuous stretch of data must be
        at least ``max(8 * scale_seconds, 10)`` seconds long.
    resolution : int
        Gabor placement density (>= 1).
    max_iterations : int
        Upper bound on matching-pursuit passes per channel and frequency.
    channels : sequence of int, optional
        Channel indices to process (default all); others are copied.
    segment_seconds : float
        Finite core segment length to bound memory on long recordings, or
        ``inf`` (default) for whole-record processing. Segmented results are
        close to, but not the same as, whole-record results.
    boundary_cuts : sequence of int, optional
        Cut positions K (the recording is split into [0, K) and [K, N));
        atoms are never fitted across a cut. Intervals shorter than the
        minimum length are left unchanged, with a warning. Continuous
        (single-trial) data only.
    implementation : {'optimized', 'legacy'}
        FFT-length policy. ``'optimized'`` pads to fast (7-smooth) lengths;
        ``'legacy'`` uses the exact filter + signal length. The two agree to
        floating-point roundoff.
    n_jobs : int, optional
        Number of threads (default: all available cores).
    show_progress : bool
        Print one line per completed channel.

    Returns
    -------
    clean : ndarray
        Data with line noise removed; same shape and dtype as ``data``.
    removed : ndarray
        The removed component (``data - clean`` up to dtype rounding).
    report : dict
        Effective parameters and accepted iteration counts.
    """
    data = np.asarray(data)
    if not (np.issubdtype(data.dtype, np.floating) and data.ndim in (2, 3)):
        raise ValueError("BLASST: data must be a real float channels x samples (x trials) array.")
    if data.size == 0 or data.shape[1] < 2:
        raise ValueError("BLASST: at least two samples are required.")
    try:
        srate = float(srate)
    except (TypeError, ValueError):
        srate = math.nan
    if not (np.isfinite(srate) and srate > 0):
        raise ValueError("BLASST: srate must be a positive finite scalar.")
    if not np.all(np.isfinite(data)):
        raise ValueError("BLASST: input contains NaN or Inf.")
    implementation = str(implementation).lower()
    if implementation not in ("optimized", "legacy"):
        raise ValueError("BLASST: implementation must be 'optimized' or 'legacy'.")
    smooth = implementation == "optimized"
    if n_jobs is None or n_jobs == -1:
        n_threads = _available_cpus()
    elif isinstance(n_jobs, (int, np.integer)) and n_jobs >= 1:
        n_threads = int(n_jobs)
    else:
        raise ValueError("BLASST: n_jobs must be a positive integer, -1 or None.")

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
        warnings.warn(
            f"BLASST: {skipped.sum()}/{starts.size} boundary-separated segments are "
            f"shorter than {min_samples} samples; leaving {seg_len[skipped].sum()}/{N} "
            f"samples unchanged.", RuntimeWarning, stacklevel=2)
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
    jobs = [(ch, tr) for tr in range(n_trials) for ch in channels]
    t0 = time.time()

    ctx = _Context(smooth, n_threads)
    try:
        for k, (ch, tr) in enumerate(jobs, 1):
            c, r, counts, by_seg = _denoise_channel(
                data3[ch, :, tr], starts, ends, active, freqs, widths, srate,
                scale, resolution, max_iterations, segment_samples, ctx)
            clean[ch, :, tr] = c
            removed[ch, :, tr] = r
            iterations[ch, :, tr] = counts
            iterations_by_segment[ch, :, :, tr] = by_seg
            if show_progress:
                print(f"BLASST {k}/{len(jobs)} ch {ch}, trial {tr}; accepted iterations "
                      f"{int(by_seg.sum())}; total {time.time() - t0:.1f} s", flush=True)
    finally:
        ctx.close()
        _trim_fft_cache()

    report = dict(
        version=_version(), algorithm="Ball BLASST", implementation=implementation,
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
        n_threads=n_threads,
        elapsed_seconds=time.time() - t0,
    )
    if squeeze:
        clean, removed = clean[:, :, 0], removed[:, :, 0]
    return clean, removed, report


def _version():
    from . import __version__
    return __version__
