# Changelog

## 1.0.0

First release of the Python package. Numerically equivalent to the original
single-file Python port of BLASST Standalone v1.0.0 (kept in
`tests/_reference_v1.py`): identical accepted-iteration counts and output
within floating-point roundoff on every case in `tests/test_parity.py`.

Compared with that original port:

- Faster (about 2-3x on two cores) and about 3x less memory. The
  reference-band convolution is computed once per pass instead of twice, all
  atoms share one window spectrum when the FFT length allows it, FFT lengths
  are chosen for speed, histogram binning no longer uses a binary search, and
  every per-atom step runs on a thread pool.
- `n_jobs` now sets the number of threads (default: all cores). The original
  used one process per channel, which needed a `__main__` guard on Windows
  and macOS and duplicated the filter cache in every worker.
- Filter spectra kept between calls are bounded by one global limit
  (`set_cache_limit`, default 768 MB) and can be released with `clear_cache`.
  The original could retain up to 768 MB for each of eight cached bands.
- `apply_to_mne_raw` uses only public MNE API, accepts any MNE `picks`
  (array picks raised an error before), detects recording boundaries from
  annotations, takes the line frequency from `raw.info["line_freq"]` when it
  is set, and can return a copy.
- The short-segment message is a `RuntimeWarning` instead of printed text.
- `examples/` has two scripts that draw before/after figures, including a
  comparison with notch filters.
