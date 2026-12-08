# blasst

Line-noise removal for EEG and other biomedical signals with **BLASST**
(Band Limited Atomic Sampling with Spectral Tuning; Ball et al., 2017).

BLASST removes 50/60 Hz utility noise whose amplitude and frequency drift over
time. Instead of notching out a band, it fits short Gabor atoms to the line
component and subtracts only what stands out above the neighbouring
frequencies, so the broadband signal in the same band is left in place.

This package is a Python port of BLASST Standalone v1.0.0 (MATLAB). It needs
only NumPy and SciPy; MNE-Python is optional.

![Before and after BLASST on simulated EEG: the 60 Hz peak is removed from the power spectrum and the cleaned trace matches the true signal](https://raw.githubusercontent.com/psymbio/blasst/main/examples/blasst_demo.png)

*Simulated EEG with drifting 60 Hz noise. Made with
[`examples/plot_demo.py`](https://github.com/psymbio/blasst/blob/main/examples/plot_demo.py).*

![Power spectra from 50 to 70 Hz for 32 simulated channels: original signal, narrow notch, wide notch and BLASST. The notch filters leave a gap around 60 Hz; BLASST removes the peak and keeps the spectrum around it](https://raw.githubusercontent.com/psymbio/blasst/main/examples/blasst_vs_notch.png)

*BLASST next to two notch filters on simulated 32-channel EEG. In this
simulation the overall error of the narrow notch (0.25 µV) is close to that of
BLASST (0.21 µV); the difference is where it falls: the notch removes all
signal between 59 and 61 Hz, while BLASST leaves a small residual at 60 Hz and
the surrounding band intact. Made with
[`examples/plot_comparison.py`](https://github.com/psymbio/blasst/blob/main/examples/plot_comparison.py);
the panel layout follows Fig. 3 of Maruyama et al. (2026), who compared seven
line-noise methods on simulated and recorded EEG. The data shown here are
simulated and are not from that study.*

## Install

```bash
pip install blasst            # NumPy / SciPy only
pip install "blasst[mne]"     # also installs MNE-Python
```

Python 3.10 or newer.

## Use without MNE (NumPy arrays)

```python
import numpy as np
from blasst import blasst

# data: channels x samples, float; srate in Hz
clean, removed, report = blasst(data, srate, line_frequencies=60)
```

- `clean` has the same shape and dtype as `data`; `data` itself is not modified.
- `removed` is what was taken out (`data - clean`).
- `report` is a dict with the effective settings and, per channel and
  frequency, how many passes were accepted (`report["accepted_iterations"]`).
  Zero means no line component was found and the channel is returned unchanged.

Amplitude units do not matter (volts and microvolts give the same result).

### Common options

```python
# European mains, narrower search band
clean, removed, report = blasst(data, srate, line_frequencies=50, half_bandwidths=1)

# Fundamental and a harmonic, each with its own half-width
clean, removed, report = blasst(data, srate, line_frequencies=[60, 120], half_bandwidths=[2, 1.5])

# Only some channels (others are copied through unchanged)
clean, removed, report = blasst(data, srate, line_frequencies=60, channels=[0, 1, 2])
```

| Parameter | Default | Meaning |
|---|---|---|
| `line_frequencies` | `60` | Target frequency or list of frequencies, Hz. **Set `50` where mains is 50 Hz**; with the wrong value nothing is removed. |
| `half_bandwidths` | `2` | Search half-width in Hz around each target. `f ± 3 × half-width` must lie between 0 and Nyquist. |
| `scale_seconds` | `4` | Length scale of the Gabor atoms. |
| `resolution` | `2` | Atom placement density (integer ≥ 1). |
| `max_iterations` | `50` | Upper bound on passes per channel and frequency. |
| `channels` | all | Indices of channels to process. |
| `boundary_cuts` | none | Sample indices where the recording is discontinuous (see below). |
| `segment_seconds` | `inf` | Process long recordings in pieces to bound memory (see below). |
| `implementation` | `"optimized"` | `"legacy"` uses exact FFT lengths; same result to roundoff, slower. |
| `n_jobs` | all cores | Number of threads. |
| `show_progress` | `False` | Print a line per finished channel. |

### Recordings with gaps or joins

If the data was concatenated from several recordings, or stretches were cut
out, tell BLASST where, so that no atom is fitted across a jump. A cut `K`
splits the data into samples `[0, K)` and `[K, N)`:

```python
clean, removed, report = blasst(data, srate, line_frequencies=60, boundary_cuts=[45000, 121500])
```

EEGLAB stores boundaries as latencies of the form `K + 0.5` (1-based). Convert
them with:

```python
from blasst import boundary_cuts_from_latencies

cuts = boundary_cuts_from_latencies([45000.5, 121500.5], n_samples=data.shape[1])
clean, removed, report = blasst(data, srate, line_frequencies=60, boundary_cuts=cuts)
```

### Minimum length, and epoched data

Each continuous stretch must be at least `max(8 × scale_seconds, 10)` seconds
long (32 s with the defaults). Shorter stretches between cuts are left
unchanged and a `RuntimeWarning` says how many samples were skipped.

For that reason, **clean the continuous recording first and epoch afterwards**.
A 3-D input is accepted for long trials, as channels × samples × trials (note
that MNE stores epochs as epochs × channels × times).

### Long recordings

Memory use is roughly 1 kB per sample of one channel (about 0.5 GB for
10 minutes at 1000 Hz), independent of the number of channels. If that is too
much, process in overlapping pieces:

```python
clean, removed, report = blasst(data, srate, line_frequencies=60, segment_seconds=120)
```

Segmented results are close to, but not identical to, whole-record results.

`blasst` keeps some filter spectra between calls to speed up the next call
(at most 768 MB by default). `blasst.set_cache_limit(megabytes)` changes the
bound and `blasst.clear_cache()` releases everything.

## Use with MNE-Python

```python
import mne
from blasst import apply_to_mne_raw

raw = mne.io.read_raw_fif("sub-01_task-rest_raw.fif", preload=True)
raw, report = apply_to_mne_raw(raw, line_frequencies=60)
```

`apply_to_mne_raw` cleans the EEG channels of a preloaded `Raw` in place and
returns it with the report. Details:

- **Channels.** `picks` takes anything MNE accepts: `"eeg"` (default, bad
  channels included), `"data"`, `"meg"`, a list of names, or indices.
  `report["ch_names"]` lists what was processed.
- **Line frequency.** If you do not pass `line_frequencies` and
  `raw.info["line_freq"]` is set, that value is used. Otherwise the default
  is 60 Hz.
- **Discontinuities.** By default, cuts are taken from the recording's
  annotations: any description containing "boundary" (written by
  `mne.concatenate_raws` and by the EEGLAB reader) and `BAD_ACQ_SKIP`. Pass
  `boundary_cuts=[...]` to give them yourself, or `boundary_cuts=None` to
  ignore annotations. `report["boundary_cuts"]` shows what was used.
- **Copy.** `copy=True` leaves the input untouched and returns a cleaned copy.
- All other keyword arguments go to `blasst()`.

```python
# Keep the original, clean EEG at 50 Hz and its first harmonic
cleaned, report = apply_to_mne_raw(raw, copy=True, line_frequencies=[50, 100])

# MEG magnetometers and gradiometers
raw, report = apply_to_mne_raw(raw, picks="meg", line_frequencies=60)
```

Where it goes in a pipeline: on continuous data, before epoching. It works on
each channel separately, so it can run before or after re-referencing, and
before ICA.

If you prefer to stay in control of the arrays, the plain function works on
MNE data directly:

```python
from blasst import blasst

picks = mne.pick_types(raw.info, eeg=True)
clean, removed, report = blasst(raw.get_data(picks=picks), raw.info["sfreq"], line_frequencies=60)
raw[picks, :] = clean
```

## Check the result

Look at the spectrum before and after, and at how many passes were accepted:

```python
from scipy.signal import welch

f, p_before = welch(data, srate, nperseg=int(4 * srate))
f, p_after = welch(clean, srate, nperseg=int(4 * srate))
band = (f > 59) & (f < 61)
print("power at the line frequency, after / before:", p_after[:, band].sum(1) / p_before[:, band].sum(1))
print("accepted passes per channel:", report["accepted_iterations"].ravel())
```

With MNE, `raw.compute_psd(fmax=80).plot()` before and after does the same job.

For a picture, `examples/plot_demo.py` draws the figure at the top of this
page, on simulated data or on a recording of yours (needs matplotlib):

```bash
python examples/plot_demo.py                                   # simulated data -> examples/blasst_demo.png
python examples/plot_demo.py my_recording.fif --line 50 --channel Cz   # your data -> blasst_my_recording.png
```

`python examples/plot_comparison.py` redraws the comparison with notch filters.

## Things to know

- **In-band brain signals are treated like line noise.** A steady narrow-band
  response at the target frequency (for example a 60 Hz steady-state response)
  stands out above its neighbours exactly as mains noise does and will be
  largely removed. Do not use BLASST at a frequency you intend to analyse as a
  narrow-band response.
- **Nothing happens at the wrong frequency.** 50 Hz noise with
  `line_frequencies=60` returns the data unchanged, without an error. Check
  `report["accepted_iterations"]`.
- **Flat channels** and intervals shorter than the minimum length are
  returned unchanged.
- **Reproducibility.** Results are deterministic and independent of the
  number of threads. Across machines, NumPy/SciPy builds can differ in the
  last floating-point digits.

## Performance

Run time grows linearly with channels and roughly linearly with samples. On a
2-core machine, one accepted pass per channel:

| Recording | Time |
|---|---|
| 8 channels, 5 min at 250 Hz | 3 s |
| 4 channels, 5 min at 500 Hz | 3 s |
| 1 channel, 10 min at 1000 Hz | 4 s |

Strong line noise needs more passes and proportionally more time. More cores
help: every per-atom step runs in parallel threads.

## Relation to the MATLAB version

This is a port of BLASST Standalone v1.0.0, the EEGLAB plugin by Makoto
Miyakoshi. That plugin packages two implementations of Kenneth Ball's original
MATLAB code (2015, Apache-2.0; public sources: PREP / EEG-Clean-Tools and
VisLab/blasst): a PREP-derived legacy port and a performance-optimized one.
`implementation="legacy"` and `"optimized"` here correspond to those two.

The numerical steps follow the plugin's `+blasstcore`, `+blasstoptACH` and
`+blasstdispatch` packages, including MATLAB's rounding, `a:d:b` ranges and
`hist` bin edges. The package is tested against the original
single-file Python port (`tests/_reference_v1.py`): identical iteration counts
and outputs equal to within floating-point roundoff across 18 scenarios. A
test against output saved from MATLAB is included and runs when you provide
the file (see `tests/test_matlab_parity.py`).

## Citing

If you use this package, please cite the method:

> Ball, K. R., Hairston, W. D., Franaszczuk, P. J., & Robbins, K. A. (2017).
> BLASST: Band Limited Atomic Sampling With Spectral Tuning With Applications
> to Utility Line Noise Filtering. *IEEE Transactions on Biomedical
> Engineering*, 64(9), 2276–2287. https://doi.org/10.1109/TBME.2016.2632119

and the comparative evaluation, which is also the reference for BLASST
Standalone:

> Maruyama, Y., Yoshimura, N., Pedapati, E. V., Erickson, C. A., Ball, K. R.,
> Robbins, K. A., & Miyakoshi, M. (2026). Comparing line-noise removal
> algorithms for EEG data processing. *Cortex* (online November 7, 2026).
> https://doi.org/10.1016/j.cortex.2026.11.005

Maruyama et al. compared narrow and wide notch filtering, spectrum
interpolation, CleanLine, BLASST, ZapLine and ZapLine-plus on simulated EEG
and on resting-state EEG from 99 participants. BLASST was among the strongest
at removing line noise; no single method was best on every measure.

This Python package is a port of:

> Miyakoshi, M. *BLASST Standalone* v1.0.0 (EEGLAB plugin, MATLAB, Apache-2.0).
> Standalone integration and performance optimization of the original BLASST
> code by Kenneth R. Ball (2015).

## License

Apache-2.0. Adapted from Kenneth R. Ball's 2015 BLASST toolbox; see `NOTICE`.
