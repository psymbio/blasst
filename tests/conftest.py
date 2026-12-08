import numpy as np
import pytest


def make_eeg(n_chan=2, seconds=60.0, srate=250.0, line=60.0, seed=0, harmonics=(1,),
             line_amp=5.0, drift=True):
    """EEG-like 1/f background plus amplitude- and frequency-drifting line noise.

    Returns (noisy, background), both channels x samples.
    """
    rng = np.random.default_rng(seed)
    n = int(round(seconds * srate))
    t = np.arange(n) / srate
    white = rng.standard_normal((n_chan, n))
    F = np.fft.rfft(white, axis=1)
    f = np.fft.rfftfreq(n, 1 / srate)
    F[:, 1:] /= np.sqrt(f[1:])
    F[:, 0] = 0
    bg = np.fft.irfft(F, n, axis=1)
    bg *= 10.0 / bg.std(axis=1, keepdims=True)
    bg += 4.0 * np.sin(2 * np.pi * 10 * t) * (np.sin(2 * np.pi * 0.05 * t) > 0)
    x = bg.copy()
    for c in range(n_chan):
        for h in harmonics:
            amp = line_amp / h * (1 + 0.5 * np.sin(2 * np.pi * 0.03 * t + c))
            if drift:
                fdev = 0.05 * np.cumsum(rng.standard_normal(n)) / np.sqrt(n)
                phase = 2 * np.pi * np.cumsum(h * line + fdev) / srate
            else:
                phase = 2 * np.pi * h * line * t
            x[c] += amp * np.sin(phase + rng.uniform(0, 2 * np.pi))
    return x, bg


@pytest.fixture(scope="session")
def eeg():
    return make_eeg
