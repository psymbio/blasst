"""Compare BLASST with notch filters on simulated multichannel EEG.

    python examples/plot_comparison.py

writes ``examples/blasst_vs_notch.png``, the comparison figure in the README.

The panel layout (spectra around the line frequency, one grey line per
channel, black line for the average) follows Fig. 3 of Maruyama et al. (2026),
Cortex, doi:10.1016/j.cortex.2026.11.005. The data here are simulated and the
notch filters are this script's own; nothing is taken from that study.

Needs matplotlib (``pip install matplotlib``). Add ``--show`` to open a window.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.signal import filtfilt, firwin, welch

from blasst import blasst

CHANNEL, MEAN, TRUE = "#b4b4b4", "#191919", "#257de0"
INK, INK_2, GRID = "#191919", "#666666", "#e9e9e9"


def simulate(n_chan=32, seconds=180.0, srate=250.0, line=60.0, seed=3):
    """1/f background at a different level per channel, plus mains noise whose
    frequency wanders (shared by all channels) and whose amplitude differs
    between channels and fluctuates over time."""
    rng = np.random.default_rng(seed)
    n = int(seconds * srate)
    t = np.arange(n) / srate
    f = np.fft.rfftfreq(n, 1 / srate)
    shape = np.zeros_like(f)
    shape[f >= 0.5] = f[f >= 0.5] ** -0.9
    truth = np.fft.irfft(np.fft.rfft(rng.standard_normal((n_chan, n)), axis=1) * shape, n, axis=1)
    truth *= (8.0 * rng.lognormal(0, 0.45, n_chan) / truth.std(axis=1))[:, None]

    wander = np.cumsum(rng.standard_normal(n))
    wander -= np.linspace(wander[0], wander[-1], n)
    wander *= 0.15 / np.abs(wander).max()                      # at most +-0.15 Hz
    phase = 2 * np.pi * np.cumsum(line + wander) / srate
    level = 4.0 * rng.lognormal(0, 1.1, n_chan)                 # a few channels are much worse
    noise = np.empty_like(truth)
    for c in range(n_chan):
        swell = 1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.01, 0.05) * t + rng.uniform(0, 6.28))
        noise[c] = level[c] * swell * np.sin(phase + rng.uniform(0, 6.28))
    return truth + noise, truth, srate


def notch(data, srate, low, high, transition=1.0):
    """Zero-phase FIR band-stop between ``low`` and ``high`` Hz."""
    taps = int(3.3 * srate / transition) | 1
    return filtfilt(firwin(taps, [low, high], pass_zero="bandstop", fs=srate), [1.0], data, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--line", type=float, default=60.0, help="line frequency in Hz (default 60)")
    ap.add_argument("--out", help="output PNG path")
    ap.add_argument("--show", action="store_true", help="open a window with the figure")
    args = ap.parse_args()
    line = args.line

    before, truth, srate = simulate(line=line)
    cleaned, _, _ = blasst(before, srate, line_frequencies=line)
    panels = [
        ("Original signal", before),
        (f"Notch, narrow ({line - 1:g}–{line + 1:g} Hz)", notch(before, srate, line - 1, line + 1)),
        (f"Notch, wide ({line - 5:g}–{line + 5:g} Hz)", notch(before, srate, line - 5, line + 5)),
        ("BLASST", cleaned),
    ]

    def spectrum(x):
        f, p = welch(x, srate, nperseg=int(8 * srate), axis=1)
        keep = (f >= line - 10) & (f <= line + 10)
        return f[keep], 10 * np.log10(p[:, keep])

    f, true_db = spectrum(truth)
    edge = int(10 * srate)  # leave filter edge effects out of the error
    floor = true_db.min() - 6

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.9), sharex=True, sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.70, bottom=0.125, wspace=0.13)
    errors = {}
    for ax, (label, x) in zip(axes, panels):
        _, db = spectrum(x)
        ax.plot(f, np.maximum(db, floor - 20).T, color=CHANNEL, lw=0.7)
        ax.plot(f, true_db.mean(axis=0), color=TRUE, lw=3.2, solid_capstyle="round")
        ax.plot(f, np.maximum(db.mean(axis=0), floor - 20), color=MEAN, lw=1.5)
        errors[label] = np.sqrt(np.mean((x - truth)[:, edge:-edge] ** 2))
        ax.set_title(label, loc="left", color=INK, fontsize=10.5, fontweight="bold", pad=22)
        ax.text(0, 1.035, f"Error against true signal: {errors[label]:.2f} µV", transform=ax.transAxes,
                color=INK_2, fontsize=9, va="bottom")
        ax.set_xlabel("Frequency (Hz)", color=INK_2, fontsize=9)
        ax.set_facecolor("white")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cfcfcf")
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, length=0, labelsize=9, pad=5)
    axes[0].set_ylabel("Power (dB re 1 µV²/Hz)", color=INK_2, fontsize=9)
    axes[0].set_xlim(line - 10, line + 10)
    axes[0].set_ylim(floor, None)

    names = list(errors)
    headline = (f"BLASST took out the {line:g} Hz peak and kept the spectrum around it; "
                f"the notch filters cut a gap")
    detail = (f"Simulated EEG, {before.shape[0]} channels, {before.shape[1] / srate:.0f} s at {srate:g} Hz, "
              f"line noise wandering in frequency and amplitude. Error is RMS over all channels: "
              f"{errors[names[0]]:.1f} µV before cleaning.")
    fig.text(0.065, 0.945, headline, color=INK, fontsize=13, fontweight="bold", va="center")
    fig.text(0.065, 0.893, detail, color=INK_2, fontsize=9.5, va="center")
    keys = [Line2D([], [], color=CHANNEL, lw=1.2, label="Each channel"),
            Line2D([], [], color=MEAN, lw=1.8, label="Average of channels"),
            Line2D([], [], color=TRUE, lw=3.2, label="Average of the true signal (no line noise)")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.057, 0.872), ncol=3, frameon=False,
               fontsize=9.5, labelcolor=INK, handlelength=1.6, columnspacing=1.8)

    out = Path(args.out or Path(__file__).with_name("blasst_vs_notch.png"))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    for name in names:
        print(f"{name:32s} error against true signal {errors[name]:.3f} µV")
    print(f"Saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
