"""Plot BLASST before and after.

Simulated data (the true signal is known, so the result can be judged):

    python examples/plot_demo.py

writes ``examples/blasst_demo.png``, the figure shown in the README.

Your own recording (any file MNE can read; needs ``pip install mne``):

    python examples/plot_demo.py my_recording.fif --line 50 --channel Cz

writes ``blasst_<file name>.png`` in the current folder.

Needs matplotlib (``pip install matplotlib``). Add ``--show`` to open a window.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.signal import welch

from blasst import blasst

BEFORE, AFTER, TRUTH = "#257de0", "#f47230", "#9a9a9a"
INK, INK_2, GRID = "#191919", "#666666", "#e9e9e9"


def simulate(seconds=180.0, srate=500.0, line=60.0, seed=11):
    """EEG-like signal (1/f background and alpha bursts) plus drifting line noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * srate)
    t = np.arange(n) / srate
    f = np.fft.rfftfreq(n, 1 / srate)
    spec = np.fft.rfft(rng.standard_normal(n))
    shape = np.zeros_like(f)
    shape[f >= 0.5] = f[f >= 0.5] ** -0.9
    truth = np.fft.irfft(spec * shape, n)
    truth *= 8.0 / truth.std()
    alpha_env = 6.0 * np.clip(np.sin(2 * np.pi * 0.11 * t) + 0.4, 0, None)
    truth += alpha_env * np.sin(2 * np.pi * 10.2 * t + 0.8 * np.sin(2 * np.pi * 0.3 * t))
    amp = 14.0 * (1 + 0.5 * np.sin(2 * np.pi * 0.03 * t))
    drift = 0.05 * np.cumsum(rng.standard_normal(n)) / np.sqrt(n)
    noise = amp * np.sin(2 * np.pi * np.cumsum(line + drift) / srate)
    return truth + noise, truth, srate


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cfcfcf")
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, length=0, labelsize=9, pad=5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="recording to clean (default: simulated data)")
    ap.add_argument("--line", type=float, default=60.0, help="line frequency in Hz (default 60)")
    ap.add_argument("--channel", help="channel name to plot (default: first EEG channel)")
    ap.add_argument("--out", help="output PNG path")
    ap.add_argument("--show", action="store_true", help="open a window with the figure")
    args = ap.parse_args()

    truth = None
    if args.file:
        import mne

        raw = mne.io.read_raw(args.file, preload=True, verbose="error")
        name = args.channel or raw.copy().pick("eeg").ch_names[0]
        before = raw.get_data(picks=[name])[0] * 1e6  # volts -> microvolts
        srate = raw.info["sfreq"]
        source = f"{Path(args.file).name}, channel {name}"
        out = Path(args.out or f"blasst_{Path(args.file).stem}.png")
    else:
        before, truth, srate = simulate(line=args.line)
        source = "Simulated EEG with drifting line noise"
        out = Path(args.out or Path(__file__).with_name("blasst_demo.png"))

    clean, _, report = blasst(before[None, :], srate, line_frequencies=args.line)
    after = clean[0]
    passes = int(report["accepted_iterations"].sum())

    nper = int(4 * srate)
    f, p_before = welch(before, srate, nperseg=nper)
    _, p_after = welch(after, srate, nperseg=nper)
    band = (f >= args.line - 0.5) & (f <= args.line + 0.5)
    drop_db = 10 * np.log10(p_before[band].sum() / p_after[band].sum())

    fig = plt.figure(figsize=(10, 6.4), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], left=0.075, right=0.965,
                            top=0.765, bottom=0.095, wspace=0.09, hspace=0.52)
    ax_b = fig.add_subplot(grid[0, 0])
    ax_a = fig.add_subplot(grid[0, 1], sharex=ax_b, sharey=ax_b)
    ax_psd = fig.add_subplot(grid[1, :])

    # --- one second of signal from the middle of the recording
    i0 = before.size // 2
    sl = slice(i0, i0 + int(srate))
    t = np.arange(sl.stop - sl.start) / srate
    for ax, y, color, label in ((ax_b, before, BEFORE, "Before"), (ax_a, after, AFTER, "After BLASST")):
        if truth is not None:
            ax.plot(t, truth[sl], color=TRUTH, lw=2.6, solid_capstyle="round")
        ax.plot(t, y[sl], color=color, lw=1.3, solid_joinstyle="round")
        ax.set_title(label, loc="left", color=INK, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Time (s)", color=INK_2, fontsize=9)
        ax.set_xlim(0, 1)
        style(ax)
    ax_b.set_ylabel("Amplitude (µV)", color=INK_2, fontsize=9)
    ax_a.tick_params(labelleft=False)

    # --- power spectrum
    fmax = min(100.0, srate / 2 - 5, args.line + 45)
    view = (f >= 1) & (f <= fmax)
    if truth is not None:
        _, p_truth = welch(truth, srate, nperseg=nper)
        ax_psd.semilogy(f[view], p_truth[view], color=TRUTH, lw=2.6)
    ax_psd.semilogy(f[view], p_before[view], color=BEFORE, lw=1.5)
    ax_psd.semilogy(f[view], p_after[view], color=AFTER, lw=1.5)
    peak = p_before[band].max()
    ax_psd.annotate(f"{args.line:g} Hz line noise", (args.line, peak),
                    xytext=(args.line + 3.5, peak), color=INK, fontsize=9, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8, shrinkA=3, shrinkB=2))
    ax_psd.set_xlim(1, fmax)
    ax_psd.set_xlabel("Frequency (Hz)", color=INK_2, fontsize=9)
    ax_psd.set_ylabel("Power (µV²/Hz)", color=INK_2, fontsize=9)
    ax_psd.set_title("Power spectrum", loc="left", color=INK, fontsize=10.5, fontweight="bold", pad=8)
    lo = np.floor(np.log10(min(p_before[view].min(), p_after[view].min())))
    hi = np.ceil(np.log10(peak * 1.5))
    ax_psd.set_ylim(0.5 * min(p_before[view].min(), p_after[view].min()), 10 ** hi)
    ax_psd.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(lo, hi + 1)))
    ax_psd.yaxis.set_minor_locator(NullLocator())
    ax_psd.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    style(ax_psd)

    # --- heading and one legend for the whole figure
    headline = f"BLASST lowered power at {args.line:g} Hz by {drop_db:.0f} dB"
    detail = f"{source}. {before.size / srate:.0f} s at {srate:g} Hz, {passes} accepted pass{'es' if passes != 1 else ''}."
    if truth is not None:
        err_before = np.sqrt(np.mean((before - truth) ** 2))
        err_after = np.sqrt(np.mean((after - truth) ** 2))
        headline += " and left the rest of the signal in place"
        detail += f" Error against the true signal: {err_before:.1f} µV before, {err_after:.1f} µV after."
    fig.text(0.075, 0.945, headline, color=INK, fontsize=14, fontweight="bold", va="center")
    fig.text(0.075, 0.9, detail, color=INK_2, fontsize=9.5, va="center")
    keys = [Line2D([], [], color=BEFORE, lw=2, label="Before"),
            Line2D([], [], color=AFTER, lw=2, label="After BLASST")]
    if truth is not None:
        keys.insert(0, Line2D([], [], color=TRUTH, lw=3, label="True signal (no line noise)"))
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.066, 0.882), ncol=len(keys),
               frameon=False, fontsize=9.5, labelcolor=INK, handlelength=1.6, columnspacing=1.8)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"{headline}\nSaved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
