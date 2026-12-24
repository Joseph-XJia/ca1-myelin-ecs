# -*- coding: utf-8 -*-
"""
spike_lfp_metrics.py
====================
Shared, publication-grade spike / LFP / spike-LFP analysis used by Section_5 and
Section_6. Pure numpy/scipy/matplotlib -- NO NEURON dependency, so it can be
imported from either large simulation script (or run offline on saved traces).

Implements 10 metrics:
  Spike train
    1. Firing-rate distribution (per cell + population, by cell type)
    2. ISI distribution + coefficient of variation (CV)
    3. Fano factor (spike-count variability across time windows)
    4. Spike autocorrelogram
  LFP
    5. Welch PSD + band power (delta/theta/beta/gamma)
    6. Time-frequency Morlet CWT (0.5–300 Hz)
  Spike-LFP coupling
    7. Spike-triggered average (STA) of LFP
    8. Spike-field coherence (SFC, Fries-style: |PSD(STA)| / mean PSD(segments))
    9. Phase locking: PLV + PPC (unbiased) + preferred-phase rose (theta & gamma)
   10. Phase-amplitude coupling (PAC, Tort modulation index; theta phase x gamma amp)

The single public entry point is `run_full_spike_lfp_analysis(...)`. For
Section_6 it can also produce a per-phase (CSDS initial/degradation/minimum/
recovery/final) summary relating each metric to demyelination.

Spike inputs are spike-time arrays in milliseconds; the caller (Section_5/6) is
responsible for detecting spikes (e.g. axon distal 0 mV "true AP" for pyramidal,
soma -20 mV for interneuron) so this module stays simulation-agnostic.
"""

from __future__ import annotations

import os
import json
import logging

import numpy as np

import matplotlib
try:
    matplotlib.use("Agg")
except Exception:
    pass
import matplotlib.pyplot as plt

from scipy.signal import welch, butter, sosfiltfilt, hilbert, fftconvolve

try:
    import psutil as _psutil_dbg
except Exception:
    _psutil_dbg = None


def _memdbg(tag: str):
    if _psutil_dbg is None:
        return
    try:
        rss_gb = _psutil_dbg.Process().memory_info().rss / (1024 ** 3)
        print(f"    [memdbg] {tag}: RSS={rss_gb:.2f}GB", flush=True)
    except Exception:
        pass


def morlet2(M, s, w=5.0):
    x = np.arange(0, M) - (M - 1.0) / 2
    x = x / s
    wavelet = np.exp(1j * w * x) * np.exp(-0.5 * x ** 2) * np.pi ** (-0.25)
    return np.sqrt(1.0 / s) * wavelet
from scipy.io import savemat


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 12.0),
    "beta": (12.0, 30.0),
    "gamma": (30.0, 80.0),
}
PAC_PHASE_BAND = ("theta", (4.0, 12.0))
PAC_AMP_BAND = ("gamma", (30.0, 80.0))
PLV_BANDS = ("theta", "gamma")

logger = logging.getLogger("spike_lfp_metrics")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _fs_from_t(t_ms):
    t_ms = np.asarray(t_ms, dtype=float)
    if t_ms.size < 2:
        raise ValueError("time vector too short to infer sampling rate")
    dt_ms = float(np.median(np.diff(t_ms)))
    if dt_ms <= 0:
        raise ValueError("non-positive dt inferred from time vector")
    fs = 1000.0 / dt_ms
    # For a 0.025 ms clock, floating-point subtraction can give just under
    # 40000 Hz and put bins at 4/12/30 Hz into the preceding half-open band.
    return float(round(fs)) if np.isclose(fs, round(fs), rtol=1e-10, atol=0) else fs


def _as_1d_lfp(lfp, channel=0):
    lfp = np.asarray(lfp, dtype=float)
    if lfp.ndim == 1:
        return lfp
    # accept (n_ch, T) or (T, n_ch); assume the longer axis is time
    if lfp.shape[0] <= lfp.shape[1]:
        return lfp[min(channel, lfp.shape[0] - 1), :]
    return lfp[:, min(channel, lfp.shape[1] - 1)]


def _pool_spikes(spike_list):
    if not spike_list:
        return np.array([], dtype=float)
    arrs = [np.asarray(a, dtype=float).ravel() for a in spike_list if a is not None and len(a) > 0]
    if not arrs:
        return np.array([], dtype=float)
    return np.sort(np.concatenate(arrs))


def _restrict(spike_list, t0, t1):
    out = []
    for a in spike_list:
        a = np.asarray(a, dtype=float).ravel()
        out.append(a[(a >= t0) & (a < t1)])
    return out


def _bandpass(x, lo, hi, fs, order=3):
    # The polynomial form of the 4–12 Hz filter has an unstable pole at
    # fs=40 kHz in double precision. Keep the same order, edges and zero phase.
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, np.asarray(x, dtype=float))
    if not np.isfinite(y).all():
        raise FloatingPointError(f"Non-finite signal after {lo}–{hi} Hz filtering at {fs} Hz")
    return y


LFP_ARTIFACT_LOWPASS_HZ = 400.0


def _lowpass(x, cutoff, fs, order=4):
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    y = sosfiltfilt(sos, np.asarray(x, dtype=float))
    if not np.isfinite(y).all():
        raise FloatingPointError(f"Non-finite signal after {cutoff} Hz low-pass filtering")
    # filtfilt's internal final un-reversal step can return a negative-stride
    # view; torch.from_numpy (used by the GPU Morlet path) rejects that, so
    # force a contiguous copy here rather than let every downstream caller
    # silently fall back to the slower CPU path.
    return np.ascontiguousarray(y)


def _save_fig(fig, base_noext, save_fig_cb=None):
    """Save figure as PNG (+ SVG). Returns png path."""
    if save_fig_cb is not None:
        try:
            save_fig_cb(fig, base_noext)
            plt.close(fig)
            return base_noext + ".png"
        except Exception as e:  # fall back to direct save
            logger.warning("save_fig_cb failed (%s); falling back to direct savefig", e)
    os.makedirs(os.path.dirname(base_noext), exist_ok=True)
    png = base_noext + ".png"
    try:
        fig.savefig(png, dpi=150, bbox_inches="tight")
        fig.savefig(base_noext + ".svg", bbox_inches="tight")
    finally:
        plt.close(fig)
    return png


def _safe_legend(ax, **kw):
    """Call legend only if there are labeled artists (avoids matplotlib warnings)."""
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(**kw)


def _nperseg_for(n, fs, target_s=1.0, cap=8192):
    """Segment length for Welch/spectrogram.

    BUGFIX (2026-07-15): the old code did min(cap, ...), so for fs=40000 Hz the
    hardcoded cap=8192 silently overrode the intended target_s=1.0 window
    (which needs nperseg=40000 for 1 Hz resolution), giving nperseg=8192 ->
    ~4.88 Hz resolution. That coarse resolution merges the entire delta band
    (1-4 Hz) into the DC bin, so metric_psd's `(f >= lo) & (f < hi)` mask never
    matches any bin and delta band_power comes out as exactly 0.0 for every
    run - not a real absence of delta power, just a frequency-resolution
    artifact. Fix: never let `cap` cut below the resolution implied by
    target_s; only `n` (available samples) can shrink nperseg below that.
    """
    ideal = max(1, round(fs * target_s))
    return min(n, ideal)


def _circ_mean(phases):
    return np.angle(np.mean(np.exp(1j * phases)))


def _plv(phases):
    if phases.size == 0:
        return np.nan
    return float(np.abs(np.mean(np.exp(1j * phases))))


def _ppc(phases):
    """Unbiased pairwise phase consistency (Vinck et al. 2010)."""
    n = phases.size
    if n < 2:
        return np.nan
    s = np.sum(np.exp(1j * phases))
    return float((np.abs(s) ** 2 - n) / (n * (n - 1)))


# ---------------------------------------------------------------------------
# 1. Firing rate
# ---------------------------------------------------------------------------
def metric_firing_rate(spikes_by_type, duration_ms):
    dur_s = duration_ms / 1000.0
    out = {}
    for ctype, slist in spikes_by_type.items():
        fr = np.array([len(np.asarray(a)) / dur_s for a in slist], dtype=float) if slist else np.array([])
        out[ctype] = fr
    return out


def augment_firing_rate_summary(firing_rate_summary, n_spikes, duration_ms):
    """Add population + all_neurons entries for JSON/MATLAB post-processing."""
    dur_s = max(1e-12, float(duration_ms) / 1000.0)
    total_spk = int(sum(int(v) for v in n_spikes.values()))
    firing_rate_summary["population"] = {
        "total_spike_rate_hz": float(total_spk / dur_s),
        "total_spikes": total_spk,
        "duration_s": dur_s,
    }
    weighted = 0.0
    n_total = 0
    for ctype in ("pyramidal", "interneuron"):
        block = firing_rate_summary.get(ctype)
        if not isinstance(block, dict):
            continue
        n = int(block.get("n", 0))
        if n <= 0:
            continue
        weighted += float(block["mean"]) * n
        n_total += n
    if n_total > 0:
        firing_rate_summary["all_neurons"] = {
            "mean": float(weighted / n_total),
            "n": int(n_total),
            "note": "cell-count-weighted mean of per-type mean FR (pyramidal+interneuron)",
        }
    return firing_rate_summary


def plot_firing_rate(fr_by_type, base_noext, save_fig_cb=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"pyramidal": "#c0392b", "interneuron": "#2980b9"}
    summary = {}
    for ctype, fr in fr_by_type.items():
        if fr.size == 0:
            continue
        ax.hist(fr, bins=20, alpha=0.55, label=f"{ctype} (mean={np.mean(fr):.2f} Hz)",
                color=colors.get(ctype, None))
        summary[ctype] = {"mean": float(np.mean(fr)), "std": float(np.std(fr)),
                          "median": float(np.median(fr)), "n": int(fr.size)}
    ax.set_xlabel("Firing rate (Hz)")
    ax.set_ylabel("# cells")
    ax.set_title("Firing-rate distribution")
    _safe_legend(ax)
    png = _save_fig(fig, base_noext, save_fig_cb)
    return summary, png


# ---------------------------------------------------------------------------
# 2. ISI + CV
# ---------------------------------------------------------------------------
ISI_REFRACTORY_MS_DEFAULT = 2.0


def metric_isi_cv(spikes_by_type, min_spikes=3, refractory_ms=ISI_REFRACTORY_MS_DEFAULT):
    out = {}
    for ctype, slist in spikes_by_type.items():
        isis = []
        cvs = []
        for a in slist:
            a = np.sort(np.asarray(a, dtype=float))
            if a.size >= 2:
                d = np.diff(a)
                isis.append(d)
                if a.size >= min_spikes and np.mean(d) > 0:
                    cvs.append(np.std(d) / np.mean(d))
        isi_ms = np.concatenate(isis) if isis else np.array([])
        n_total = int(isi_ms.size)
        n_viol = int(np.sum(isi_ms < refractory_ms)) if n_total else 0
        contamination_frac = float(n_viol) / n_total if n_total else float("nan")
        out[ctype] = {
            "isi_ms": isi_ms,
            "cv": np.array(cvs, dtype=float),
            "refractory_ms": float(refractory_ms),
            "n_isi_total": n_total,
            "n_isi_violation": n_viol,
            "contamination_frac": contamination_frac,
        }
    return out


def plot_isi_cv(isi_cv, base_noext, save_fig_cb=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"pyramidal": "#c0392b", "interneuron": "#2980b9"}
    summary = {}
    n_ctypes_with_isi = sum(1 for d in isi_cv.values() if d["isi_ms"].size)
    _annot_i = 0
    refractory_ms = None
    for ctype, d in isi_cv.items():
        isi = d["isi_ms"]
        cv = d["cv"]
        refractory_ms = d.get("refractory_ms", ISI_REFRACTORY_MS_DEFAULT)
        if isi.size:
            isi_plot = isi[(isi > 0) & (isi < np.percentile(isi, 99))]
            if isi_plot.size:
                # BUGFIX (2026-07-15): linear bins/axis compress the long right
                # tail into a handful of bins and hide the log-normal-like
                # shape typical of cortical ISI distributions. Use log-spaced
                # bins + log x-axis instead (still density-normalized).
                lo, hi = isi_plot.min(), isi_plot.max()
                bins = np.logspace(np.log10(lo), np.log10(hi), 40) if hi > lo else 40
                axes[0].hist(isi_plot, bins=bins, alpha=0.55, density=True,
                             label=ctype, color=colors.get(ctype, None))
                color = colors.get(ctype, "black")
                cont_frac = d.get("contamination_frac", float("nan"))
                if np.isfinite(cont_frac):
                    axes[0].axvspan(lo, refractory_ms, color="red", alpha=0.15, zorder=0)
                    axes[0].text(
                        0.97, 0.94 - 0.10 * _annot_i,
                        f"{ctype}: {cont_frac * 100:.1f}% < {refractory_ms:.0f}ms",
                        transform=axes[0].transAxes, ha="right", va="top",
                        fontsize=8, fontweight="bold", color=color,
                    )
                    _annot_i += 1
        if cv.size:
            axes[1].hist(cv, bins=20, alpha=0.55, label=f"{ctype} (med={np.median(cv):.2f})",
                         color=colors.get(ctype, None))
        summary[ctype] = {
            "isi_mean_ms": float(np.mean(isi)) if isi.size else float("nan"),
            "cv_mean": float(np.mean(cv)) if cv.size else float("nan"),
            "cv_median": float(np.median(cv)) if cv.size else float("nan"),
            "refractory_ms": float(refractory_ms) if refractory_ms is not None else float("nan"),
            "contamination_frac": float(d.get("contamination_frac", float("nan"))),
            "n_isi_violation": int(d.get("n_isi_violation", 0)),
            "n_isi_total": int(d.get("n_isi_total", 0)),
        }
    axes[0].set_xscale("log")
    axes[0].set_xlabel("ISI (ms, log scale)"); axes[0].set_ylabel("density"); axes[0].set_title("ISI distribution"); _safe_legend(axes[0])
    axes[1].set_xlabel("CV (ISI)"); axes[1].set_ylabel("# cells"); axes[1].set_title("ISI coefficient of variation"); _safe_legend(axes[1])
    png = _save_fig(fig, base_noext, save_fig_cb)
    return summary, png


# ---------------------------------------------------------------------------
# 3. Fano factor
# ---------------------------------------------------------------------------
def metric_fano(spikes_by_type, t0, t1, window_ms=100.0):
    edges = np.arange(t0, t1 + window_ms, window_ms)
    out = {}
    for ctype, slist in spikes_by_type.items():
        ffs = []
        for a in slist:
            a = np.asarray(a, dtype=float)
            if a.size < 2:
                continue
            counts, _ = np.histogram(a, bins=edges)
            m = np.mean(counts)
            if m > 0:
                ffs.append(np.var(counts) / m)
        # population Fano: pooled count across all cells per window
        pooled = _pool_spikes(slist)
        pop_ff = float("nan")
        if pooled.size >= 2:
            counts, _ = np.histogram(pooled, bins=edges)
            if np.mean(counts) > 0:
                pop_ff = float(np.var(counts) / np.mean(counts))
        out[ctype] = {"per_cell": np.array(ffs, dtype=float), "population": pop_ff}
    return out


def plot_fano(fano, base_noext, save_fig_cb=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"pyramidal": "#c0392b", "interneuron": "#2980b9"}
    summary = {}
    for ctype, d in fano.items():
        pc = d["per_cell"]
        if pc.size:
            ax.hist(pc, bins=20, alpha=0.55,
                    label=f"{ctype} (med={np.median(pc):.2f}, pop={d['population']:.2f})",
                    color=colors.get(ctype, None))
        summary[ctype] = {"per_cell_median": float(np.median(pc)) if pc.size else float("nan"),
                          "population": d["population"]}
    ax.axvline(1.0, color="k", ls="--", lw=1, label="Poisson (FF=1)")
    ax.set_xlabel("Fano factor"); ax.set_ylabel("# cells")
    ax.set_title(f"Spike-count Fano factor")
    _safe_legend(ax)
    png = _save_fig(fig, base_noext, save_fig_cb)
    return summary, png


# ---------------------------------------------------------------------------
# 4. Autocorrelogram
# ---------------------------------------------------------------------------

MAX_SPIKES_PER_CELL_FOR_ACG = 4000


def metric_autocorrelogram(spikes_by_type, max_lag_ms=100.0, bin_ms=2.0):
    edges = np.arange(-max_lag_ms, max_lag_ms + bin_ms, bin_ms)
    centers = 0.5 * (edges[:-1] + edges[1:])
    out = {"lag_ms": centers}
    for ctype, slist in spikes_by_type.items():
        acc = np.zeros(centers.size, dtype=float)
        for a in slist:
            a = np.sort(np.asarray(a, dtype=float))
            if a.size < 2:
                continue
            if a.size > MAX_SPIKES_PER_CELL_FOR_ACG:
                a = _cap_spikes_for_segments(a, max_n=MAX_SPIKES_PER_CELL_FOR_ACG, seed=1)
                a = np.sort(a)
            n = a.size
            lo_idx = np.searchsorted(a, a - max_lag_ms, side="left")
            hi_idx = np.searchsorted(a, a + max_lag_ms, side="right")
            diffs = []
            for i in range(n):
                j0, j1 = lo_idx[i], hi_idx[i]
                if j1 - j0 <= 1:
                    continue
                d = a[j0:j1] - a[i]
                diffs.append(d)
            if diffs:
                d_all = np.concatenate(diffs)
                d_all = d_all[np.abs(d_all) > 1e-9]  # drop zero-lag self
                if d_all.size:
                    h, _ = np.histogram(d_all, bins=edges)
                    acc += h
        out[ctype] = acc
    return out


def plot_autocorrelogram(acg, base_noext, save_fig_cb=None):
    lag = acg["lag_ms"]
    types = [k for k in acg if k != "lag_ms"]
    fig, axes = plt.subplots(1, max(1, len(types)), figsize=(5.5 * max(1, len(types)), 4), squeeze=False)
    colors = {"pyramidal": "#c0392b", "interneuron": "#2980b9"}
    for j, ctype in enumerate(types):
        ax = axes[0][j]
        ax.bar(lag, acg[ctype], width=(lag[1] - lag[0]) if lag.size > 1 else 2.0,
               color=colors.get(ctype, "#555"))
        ax.set_xlabel("lag (ms)"); ax.set_ylabel("coincidences")
        ax.set_title(f"Autocorrelogram: {ctype}")
    png = _save_fig(fig, base_noext, save_fig_cb)
    return {"types": types}, png


# ---------------------------------------------------------------------------
# 5. PSD + band power
# ---------------------------------------------------------------------------
def metric_psd(lfp1d, fs, bands=None, fmax=120.0, target_s=1.0):
    """BUGFIX (2026-07-30): trapz needs >=2 frequency bins inside a band to
    return a nonzero area. With target_s=0.5s (2 Hz resolution, used for S5/S6
    to smooth the PSD curve) the narrow delta band (0.5-4 Hz) only ever
    contains a single Welch bin (2 Hz) -> np.trapz(pxx[m], f[m]) on a
    length-1 array is *always* 0.0, even though pxx at that bin is clearly
    nonzero. This silently zeroed out delta power in every P_psd_band_power
    panel. Fix: band power from a discretized PSD is a Riemann sum
    sum(pxx_i) * df (df = uniform Welch bin spacing), not a trapezoidal
    integral over bin *centers* - this is correct for any bin count (1, 2, ...)
    and matches trapz in the many-bin limit anyway.
    """
    bands = bands or DEFAULT_BANDS
    nperseg = _nperseg_for(lfp1d.size, fs, target_s=target_s)
    f, pxx = welch(lfp1d, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    sel = f <= fmax
    df = float(f[1] - f[0]) if f.size > 1 else 0.0
    band_power = {}
    for name, (lo, hi) in bands.items():
        m = (f >= lo) & (f < hi)
        band_power[name] = float(np.sum(pxx[m]) * df) if np.any(m) else 0.0
    return {"f": f[sel], "pxx": pxx[sel], "band_power": band_power}


def metric_psd_multitaper(lfp1d, fs, bands=None, fmax=120.0, nw=8.0, k=None):
    from scipy.signal.windows import dpss as _dpss

    bands = bands or DEFAULT_BANDS
    x = np.asarray(lfp1d, dtype=float)
    x = x - x.mean()
    n = x.size
    k = int(2 * nw - 1) if k is None else int(k)
    tapers, eigvals = _dpss(n, nw, Kmax=k, return_ratios=True)
    w = eigvals / eigvals.sum()

    f = np.fft.rfftfreq(n, d=1.0 / fs)
    pxx = np.zeros(f.size, dtype=float)
    for wi, taper in zip(w, tapers):
        pxx += wi * np.abs(np.fft.rfft(x * taper)) ** 2
    pxx /= fs
    if f.size > 2:
        pxx[1:-1] *= 2.0

    df = float(f[1] - f[0]) if f.size > 1 else 0.0
    band_power = {}
    for name, (lo, hi) in bands.items():
        m = (f >= lo) & (f < hi)
        band_power[name] = float(np.sum(pxx[m]) * df) if np.any(m) else 0.0
    sel = f <= fmax
    return {"f": f[sel], "pxx": pxx[sel], "band_power": band_power,
            "nw": float(nw), "k": k, "resolution_hz": 2.0 * nw * fs / n}


def plot_psd(psd, base_noext, save_fig_cb=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    f, pxx = psd["f"], psd["pxx"]
    pos = (f > 0) & (pxx > 0)
    axes[0].loglog(f[pos], pxx[pos], color="#34495e")
    axes[0].set_xlabel("Frequency (Hz)"); axes[0].set_ylabel("PSD (uV^2/Hz)")
    axes[0].set_title("LFP power spectrum (Welch)")
    axes[0].grid(True, which="both", alpha=0.3)
    bp = psd["band_power"]
    axes[1].bar(list(bp.keys()), list(bp.values()),
                color=["#7f8c8d", "#27ae60", "#f39c12", "#8e44ad"][:len(bp)])
    axes[1].set_ylabel("Band power (uV^2)"); axes[1].set_title("Band power")
    png = _save_fig(fig, base_noext, save_fig_cb)
    return {"band_power": bp}, png


# ---------------------------------------------------------------------------
# 6. Morlet continuous wavelet transform (time–frequency)
# ---------------------------------------------------------------------------
MORLET_W0 = 6.0
MORLET_N_FREQ = 96


def _bandpass_fft(x, fs, f1, f2):
    x = np.asarray(x, dtype=float)
    f2 = min(float(f2), fs / 2.0 - 0.5)
    if f2 <= f1:
        return x
    nfft = 1 << int(np.ceil(np.log2(x.size)))
    X = np.fft.fft(x, nfft)
    f = np.fft.fftfreq(nfft, d=1.0 / fs)
    mask = (np.abs(f) >= f1) & (np.abs(f) <= f2)
    X[~mask] = 0
    y = np.fft.ifft(X).real
    return y[: x.size]


def morlet_cwt_power(lfp1d, fs, fmin=0.5, fmax=300.0, n_freq=MORLET_N_FREQ, w=MORLET_W0):
    """Complex Morlet CWT power |coef|^2; log-spaced frequencies in [fmin, fmax]."""
    x = np.asarray(lfp1d, dtype=float)
    n = x.size
    f1 = max(float(fmin), 0.01)
    f2 = min(float(fmax), fs / 2.0 - 0.5)
    x = _bandpass_fft(x, fs, f1, f2)
    freqs = np.logspace(np.log10(f1), np.log10(f2), int(n_freq))
    t_s = np.arange(n, dtype=float) / float(fs)
    power = np.empty((freqs.size, n), dtype=float)
    for i, f in enumerate(freqs):
        s = w * fs / (2.0 * np.pi * f)
        M = int(min(n, max(7, 2 * int(np.ceil(4 * s)) + 1)))
        if M % 2 == 0:
            M += 1
        m = morlet2(M, s, w=w)
        m = m / np.sqrt(np.sum(np.abs(m) ** 2) + 1e-20)
        coef = fftconvolve(x, m, mode="same")
        power[i, :] = np.abs(coef) ** 2
    return freqs, t_s, power


def metric_spectrogram(lfp1d, fs, fmin=0.5, fmax=300.0):
    """Morlet CWT (name kept for ``06_spectrogram`` output filenames)."""
    f, t_s, Sxx = morlet_cwt_power(lfp1d, fs, fmin=fmin, fmax=fmax)
    return {
        "f": f,
        "t_s": t_s,
        "Sxx": Sxx,
        "fmin_hz": fmin,
        "fmax_hz": fmax,
        "method": "morlet_cwt",
        "morlet_w0": MORLET_W0,
    }


MAX_PLOT_TIME_BINS = 2000


def _decimate_spectrogram_for_plot(t_s, Sxx, max_bins=MAX_PLOT_TIME_BINS):
    n = t_s.size
    if n <= max_bins:
        return t_s, Sxx
    edges = np.linspace(0, n, max_bins + 1).astype(int)
    t_ds = np.array([t_s[edges[i]:edges[i + 1]].mean() for i in range(max_bins)])
    Sxx_ds = np.empty((Sxx.shape[0], max_bins), dtype=np.float32)
    for i in range(max_bins):
        Sxx_ds[:, i] = Sxx[:, edges[i]:edges[i + 1]].mean(axis=1)
    return t_ds, Sxx_ds


def plot_spectrogram(spec, base_noext, save_fig_cb=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    Sxx = np.asarray(spec["Sxx"], dtype=float)
    lo, hi = np.percentile(Sxx, [5, 95])
    if hi <= lo:
        hi = lo + 1e-20
    t_plot, Sxx_plot = _decimate_spectrogram_for_plot(np.asarray(spec["t_s"], dtype=float), Sxx)
    pcm = ax.pcolormesh(t_plot, spec["f"], Sxx_plot, shading="auto", cmap="viridis",
                        vmin=lo, vmax=hi, rasterized=True)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_ylim(spec.get("fmin_hz", 0.5), spec.get("fmax_hz", 300.0))
    ax.set_title("LFP Morlet CWT (linear |coef|², 5–95% color clip; ω0=6)")
    fig.colorbar(pcm, ax=ax, label="|CWT|² (linear)")
    png = _save_fig(fig, base_noext, save_fig_cb)
    return {}, png


# ---------------------------------------------------------------------------
# 7. STA  &  8. SFC
# ---------------------------------------------------------------------------
MAX_SPIKES_FOR_SEGMENTS = 8000


def _cap_spikes_for_segments(spikes_ms, max_n=MAX_SPIKES_FOR_SEGMENTS, seed=0):
    spikes_ms = np.asarray(spikes_ms, dtype=float)
    if spikes_ms.size <= max_n:
        return spikes_ms
    rng = np.random.RandomState(seed)
    idx = rng.choice(spikes_ms.size, size=max_n, replace=False)
    idx.sort()
    logger.warning(
        "[spike_lfp_metrics] %d spikes exceeds MAX_SPIKES_FOR_SEGMENTS=%d "
        "(likely pathological burst state) -- randomly subsampling for STA/SFC "
        "to bound memory; firing_rate/ISI/fano/PAC still use the FULL spike train.",
        spikes_ms.size, max_n,
    )
    print(f"[spike_lfp_metrics] WARNING: {spikes_ms.size} spikes > {max_n} cap, "
          f"subsampling for STA/SFC memory safety")
    return spikes_ms[idx]


def _spike_segments(spikes_ms, lfp1d, t_lfp_ms, fs, halfwidth_ms):
    spikes_ms = _cap_spikes_for_segments(spikes_ms)
    half = int(round(halfwidth_ms * fs / 1000.0))
    if half < 2:
        return np.empty((0, 0), dtype=np.float32), np.array([])
    t0 = t_lfp_ms[0]
    dt_ms = 1000.0 / fs
    lfp1d_f32 = np.asarray(lfp1d, dtype=np.float32)
    segs = []
    for s in spikes_ms:
        idx = int(round((s - t0) / dt_ms))
        if idx - half >= 0 and idx + half < lfp1d_f32.size:
            segs.append(lfp1d_f32[idx - half: idx + half + 1])
    if not segs:
        return np.empty((0, 2 * half + 1), dtype=np.float32), np.array([])
    lag_ms = (np.arange(-half, half + 1)) * dt_ms
    return np.vstack(segs), lag_ms


def metric_sta(spikes_by_type, lfp1d, t_lfp_ms, fs, halfwidth_ms=100.0):
    out = {}
    for ctype, slist in spikes_by_type.items():
        pooled = _pool_spikes(slist)
        segs, lag = _spike_segments(pooled, lfp1d, t_lfp_ms, fs, halfwidth_ms)
        if segs.size == 0:
            out[ctype] = {"lag_ms": np.array([]), "sta": np.array([]), "sem": np.array([]), "n": 0}
        else:
            out[ctype] = {"lag_ms": lag, "sta": segs.mean(0),
                          "sem": segs.std(0) / np.sqrt(segs.shape[0]), "n": int(segs.shape[0])}
    return out


def plot_sta(sta, base_noext, save_fig_cb=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"pyramidal": "#c0392b", "interneuron": "#2980b9"}
    for ctype, d in sta.items():
        if d["n"] == 0:
            continue
        ax.plot(d["lag_ms"], d["sta"], label=f"{ctype} (n={d['n']})", color=colors.get(ctype, None))
        ax.fill_between(d["lag_ms"], d["sta"] - d["sem"], d["sta"] + d["sem"], alpha=0.25,
                        color=colors.get(ctype, None))
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("lag from spike (ms)"); ax.set_ylabel("LFP (uV)")
    ax.set_title("Spike-triggered average of LFP")
    _safe_legend(ax)
    png = _save_fig(fig, base_noext, save_fig_cb)
    return {ct: d["n"] for ct, d in sta.items()}, png


def metric_sfc(spikes_by_type, lfp1d, t_lfp_ms, fs, halfwidth_ms=128.0, fmax=120.0):
    """Fries-style spike-field coherence: PSD(STA) / mean(PSD(segments))."""
    out = {}
    for ctype, slist in spikes_by_type.items():
        pooled = _pool_spikes(slist)
        segs, _ = _spike_segments(pooled, lfp1d, t_lfp_ms, fs, halfwidth_ms)
        if segs.shape[0] < 5:
            out[ctype] = {"f": np.array([]), "sfc": np.array([]), "n": int(segs.shape[0])}
            continue
        segs -= segs.mean(axis=1, keepdims=True)
        nper = segs.shape[1]
        win = np.hanning(nper).astype(np.float32)
        sta_mean = segs.mean(0)
        segs *= win[None, :]
        sta_windowed = sta_mean * win
        # PSD per segment then average
        seg_fft = np.fft.rfft(segs, axis=1)
        seg_psd = np.mean(np.abs(seg_fft) ** 2, axis=0)
        sta_fft = np.fft.rfft(sta_windowed)
        sta_psd = np.abs(sta_fft) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            sfc = np.where(seg_psd > 0, sta_psd / seg_psd, 0.0)
        freqs = np.fft.rfftfreq(nper, d=1.0 / fs)
        sel = freqs <= fmax
        out[ctype] = {"f": freqs[sel], "sfc": sfc[sel], "n": int(segs.shape[0])}
    return out


def plot_sfc(sfc, base_noext, save_fig_cb=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"pyramidal": "#c0392b", "interneuron": "#2980b9"}
    for ctype, d in sfc.items():
        if d["n"] < 5 or d["f"].size == 0:
            continue
        ax.plot(d["f"], d["sfc"], label=f"{ctype} (n={d['n']})", color=colors.get(ctype, None))
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Spike-field coherence")
    ax.set_ylim(0, 1)
    ax.set_title("Spike-field coherence")
    _safe_legend(ax)
    png = _save_fig(fig, base_noext, save_fig_cb)
    return {}, png


# ---------------------------------------------------------------------------
# 9. Phase locking (PLV/PPC + preferred phase)
# ---------------------------------------------------------------------------
def _phase_at_spikes(spikes_ms, phase_sig, t_lfp_ms, fs):
    t0 = t_lfp_ms[0]
    dt_ms = 1000.0 / fs
    idx = np.round((spikes_ms - t0) / dt_ms).astype(int)
    idx = idx[(idx >= 0) & (idx < phase_sig.size)]
    return phase_sig[idx]


def metric_phase_locking(spikes_by_type, lfp1d, t_lfp_ms, fs, bands=None):
    bands = bands or DEFAULT_BANDS
    out = {}
    phase_sigs = {}
    for bname in PLV_BANDS:
        lo, hi = bands[bname]
        filt = _bandpass(lfp1d, lo, hi, fs)
        phase_sigs[bname] = np.angle(hilbert(filt))
    for ctype, slist in spikes_by_type.items():
        pooled = _pool_spikes(slist)
        out[ctype] = {}
        for bname in PLV_BANDS:
            ph = _phase_at_spikes(pooled, phase_sigs[bname], t_lfp_ms, fs)
            out[ctype][bname] = {
                "phases": ph,
                "plv": _plv(ph),
                "ppc": _ppc(ph),
                "pref_phase": float(_circ_mean(ph)) if ph.size else float("nan"),
                "n": int(ph.size),
            }
    return out


def plot_phase_locking(plock, base_noext, save_fig_cb=None):
    types = list(plock.keys())
    nb = len(PLV_BANDS)
    fig, axes = plt.subplots(len(types), nb, figsize=(5 * nb, 4 * max(1, len(types))),
                             subplot_kw={"projection": "polar"}, squeeze=False)
    summary = {}
    for i, ctype in enumerate(types):
        summary[ctype] = {}
        for j, bname in enumerate(PLV_BANDS):
            ax = axes[i][j]
            d = plock[ctype][bname]
            ph = d["phases"]
            if ph.size:
                bins = np.linspace(-np.pi, np.pi, 19)
                h, _ = np.histogram(ph, bins=bins)
                centers = 0.5 * (bins[:-1] + bins[1:])
                ax.bar(centers, h, width=(2 * np.pi / 18), alpha=0.6,
                       color="#c0392b" if ctype == "pyramidal" else "#2980b9")
            ax.set_title(f"{ctype} {bname}\nPLV={d['plv']:.3f} PPC={d['ppc']:.3f}", fontsize=9)
            summary[ctype][bname] = {"plv": d["plv"], "ppc": d["ppc"],
                                     "pref_phase": d["pref_phase"], "n": d["n"]}
    png = _save_fig(fig, base_noext, save_fig_cb)
    return summary, png


# ---------------------------------------------------------------------------
# 10. PAC (Tort modulation index)
# ---------------------------------------------------------------------------
def metric_pac(lfp1d, fs, phase_band=PAC_PHASE_BAND, amp_band=PAC_AMP_BAND, n_bins=18):
    plo, phi = phase_band[1]
    alo, ahi = amp_band[1]
    phase = np.angle(hilbert(_bandpass(lfp1d, plo, phi, fs)))
    amp = np.abs(hilbert(_bandpass(lfp1d, alo, ahi, fs)))
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    mean_amp = np.zeros(n_bins)
    for k in range(n_bins):
        m = (phase >= edges[k]) & (phase < edges[k + 1])
        mean_amp[k] = np.mean(amp[m]) if np.any(m) else 0.0
    total = np.sum(mean_amp)
    if total <= 0:
        return {"mi": float("nan"), "bin_centers": 0.5 * (edges[:-1] + edges[1:]),
                "mean_amp": mean_amp, "phase_band": phase_band[0], "amp_band": amp_band[0]}
    p = mean_amp / total
    p_safe = np.where(p > 0, p, 1e-12)
    H = -np.sum(p_safe * np.log(p_safe))
    mi = (np.log(n_bins) - H) / np.log(n_bins)  # Tort MI in [0,1]
    return {"mi": float(mi), "bin_centers": 0.5 * (edges[:-1] + edges[1:]),
            "mean_amp": mean_amp, "phase_band": phase_band[0], "amp_band": amp_band[0]}


def plot_pac(pac, base_noext, save_fig_cb=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    centers = pac["bin_centers"]
    width = (2 * np.pi / len(centers)) if len(centers) else 0.3
    ax.bar(np.degrees(centers), pac["mean_amp"], width=np.degrees(width) * 0.9,
           color="#8e44ad", alpha=0.7)
    ax.set_xlabel(f"{pac['phase_band']} phase (deg)")
    ax.set_ylabel(f"{pac['amp_band']} amplitude (uV)")
    ax.set_title(f"Phase-amplitude coupling (Tort MI = {pac['mi']:.4f})")
    png = _save_fig(fig, base_noext, save_fig_cb)
    return {"mi": pac["mi"]}, png


# ---------------------------------------------------------------------------
# Per-phase compact summary (for Section_6 CSDS phases)
# ---------------------------------------------------------------------------
def _compact_phase_metrics(spikes_by_type, lfp1d, t_lfp_ms, fs, t0, t1, bands):
    dur = max(1e-6, t1 - t0)
    # restrict LFP
    mask = (t_lfp_ms >= t0) & (t_lfp_ms < t1)
    lfp_w = lfp1d[mask]
    t_w = t_lfp_ms[mask]
    sp_w = {ct: _restrict(sl, t0, t1) for ct, sl in spikes_by_type.items()}
    res = {"t0_ms": t0, "t1_ms": t1}
    # FR
    fr = metric_firing_rate(sp_w, dur)
    for ct, arr in fr.items():
        res[f"fr_{ct}"] = float(np.mean(arr)) if arr.size else float("nan")
    # band power
    if lfp_w.size > int(fs * 0.3):
        psd = metric_psd(lfp_w, fs, bands)
        for bn, bp in psd["band_power"].items():
            res[f"power_{bn}"] = bp
        th = psd["band_power"].get("theta", 0.0)
        ga = psd["band_power"].get("gamma", 0.0)
        res["theta_gamma_ratio"] = float(th / ga) if ga > 0 else float("nan")
        pac = metric_pac(lfp_w, fs)
        res["pac_mi"] = pac["mi"]
        plock = metric_phase_locking(sp_w, lfp_w, t_w, fs, bands)
        for ct in sp_w:
            res[f"plv_gamma_{ct}"] = plock.get(ct, {}).get("gamma", {}).get("plv", float("nan"))
    return res


def plot_phase_summary(phase_rows, base_noext, save_fig_cb=None):
    if not phase_rows:
        return {}, None
    names = [r["name"] for r in phase_rows]
    fields = [
        ("fr_pyramidal", "Pyr FR (Hz)"),
        ("power_theta", "Theta power"),
        ("power_gamma", "Gamma power"),
        ("pac_mi", "PAC MI (theta-gamma)"),
        ("plv_gamma_pyramidal", "Pyr gamma PLV"),
        ("theta_gamma_ratio", "Theta/Gamma"),
    ]
    fields = [f for f in fields if any(f[0] in r for r in phase_rows)]
    n = len(fields)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.2 * nrow), squeeze=False)
    xpos = np.arange(len(names))
    for k, (key, label) in enumerate(fields):
        ax = axes[k // ncol][k % ncol]
        vals = np.array([r.get(key, np.nan) for r in phase_rows], dtype=float)
        vals_plot = np.nan_to_num(vals, nan=0.0)
        ax.bar(xpos, vals_plot, color="#16a085")
        ax.set_xticks(xpos)
        ax.set_xticklabels(names, rotation=30, fontsize=8)
        ax.set_title(label, fontsize=10)
    for k in range(n, nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.suptitle("Metrics across demyelination phases", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png = _save_fig(fig, base_noext, save_fig_cb)
    return {"phases": names}, png


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def run_full_spike_lfp_analysis(
    *,
    spikes_by_type,
    lfp,
    t_lfp_ms,
    out_fig_dir,
    out_data_dir,
    state_tag="run",
    lfp_channel=0,
    duration_ms=None,
    phase_windows=None,
    bands=None,
    fano_window_ms=100.0,
    sta_halfwidth_ms=100.0,
    sfc_halfwidth_ms=128.0,
    save_fig_cb=None,
    prefix="spikelfp",
    lfp_artifact_lowpass_hz=LFP_ARTIFACT_LOWPASS_HZ,
):
    """Compute all 10 metrics, save figures (png+svg) and data (npz+mat), and
    return a JSON-serializable summary dict.

    Parameters
    ----------
    spikes_by_type : dict[str, list[np.ndarray]]
        e.g. {'pyramidal': [arr_ms, ...], 'interneuron': [arr_ms, ...]}.
    lfp : np.ndarray
        (n_ch, T) or (T,) LFP in microvolts.
    t_lfp_ms : np.ndarray
        LFP time vector in ms (same length as LFP time axis).
    phase_windows : list[(name, t0_ms, t1_ms)] or None
        If given (Section_6 CSDS phases), also build a per-phase summary.
    lfp_artifact_lowpass_hz : float or None
        Zero-phase Butterworth low-pass (order=4) applied once to the LFP
        before ANY metric is computed, so PSD/Morlet/STA/SFC/PLV/PAC all see
        the same artifact-free signal. Removes the ~700-1200 Hz pathological
        fast-repetitive-firing contribution of a subset of pyramidal cells
        (real AP-shaped events, but non-physiologically fast; see 2026-07-27
        root-cause note above `_lowpass`) without touching any membrane
        conductance. Set to None to disable (kept for debugging/ablation).
    """
    bands = bands or DEFAULT_BANDS
    os.makedirs(out_fig_dir, exist_ok=True)
    os.makedirs(out_data_dir, exist_ok=True)

    _memdbg("entry")
    t_lfp_ms = np.asarray(t_lfp_ms, dtype=float)
    lfp1d = _as_1d_lfp(lfp, lfp_channel)
    n = min(lfp1d.size, t_lfp_ms.size)
    lfp1d, t_lfp_ms = lfp1d[:n], t_lfp_ms[:n]
    fs = _fs_from_t(t_lfp_ms)
    _memdbg("after_as_1d_lfp")
    if lfp_artifact_lowpass_hz is not None and fs > 2.5 * lfp_artifact_lowpass_hz:
        lfp1d = _lowpass(lfp1d, lfp_artifact_lowpass_hz, fs, order=4)
    _memdbg("after_lowpass")
    if duration_ms is None:
        duration_ms = float(t_lfp_ms[-1] - t_lfp_ms[0])
    t0, t1 = float(t_lfp_ms[0]), float(t_lfp_ms[-1])

    for _ct, _sl in spikes_by_type.items():
        _sizes = [int(np.asarray(a).size) for a in _sl]
        print(f"    [memdbg] spikes_by_type[{_ct}]: n_cells={len(_sl)} "
              f"max_per_cell={max(_sizes) if _sizes else 0} total={sum(_sizes)}", flush=True)
    n_spk = {ct: int(_pool_spikes(sl).size) for ct, sl in spikes_by_type.items()}
    _memdbg("after_pool_spikes")
    logger.info("[spike_lfp_metrics] fs=%.1f Hz dur=%.0f ms spikes=%s", fs, duration_ms, n_spk)
    print(f"[spike_lfp_metrics] state={state_tag} fs={fs:.1f}Hz dur={duration_ms:.0f}ms "
          f"spikes={n_spk} ch={lfp_channel} lowpass={lfp_artifact_lowpass_hz}Hz")

    def fp(name):
        return os.path.join(out_fig_dir, f"{prefix}_{name}_{state_tag}")

    summary = {"state": state_tag, "fs_hz": fs, "duration_ms": duration_ms,
               "n_spikes": n_spk, "lfp_channel": lfp_channel,
               "lfp_artifact_lowpass_hz": lfp_artifact_lowpass_hz}
    data = {}

    # Save raw pooled spike trains so all metrics can be recomputed offline
    # without re-running the (expensive) simulation.
    for ct, sl in spikes_by_type.items():
        data[f"spikes_{ct}_ms"] = _pool_spikes(sl)
        data[f"n_cells_{ct}"] = np.array([len(sl)])

    # 1 FR
    fr = metric_firing_rate(spikes_by_type, duration_ms)
    summary["firing_rate"], _ = plot_firing_rate(fr, fp("01_firing_rate"), save_fig_cb)
    summary["firing_rate"] = augment_firing_rate_summary(
        summary["firing_rate"], n_spk, duration_ms)
    for ct, arr in fr.items():
        data[f"fr_{ct}"] = arr
    _memdbg("after_01_fr")

    # 2 ISI/CV
    isi = metric_isi_cv(spikes_by_type)
    summary["isi_cv"], _ = plot_isi_cv(isi, fp("02_isi_cv"), save_fig_cb)
    for ct, d in isi.items():
        data[f"isi_{ct}_ms"] = d["isi_ms"]
        data[f"cv_{ct}"] = d["cv"]
    _memdbg("after_02_isi")

    # 3 Fano
    fano = metric_fano(spikes_by_type, t0, t1, fano_window_ms)
    summary["fano"], _ = plot_fano(fano, fp("03_fano"), save_fig_cb)
    _memdbg("after_03_fano")

    # 4 ACG
    acg = metric_autocorrelogram(spikes_by_type)
    _memdbg("after_04_acg_compute")
    plot_autocorrelogram(acg, fp("04_autocorrelogram"), save_fig_cb)
    data["acg_lag_ms"] = acg["lag_ms"]
    for ct in [k for k in acg if k != "lag_ms"]:
        data[f"acg_{ct}"] = acg[ct]
    _memdbg("after_04_acg_plot")

    # 5 PSD
    psd = metric_psd(lfp1d, fs, bands)
    summary["psd_band_power"], _ = plot_psd(psd, fp("05_psd"), save_fig_cb)
    data["psd_f"] = psd["f"]; data["psd_pxx"] = psd["pxx"]
    _memdbg("after_05_psd")

    # 6 Morlet CWT time–frequency
    spec = metric_spectrogram(lfp1d, fs)
    _memdbg("after_06_spectrogram_compute")
    plot_spectrogram(spec, fp("06_spectrogram"), save_fig_cb)
    data["spec_f"] = spec["f"]; data["spec_t_s"] = spec["t_s"]; data["spec_Sxx"] = spec["Sxx"]
    _memdbg("after_06_spectrogram_plot")

    # 7 STA
    sta = metric_sta(spikes_by_type, lfp1d, t_lfp_ms, fs, sta_halfwidth_ms)
    _memdbg("after_07_sta_compute")
    summary["sta_n"], _ = plot_sta(sta, fp("07_sta"), save_fig_cb)
    _memdbg("after_07_sta_plot")
    for ct, d in sta.items():
        if d["sta"].size:
            data[f"sta_{ct}"] = d["sta"]; data["sta_lag_ms"] = d["lag_ms"]

    # 8 SFC
    sfc = metric_sfc(spikes_by_type, lfp1d, t_lfp_ms, fs, sfc_halfwidth_ms)
    _memdbg("after_08_sfc_compute")
    plot_sfc(sfc, fp("08_sfc"), save_fig_cb)
    for ct, d in sfc.items():
        if d["sfc"].size:
            data[f"sfc_{ct}"] = d["sfc"]; data["sfc_f"] = d["f"]
    _memdbg("after_08_sfc_plot")

    # 9 Phase locking
    plock = metric_phase_locking(spikes_by_type, lfp1d, t_lfp_ms, fs, bands)
    _memdbg("after_09_phaselocking_compute")
    summary["phase_locking"], _ = plot_phase_locking(plock, fp("09_phase_locking"), save_fig_cb)
    _memdbg("after_09_phaselocking_plot")

    # 10 PAC
    pac = metric_pac(lfp1d, fs)
    summary["pac"], _ = plot_pac(pac, fp("10_pac"), save_fig_cb)
    data["pac_bin_centers"] = pac["bin_centers"]; data["pac_mean_amp"] = pac["mean_amp"]
    summary["pac"]["phase_band"] = pac["phase_band"]; summary["pac"]["amp_band"] = pac["amp_band"]
    _memdbg("after_10_pac")

    # Per-phase summary (Section_6)
    if phase_windows:
        phase_rows = []
        for (name, pt0, pt1) in phase_windows:
            row = _compact_phase_metrics(spikes_by_type, lfp1d, t_lfp_ms, fs, pt0, pt1, bands)
            row["name"] = name
            phase_rows.append(row)
            _memdbg(f"after_phase_{name}")
        plot_phase_summary(phase_rows, fp("11_phase_summary"), save_fig_cb)
        summary["phase_summary"] = phase_rows

    # Save data bundle
    npz_path = os.path.join(out_data_dir, f"{prefix}_metrics_{state_tag}.npz")
    np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in data.items() if v is not None})
    json_path = os.path.join(out_data_dir, f"{prefix}_summary_{state_tag}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(summary), f, indent=2, ensure_ascii=False)
    try:
        savemat(os.path.join(out_data_dir, f"{prefix}_metrics_{state_tag}.mat"),
                {k: np.asarray(v) for k, v in data.items() if v is not None and np.asarray(v).size},
                do_compression=True)
    except Exception as e:
        logger.warning("savemat failed: %s", e)

    summary["_npz"] = npz_path
    summary["_json"] = json_path
    print(f"[spike_lfp_metrics] done -> figures in {out_fig_dir}")
    return summary


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
