# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np


def sample_entropy(x, m=2, r_frac=0.2):
    x = np.asarray(x, dtype=float)
    N = x.size
    if N < (m + 2):
        return float("nan")
    r = r_frac * np.std(x)
    if r <= 0:
        return float("nan")

    def _count_matches(mm):
        # The last length-m template has no continuation. Both counts must
        # use the same N-m start positions when estimating P(match m+1 | m).
        templates = np.array([x[i:i + mm] for i in range(N - m)])
        n_t = templates.shape[0]
        count = 0
        for i in range(n_t - 1):
            dist = np.max(np.abs(templates[i + 1:] - templates[i]), axis=1)
            count += np.sum(dist <= r)
        return count

    B = _count_matches(m)
    A = _count_matches(m + 1)
    if B == 0 or A == 0:
        return float("nan")
    return float(-np.log(A / B))


def higuchi_fd(x, k_max=10):
    x = np.asarray(x, dtype=float)
    N = x.size
    L = np.zeros(k_max)
    for k in range(1, k_max + 1):
        Lk = []
        for m in range(k):
            idx = np.arange(m, N, k)
            if idx.size < 2:
                continue
            diffs = np.sum(np.abs(np.diff(x[idx])))
            norm = (N - 1) / ((idx.size - 1) * k)
            Lk.append(diffs * norm / k)
        if Lk:
            L[k - 1] = np.mean(Lk)
        else:
            L[k - 1] = np.nan
    valid = ~np.isnan(L) & (L > 0)
    if valid.sum() < 2:
        return float("nan")
    logk = np.log(1.0 / np.arange(1, k_max + 1))[valid]
    logL = np.log(L[valid])
    slope, _ = np.polyfit(logk, logL, 1)
    return float(slope)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def _run_lengths(binary_1d):
    lengths = []
    run = 0
    for v in binary_1d:
        if v:
            run += 1
        else:
            if run > 0:
                lengths.append(run)
            run = 0
    if run > 0:
        lengths.append(run)
    return lengths


def _lz76_parse(seq):
    n = len(seq)
    if n == 0:
        return 0
    i, complexity, prefix_len = 0, 1, 1
    s = list(seq)
    while prefix_len + i < n:
        sub = s[i:i + prefix_len]
        window = s[0:i + prefix_len - 1]
        found = any(sub == window[k:k + prefix_len] for k in range(len(window) - prefix_len + 1)) if len(window) >= prefix_len else False
        if found:
            prefix_len += 1
        else:
            complexity += 1
            i += prefix_len
            prefix_len = 1
    return complexity


def lempel_ziv_complexity(x):
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 10:
        return float("nan")
    binary_seq = (x > np.median(x)).astype(int).tolist()
    c = _lz76_parse(binary_seq)
    bound = n / np.log2(n)
    return float(c / bound) if bound > 0 else float("nan")


def permutation_lzc(x, order=3, delay=1):
    x = np.asarray(x, dtype=float)
    n = x.size
    m = order
    n_patterns = n - (m - 1) * delay
    if n_patterns < 10:
        return float("nan")
    symbols = []
    for i in range(n_patterns):
        window = x[i:i + m * delay:delay]
        perm = tuple(np.argsort(window))
        symbols.append(perm)
    alphabet = {p: idx for idx, p in enumerate(sorted(set(symbols)))}
    seq = [alphabet[p] for p in symbols]
    c = _lz76_parse(seq)
    from math import factorial
    b = factorial(m)  # fixed ordinal alphabet, even when some patterns are absent
    bound = n_patterns / (np.log(n_patterns) / np.log(b))
    return float(c / bound) if bound > 0 else float("nan")


def shannon_entropy(x, bins=16):
    x = np.asarray(x, dtype=float)
    if x.size < 10:
        return float("nan")
    hist, _ = np.histogram(x, bins=bins)
    p = hist[hist > 0] / hist.sum()
    h = -np.sum(p * np.log2(p))
    return float(h / np.log2(bins))


def approximate_entropy(x, m=2, r_frac=0.2):
    x = np.asarray(x, dtype=float)
    N = x.size
    if N < (m + 2):
        return float("nan")
    r = r_frac * np.std(x)
    if r <= 0:
        return float("nan")

    def _phi(mm):
        templates = np.array([x[i:i + mm] for i in range(N - mm + 1)])
        n_t = templates.shape[0]
        C = np.empty(n_t)
        for i in range(n_t):
            dist = np.max(np.abs(templates - templates[i]), axis=1)
            C[i] = np.sum(dist <= r) / n_t
        return np.mean(np.log(C))

    return float(_phi(m) - _phi(m + 1))


def permutation_entropy(x, order=3, delay=1):
    x = np.asarray(x, dtype=float)
    n = x.size
    n_patterns = n - (order - 1) * delay
    if n_patterns < 10:
        return float("nan")
    from math import factorial
    counts = {}
    for i in range(n_patterns):
        window = x[i:i + order * delay:delay]
        perm = tuple(np.argsort(window))
        counts[perm] = counts.get(perm, 0) + 1
    probs = np.array(list(counts.values()), dtype=float) / n_patterns
    pe = -np.sum(probs * np.log2(probs))
    return float(pe / np.log2(factorial(order)))


def wavelet_entropy(x, wavelet="db4", level=4):
    import pywt
    x = np.asarray(x, dtype=float)
    if x.size < 32:
        return float("nan")
    max_level = pywt.dwt_max_level(x.size, pywt.Wavelet(wavelet).dec_len)
    level = max(1, min(level, max_level))
    coeffs = pywt.wavedec(x, wavelet, level=level)
    energies = np.array([np.sum(np.square(c)) for c in coeffs], dtype=float)
    total = energies.sum()
    if total <= 0:
        return float("nan")
    p = energies / total
    p = p[p > 0]
    we = -np.sum(p * np.log2(p))
    return float(we / np.log2(len(energies)))


def hht_spectral_entropy(x, fs, fmin=0.5, fmax=120.0, n_bins=40, max_imf=6):
    from PyEMD import EMD
    from scipy.signal import hilbert
    x = np.asarray(x, dtype=float)
    if x.size < 32:
        return float("nan")
    try:
        emd = EMD()
        emd.emd(x, max_imf=max_imf)
        imfs, _ = emd.get_imfs_and_residue()  # do not treat the residual trend as another IMF
    except Exception:
        return float("nan")
    if imfs.ndim != 2 or imfs.shape[0] < 1:
        return float("nan")
    freq_all, amp_all = [], []
    for imf in imfs:
        analytic = hilbert(imf)
        phase = np.unwrap(np.angle(analytic))
        inst_freq = np.diff(phase) / (2 * np.pi) * fs
        amp = np.abs(analytic)[1:]
        valid = (inst_freq >= fmin) & (inst_freq <= fmax)
        freq_all.append(inst_freq[valid])
        amp_all.append(amp[valid])
    freq_all = np.concatenate(freq_all) if freq_all else np.array([])
    amp_all = np.concatenate(amp_all) if amp_all else np.array([])
    if freq_all.size == 0:
        return float("nan")
    bins = np.linspace(fmin, fmax, n_bins + 1)
    weighted_energy, _ = np.histogram(freq_all, bins=bins, weights=amp_all ** 2)
    total = weighted_energy.sum()
    if total <= 0:
        return float("nan")
    p = weighted_energy / total
    p = p[p > 0]
    hse = -np.sum(p * np.log2(p))
    return float(hse / np.log2(n_bins))


def hurst_exponent(x):
    x = np.asarray(x, dtype=float)
    if x.size < 50:
        return float("nan")
    try:
        from nolds import hurst_rs
    except ModuleNotFoundError as err:
        if err.name != "pkg_resources":
            raise
        # nolds 0.6.1 imports its optional example datasets at package load.
        # With recent setuptools only the independent measures module is usable.
        from importlib import metadata, util
        path = metadata.distribution("nolds").locate_file("nolds/measures.py")
        spec = util.spec_from_file_location("nolds_measures", path)
        measures = util.module_from_spec(spec)
        spec.loader.exec_module(measures)
        hurst_rs = measures.hurst_rs
    # Use deterministic least-squares fitting, not an unseeded RANSAC sample.
    return float(hurst_rs(x, fit="poly"))


def rqa_metrics(x, m=3, tau=2, target_rr=0.05, lmin=2):
    x = np.asarray(x, dtype=float)
    n_raw = x.size
    M = n_raw - (m - 1) * tau
    if M < 20:
        return dict(rr=float("nan"), det=float("nan"), lam=float("nan"))
    from scipy.spatial.distance import pdist, squareform
    emb = np.column_stack([x[i * tau: i * tau + M] for i in range(m)])
    dvec = pdist(emb, metric="chebyshev")
    if dvec.size == 0 or np.all(dvec == 0):
        return dict(rr=float("nan"), det=float("nan"), lam=float("nan"))
    eps = np.percentile(dvec, target_rr * 100.0)
    if eps <= 0:
        eps = np.min(dvec[dvec > 0]) if np.any(dvec > 0) else 1e-9
    D = squareform(dvec)
    R = (D <= eps).astype(np.uint8)
    np.fill_diagonal(R, 0)
    n = R.shape[0]
    total_rec = int(R.sum())
    if total_rec == 0:
        return dict(rr=0.0, det=float("nan"), lam=float("nan"))
    rr = total_rec / (n * (n - 1))

    diag_pts = 0
    for offset in range(1, n):
        for L in _run_lengths(np.diagonal(R, offset=offset)):
            if L >= lmin:
                diag_pts += L
    det = min(1.0, (2 * diag_pts) / total_rec)

    vert_pts = 0
    for col in range(n):
        for L in _run_lengths(R[:, col]):
            if L >= lmin:
                vert_pts += L
    lam = min(1.0, vert_pts / total_rec)

    return dict(rr=float(rr), det=float(det), lam=float(lam))
