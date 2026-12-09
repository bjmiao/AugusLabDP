"""ECG processing: preprocessing, R-peak detection, R-peak rejection, heart rate / HRV.

R-peak detection has one entry point, :func:`find_r_peaks`::

    r_peaks_s, threshold = find_r_peaks(ecg, fs)                        # original GMM (default)
    r_peaks_s, threshold = find_r_peaks(ecg, fs, method="gmm_fs")       # fs-aware GMM, sub-sample times
    r_peaks_s, _         = find_r_peaks(ecg, fs, method="wavelet")      # MODWT (sym4) energy detector
    r_peaks_s, _         = find_r_peaks(ecg, fs, method="gated", baseline_s=(0, 300))   # voltage-gated (syncope)
    r_peaks_s, threshold = find_r_peaks(ecg, fs, method="gmm_fs", reject=True)   # accepted peaks only
    r_peaks_s, threshold, info = find_r_peaks(..., return_info=True)    # + all peaks, false peaks, RR table

Methods
-------
``"gmm"``      The original detector (unchanged): candidate peaks with ``distance=500``
               samples, two-component GMM on their heights, threshold where the two
               components are equally likely, then peaks above it at <= ``max_bpm``.
``"gmm_fs"``   Same GMM idea with the first-pass distance scaled to the sampling rate,
               deterministic GMM (``n_init=3, random_state=0``) and parabolic sub-sample
               peak times.  Meant for the preprocessed 500 Hz ECG (:func:`preprocess_ecg`).
``"wavelet"``  After MathWorks "R Wave Detection in the ECG": MODWT (sym4), keep the levels
               in the QRS band (mouse: 31-125 Hz), square, peak-pick against a threshold
               relative to the local QRS energy, move each peak to the R extremum on the
               ECG.  Polarity of the R wave is detected automatically.

``"gated"``    Absolute-voltage-gated detector for recordings where the QRS fades or muscle bursts
               appear (syncope).  Candidates are accepted only if their peak-to-peak swing is within a
               band around a *dynamic reference amplitude* anchored to the session's baseline, their
               waveform matches the baseline QRS template and their SNR over the local noise is high.
               Ripples and EMG bursts are not accepted even when the true QRS is small.  See
               :func:`find_r_peaks_gated`.  Does its own pre-filtering; ``reject`` is not needed.

Rejection (``reject=True``): the "cut-in-middle" rule.  A run of 2-3 short intervals whose
sum is one normal cycle, whose outer beats look alike and whose inner peak(s) clearly are
not a QRS is one cycle split by false peak(s); the inner peaks are dropped.  Everything
else is kept, however fast or slow.  See :func:`find_cut_cycles`, :func:`rr_table_cut`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
from sklearn.mixture import GaussianMixture

__all__ = [
    # original API
    'find_r_peaks', 'get_heart_rate', 'get_heart_rate_variability', 'plot_ecg_with_r_peaks', 'ecg_to_bpm',
    # preprocessing
    'downsample_signal', 'bandstop_filter', 'highpass_filter', 'preprocess_ecg',
    # detectors
    'find_r_peaks_gmm', 'find_r_peaks_wavelet', 'WaveletResult', 'find_r_peaks_gated', 'GatedResult', 'modwt_mra', 'levels_for_band',
    # rejection
    'peak_distinctness', 'qrs_windows', 'find_cut_cycles', 'signal_dropout', 'rr_table_cut', 'reject_cut_peaks',
    # evaluation
    'match_peaks', 'detection_scores',
]

R_PEAK_METHODS = ("gmm", "gmm_fs", "wavelet", "gated")


# =============================================================================== original API
def find_r_peaks(ecg: np.ndarray, sampling_rate: float, max_bpm: Optional[float] = None,
                 method: str = "gmm", reject: bool = False, return_info: bool = False,
                 **method_kwargs):
    """
    Find the R peaks in the ECG signal.

    Parameters
    ----------
    ecg : 1-D ECG.
    sampling_rate : Hz.
    max_bpm : refractory limit.  Default 900 for the GMM methods, 1200 for "wavelet".
    method : "gmm" (original, default), "gmm_fs" or "wavelet"; see the module docstring.
    reject : if True, drop false R peaks with the cut-in-middle rule and return only
        the accepted peaks.
    return_info : if True, also return a dict with ``r_peaks_all`` (before rejection),
        ``false_peaks_s``, ``rr`` (per-interval table from :func:`rr_table_cut`, only
        when ``reject``) and the method's extra output (``wavelet`` result).
    **method_kwargs : passed to the detector (e.g. ``band_hz`` / ``thr_frac`` for "wavelet").

    Returns
    -------
    (r_peaks_in_seconds, threshold) or (r_peaks_in_seconds, threshold, info).
    ``threshold`` is the GMM height threshold, NaN for "wavelet".
    """
    method = method.lower()
    info = {"method": method}
    polarity = 1
    if method == "gmm":
        r, threshold = _find_r_peaks_gmm_original(ecg, sampling_rate, 900 if max_bpm is None else max_bpm)
    elif method == "gmm_fs":
        r, threshold = find_r_peaks_gmm(ecg, sampling_rate, 900 if max_bpm is None else max_bpm, **method_kwargs)
    elif method == "wavelet":
        if max_bpm is not None:
            method_kwargs.setdefault("refractory_s", 60.0 / max_bpm)
        res = find_r_peaks_wavelet(ecg, sampling_rate, **method_kwargs)
        r, threshold, polarity = res.r_peaks_s, float("nan"), res.polarity
        info["wavelet"] = res
    elif method == "gated":
        if max_bpm is not None:
            method_kwargs.setdefault("refractory_s", 60.0 / max_bpm)
        res = find_r_peaks_gated(ecg, sampling_rate, **method_kwargs)
        r, threshold, polarity = res.r_peaks_s, float("nan"), res.polarity
        info["gated"] = res
        reject = False  # the gates already remove ripples and bursts
    else:
        raise ValueError(f"method must be one of {R_PEAK_METHODS}, got {method!r}")
    info["r_peaks_all"] = r
    info["threshold"] = threshold
    if reject:
        r, rej = reject_cut_peaks(ecg, sampling_rate, r, polarity=polarity)
        info.update(rej)
    return (r, threshold, info) if return_info else (r, threshold)


def _find_r_peaks_gmm_original(ecg: np.ndarray, sampling_rate: float, max_bpm=900):
    """The original ``find_r_peaks`` (Gaussian mixture threshold), unchanged."""
    peaks = find_peaks(ecg, distance=500)[0]
    # We assume hist is a bimodal distribution, find the gap between two peaks
    # For this, fit a gaussian mixture model to the hist
    gmm = GaussianMixture(n_components=2).fit(ecg[peaks].flatten().reshape(-1, 1))
    means = gmm.means_.flatten()
    search_range = np.arange(means.min(), means.max(), 0.1)
    gmm_values = gmm.predict_proba(search_range.reshape(-1, 1))
    # The gap is where the probability of the two cluster is the same
    gap = np.argmin(np.abs(gmm_values[:, 0] - gmm_values[:, 1]))
    threshold = search_range[gap]
    # Set a BPM hard limit to be 900 BPM

    distance = int(sampling_rate / max_bpm * 60)
    r_peaks = find_peaks(ecg, height=threshold, distance=distance)[0]
    r_peaks_in_seconds = r_peaks / sampling_rate
    return r_peaks_in_seconds, threshold


def get_heart_rate(r_peaks_in_seconds: np.ndarray,
                    total_time: float, timebin: float,
                    temporal_smoothing_window: int = 3) -> np.ndarray:
    """
    Get the heart rate from the R peaks.

    Timebin: in seconds
    """
    bpm = np.histogram(r_peaks_in_seconds, bins=np.arange(0, total_time, timebin))[0].astype(float)
    if temporal_smoothing_window > 0:
        bpm = gaussian_filter(bpm, temporal_smoothing_window)
    return bpm * 60 / timebin


def get_heart_rate_variability(r_peaks_in_seconds: np.ndarray,
                               total_time: float, timebin: float,
                               temporal_smoothing_window: int = 3) -> np.ndarray:
    """
    Get the heart rate variability from the R peaks.
    """

    # Calculate RMSSD in each time bin
    bins = np.arange(0, total_time, timebin)
    rmssd = np.zeros(len(bins) - 1)
    for i in range(len(bins) - 1):
        # Find all R-peaks within this time bin
        mask = (r_peaks_in_seconds >= bins[i]) & (r_peaks_in_seconds < bins[i + 1])
        r_peaks_in_bin = r_peaks_in_seconds[mask]
        # Calculate RR intervals within the bin
        rr_intervals = np.diff(r_peaks_in_bin)
        # Calculate successive differences
        rr_diff = np.diff(rr_intervals)
        if len(rr_diff) > 0:
            rmssd[i] = np.sqrt(np.mean(rr_diff ** 2))
        else:
            rmssd[i] = np.nan  # Not enough data to compute RMSSD
    # Optional temporal smoothing
    if temporal_smoothing_window > 0:
        rmssd = gaussian_filter(rmssd, temporal_smoothing_window)
    return rmssd


def plot_ecg_with_r_peaks(ecg: np.ndarray, r_peaks_in_seconds: np.ndarray,
                          start_time: float, stop_time: float, sampling_rate: float) -> None:
    """
    Plot the ECG with the R peaks.
    """
    start_index, stop_index = int(start_time * sampling_rate), int(stop_time * sampling_rate)
    fig, ax = plt.subplots(figsize = (10, 3))
    ax.plot(np.arange(start_index, stop_index) / sampling_rate, ecg[start_index:stop_index])
    r_peaks_in_range = r_peaks_in_seconds[(r_peaks_in_seconds > start_time) & (r_peaks_in_seconds < stop_time)]
    ax.scatter(r_peaks_in_range, ecg[(r_peaks_in_range * sampling_rate).astype(int)], color='red', s = 10)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('ECG (uV)')
    ax.set_title('ECG with R-peaks')
    ax.set_xlim(start_time, stop_time)
    return fig, ax


def ecg_to_bpm(ecg: np.ndarray, sampling_rate: float, timebin: float = 1) -> np.ndarray:
    """
    Convert the ECG signal to BPM.
    """
    r_peaks_in_seconds, _ = find_r_peaks(ecg, sampling_rate) # threshold is not used
    total_time = len(ecg) / sampling_rate
    bpm = get_heart_rate(r_peaks_in_seconds, total_time, timebin = timebin, temporal_smoothing_window = 3)
    return bpm


# =============================================================================== preprocessing
DSHZ = 500.0
HIGHPASS_CUTOFF_HZ = 20.0
NOTCH_LOW_HZ = 59.0
NOTCH_HIGH_HZ = 61.0


def downsample_signal(x: np.ndarray, orig_fs: float, target_fs: float,
                      max_denominator: int = 200) -> Tuple[np.ndarray, float]:
    """Polyphase resample of ``x`` from ``orig_fs`` to ``target_fs`` Hz.

    Returns ``(y, actual_fs)``.  ``max_denominator`` bounds the rational approximation so
    ``resample_poly`` does not build an enormous filter on non-integer rate ratios
    (e.g. 42372.8 Hz -> 500 Hz gives 501.45 Hz).
    """
    frac = Fraction(target_fs / orig_fs).limit_denominator(max_denominator)
    y = signal.resample_poly(x, frac.numerator, frac.denominator)
    actual_fs = orig_fs * frac.numerator / frac.denominator
    return y, actual_fs


def bandstop_filter(x: np.ndarray, fs: float, low: float = NOTCH_LOW_HZ, high: float = NOTCH_HIGH_HZ,
                    order: int = 10) -> np.ndarray:
    """Notch out line noise (59-61 Hz by default)."""
    sos = signal.butter(order, [low, high], btype="bandstop", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def highpass_filter(x: np.ndarray, fs: float, cutoff: float = HIGHPASS_CUTOFF_HZ, order: int = 8) -> np.ndarray:
    sos = signal.butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def preprocess_ecg(ecg_raw: np.ndarray, ni_samp_rate: float, ds_hz: float = DSHZ,
                   highpass_cutoff: float = HIGHPASS_CUTOFF_HZ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Downsample, then 59-61 Hz notch + high-pass.  Returns ``(ecg, time_s, actual_fs)``."""
    ecg_ds, actual_fs = downsample_signal(np.asarray(ecg_raw, dtype=float).ravel(), ni_samp_rate, ds_hz)
    ecg_bs = bandstop_filter(ecg_ds, actual_fs)
    ecg_hp = highpass_filter(ecg_bs, actual_fs, cutoff=highpass_cutoff)
    tt_ecg = np.arange(len(ecg_hp), dtype=float) / actual_fs
    return ecg_hp, tt_ecg, actual_fs


# =============================================================================== GMM (fs-aware)
def find_r_peaks_gmm(ecg: np.ndarray, sampling_rate: float, max_bpm: float = 900.0) -> Tuple[np.ndarray, float]:
    """GMM R-peak detection with an fs-aware first-pass distance and sub-sample times.

    The original ``find_r_peaks`` hardcodes the first-pass ``distance=500`` samples, which
    is ~12 ms at the native ~42 kHz but 1 s at 500 Hz.  Here both passes use
    ``distance = sampling_rate / max_bpm * 60``.  Returns ``(r_peaks_s, threshold)``.
    """
    ecg = np.asarray(ecg, dtype=float).ravel()
    distance = max(int(round(sampling_rate / max_bpm * 60.0)), 1)
    candidate_idx, _ = find_peaks(ecg, distance=distance)
    if candidate_idx.size < 10:
        r_idx, _ = find_peaks(ecg, distance=distance)
        return r_idx / sampling_rate, float("nan")

    heights = ecg[candidate_idx].reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, n_init=3, random_state=0).fit(heights)
    means = gmm.means_.flatten()
    lo, hi = float(np.min(means)), float(np.max(means))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        threshold = float(np.median(ecg[candidate_idx]))
    else:
        search_range = np.linspace(lo, hi, 500)
        probs = gmm.predict_proba(search_range.reshape(-1, 1))
        gap = int(np.argmin(np.abs(probs[:, 0] - probs[:, 1])))
        threshold = float(search_range[gap])

    r_idx, _ = find_peaks(ecg, height=threshold, distance=distance)
    return _parabolic_peak_times(ecg, r_idx, sampling_rate), threshold


def _parabolic_peak_times(ecg: np.ndarray, peak_idx: np.ndarray, fs: float) -> np.ndarray:
    """Sub-sample peak times so RR differences are not quantized to 1/fs."""
    peak_idx = np.asarray(peak_idx, dtype=int)
    times = peak_idx.astype(float) / fs
    if peak_idx.size == 0:
        return times
    ok = (peak_idx > 0) & (peak_idx < ecg.size - 1)
    i = peak_idx[ok]
    y0, y1, y2 = ecg[i - 1], ecg[i], ecg[i + 1]
    denom = y0 - 2.0 * y1 + y2
    delta = np.zeros(i.shape, dtype=float)
    good = np.abs(denom) > 1e-12
    delta[good] = 0.5 * (y0[good] - y2[good]) / denom[good]
    delta = np.clip(delta, -0.5, 0.5)
    times[ok] = (i + delta) / fs
    return times


# =============================================================================== wavelet (MODWT)
# Symlet-4 decomposition low-pass filter (MATLAB wfilters('sym4') / pywt 'sym4').
SYM4_DEC_LO = np.array([
    -0.07576571478927333, -0.02963552764599851, 0.49761866763201545, 0.8037387518059161,
    0.29785779560527736, -0.09921954357684722, -0.012603967262037833, 0.0322231006040427])

WAVELET_BAND_HZ = (31.0, 125.0)  # mouse QRS scales (human, MATLAB example: ~5.6-22.5 Hz)
WAVELET_REFRACTORY_S = 0.050     # 1200 bpm
WAVELET_REF_WIN_S = 5.0          # window of the local QRS-energy reference
WAVELET_REF_PCT = 90.0           # percentile of candidate energies taken as "QRS energy"
WAVELET_THR_FRAC = 0.12          # threshold = THR_FRAC x local QRS energy (amplitude^2)
WAVELET_REFINE_MS = 8.0          # half-width of the R-extremum search on the ECG
WAVELET_MAX_FS = 2000.0          # above this, detect on a 1 kHz copy and refine on the input


def _qmf(h: np.ndarray) -> np.ndarray:
    L = h.size
    return np.array([(-1) ** n * h[L - 1 - n] for n in range(L)])


def _freq_resp(filt: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.arange(filt.size)
    return np.exp(-2j * np.pi * np.outer(f, n)) @ filt


def modwt_level_gains(n: int, levels: int, dec_lo: np.ndarray = SYM4_DEC_LO) -> np.ndarray:
    """|H_j(f)|^2 of MODWT details 1..levels and the final smooth (last row), rfft grid.

    Rows sum to 1 at every frequency, so ``ifft(gain_j * fft(x))`` is the level-j MRA
    detail and the details plus the smooth add up to ``x``.
    """
    f = np.fft.rfftfreq(n)
    g = dec_lo / np.sqrt(2.0)
    h = _qmf(dec_lo) / np.sqrt(2.0)
    out = np.empty((levels + 1, f.size))
    low = np.ones(f.size)
    for j in range(levels):
        s = 2 ** j
        out[j] = low * np.abs(_freq_resp(h, (s * f) % 1.0)) ** 2
        low = low * np.abs(_freq_resp(g, (s * f) % 1.0)) ** 2
    out[levels] = low
    return out


def level_band_hz(fs: float, level: int) -> tuple:
    """Nominal pass band of MODWT detail ``level`` (1-based): fs/2^(j+1) .. fs/2^j."""
    return fs / 2 ** (level + 1), fs / 2 ** level


def levels_for_band(fs: float, band_hz: Sequence[float] = WAVELET_BAND_HZ) -> list:
    """Detail levels whose nominal band centre lies inside ``band_hz``."""
    lo, hi = band_hz
    out = []
    for j in range(1, 16):
        a, b = level_band_hz(fs, j)
        if lo <= np.sqrt(a * b) <= hi:
            out.append(j)
        if b < lo:
            break
    if not out:
        raise ValueError(f"no MODWT level of fs={fs} falls in {band_hz} Hz")
    return out


def modwt_mra(x: np.ndarray, levels: Sequence[int], max_level: Optional[int] = None,
              dec_lo: np.ndarray = SYM4_DEC_LO, pad: int = 2048) -> np.ndarray:
    """Sum of the MODWT MRA details ``levels`` (1-based): MATLAB ``imodwt`` of
    ``modwt(x, max_level, 'sym4')`` with every other level zeroed.  Zero-phase.
    Reflection padding replaces MODWT's periodic boundary."""
    x = np.asarray(x, float)
    max_level = max_level or max(levels)
    xp = np.r_[x[pad:0:-1], x, x[-2:-pad - 2:-1]] if x.size > 2 * pad + 2 else x
    gains = modwt_level_gains(xp.size, max_level, dec_lo)
    gain = gains[[j - 1 for j in levels]].sum(axis=0)
    y = np.fft.irfft(np.fft.rfft(xp) * gain, n=xp.size)
    return y[pad:pad + x.size] if xp.size != x.size else y


def _fill_nan(x: np.ndarray):
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x, bad


def _rolling_pct_at(t_c: np.ndarray, v: np.ndarray, win_s: float, pct: float) -> np.ndarray:
    lo = np.searchsorted(t_c, t_c - win_s / 2)
    hi = np.searchsorted(t_c, t_c + win_s / 2)
    return np.array([np.percentile(v[a:b], pct) for a, b in zip(lo, hi)])


def _parabolic(y: np.ndarray, i: np.ndarray) -> np.ndarray:
    i = np.asarray(i, int)
    d = np.zeros(i.size)
    ok = (i > 0) & (i < y.size - 1)
    y0, y1, y2 = y[i[ok] - 1], y[i[ok]], y[i[ok] + 1]
    den = y0 - 2 * y1 + y2
    good = np.abs(den) > 1e-12
    dd = np.zeros(ok.sum())
    dd[good] = 0.5 * (y0[good] - y2[good]) / den[good]
    d[ok] = np.clip(dd, -0.5, 0.5)
    return i + d


@dataclass
class WaveletResult:
    r_peaks_s: np.ndarray            # refined R times (s, sub-sample)
    r_idx: np.ndarray                # refined integer sample index on the input ECG
    energy_idx: np.ndarray           # sample index of the wavelet-energy peak (detection signal)
    energy: np.ndarray               # energy at each detection
    rel_energy: np.ndarray           # energy / local QRS-energy reference
    polarity: int                    # +1: R refined to maxima, -1: to minima
    levels: list
    band_hz: tuple
    fs: float                        # rate of the detection signal (y, energy_idx)
    y: Optional[np.ndarray] = field(default=None, repr=False)   # band-limited ECG (MRA sum)


def find_r_peaks_wavelet(
    ecg: np.ndarray, sampling_rate: float,
    band_hz: Sequence[float] = WAVELET_BAND_HZ,
    levels: Optional[Sequence[int]] = None,
    refractory_s: float = WAVELET_REFRACTORY_S,
    thr_frac: float = WAVELET_THR_FRAC,
    ref_win_s: float = WAVELET_REF_WIN_S,
    ref_pct: float = WAVELET_REF_PCT,
    refine_ms: float = WAVELET_REFINE_MS,
    polarity: Optional[int] = None,
    min_amp_frac: Optional[float] = None,
    max_fs: float = WAVELET_MAX_FS,
    keep_signal: bool = False,
) -> WaveletResult:
    """MODWT R-peak detection (MathWorks "R Wave Detection in the ECG", adapted to mouse).

    MATLAB: ``wt = modwt(ecg,5,'sym4'); keep levels 4:5; y = imodwt(...); y = abs(y).^2;
    findpeaks(y,'MinPeakHeight',0.35,'MinPeakDistance',0.150)``.  Here levels are picked
    by frequency (``band_hz``), the fixed height becomes ``thr_frac`` x the local QRS
    energy (rolling ``ref_pct`` percentile of candidate energies over ``ref_win_s``), the
    distance is ``refractory_s``, and each detection is moved to the R extremum on the
    ECG (+-``refine_ms``, dominant polarity, parabolic sub-sample time).

    min_amp_frac : optional gate (off by default): drop detections whose R amplitude is
        below this fraction of the rolling 5 s median R amplitude.
    max_fs : inputs sampled faster than this (e.g. raw 42 kHz) are detected on a 1 kHz
        polyphase copy and refined on the original samples.
    """
    x, nan_mask = _fill_nan(ecg)
    fs = float(sampling_rate)
    if fs > max_fs:
        xd, fs_d = downsample_signal(x, fs, 1000.0)
        res = find_r_peaks_wavelet(xd, fs_d, band_hz, levels, refractory_s, thr_frac, ref_win_s, ref_pct,
                                   refine_ms, polarity, min_amp_frac, max_fs, keep_signal)
        w = int(round(refine_ms * 1e-3 * fs))
        c = np.round(res.r_peaks_s * fs).astype(int)
        J = np.clip(c[:, None] + np.arange(-w, w + 1)[None, :], 0, x.size - 1)
        r_idx = J[np.arange(c.size), np.argmax(res.polarity * x[J], axis=1)]
        res.r_idx = r_idx
        res.r_peaks_s = _parabolic(res.polarity * x, r_idx) / fs
        return res

    levels = list(levels) if levels is not None else levels_for_band(fs, band_hz)
    y = modwt_mra(x, levels)
    y[nan_mask] = 0.0
    e = y * y

    dist = max(int(np.ceil(refractory_s * fs)), 1)
    cand, _ = find_peaks(e, distance=dist)
    h = e[cand]
    ref = _rolling_pct_at(cand / fs, h, ref_win_s, ref_pct)
    keep = h >= thr_frac * ref
    pk, rel = cand[keep], (h / ref)[keep]

    # R extremum on the ECG, polarity from the record's dominant QRS deflection
    w = int(round(refine_ms * 1e-3 * fs))
    off = np.arange(-w, w + 1)
    J = np.clip(pk[:, None] + off[None, :], 0, x.size - 1)
    seg = x[J]
    base = np.median(seg, axis=1, keepdims=True)
    if polarity is None:
        up = np.median(seg.max(axis=1) - base[:, 0])
        dn = np.median(base[:, 0] - seg.min(axis=1))
        polarity = 1 if up >= dn else -1
    r_idx = J[np.arange(pk.size), np.argmax(polarity * seg, axis=1)]
    # refractory again after refinement: of two R's closer than refractory_s keep the stronger
    keep = np.ones(pk.size, bool)
    last = -1
    for i in range(pk.size):
        if last >= 0 and r_idx[i] - r_idx[last] < dist:
            if rel[i] > rel[last]:
                keep[last] = False
                last = i
            else:
                keep[i] = False
        else:
            last = i
    r_idx, pk, rel = r_idx[keep], pk[keep], rel[keep]
    if min_amp_frac:
        b = 4 * w
        amp = np.array([polarity * (x[k] - np.median(x[max(k - b, 0):k + b + 1])) for k in r_idx])
        ok = amp >= min_amp_frac * _rolling_pct_at(r_idx / fs, amp, ref_win_s, 50.0)
        r_idx, pk, rel = r_idx[ok], pk[ok], rel[ok]
    r_t = _parabolic(polarity * x, r_idx) / fs
    return WaveletResult(r_peaks_s=r_t, r_idx=r_idx, energy_idx=pk, energy=e[pk], rel_energy=rel,
                         polarity=int(polarity), levels=levels, band_hz=tuple(band_hz), fs=fs,
                         y=y if keep_signal else None)


# =============================================================================== gated (voltage gate + dynamic reference)
GATED_REFRACTORY_S = 0.055   # 1090 bpm
GATED_NOISE_K = 4.0          # candidates must exceed this x robust noise sigma
GATED_PTP_MS = 12.0          # half-width of the peak-to-peak (QRS swing) window
GATED_REF_WIN_S = 15.0       # window of the dynamic reference amplitude (+-)
GATED_CLIP = (0.6, 1.5)      # dynamic reference limited to this band x the baseline amplitude A0
GATED_GATE = 0.45            # accept swing >= GATE x reference ...
GATED_MAX_REL = 2.5          # ... and <= MAX_REL x reference (larger = movement artefact)
GATED_CORR_MIN = 0.5         # correlation with the baseline QRS template
GATED_SURE_CORR = 0.75       # beats used to build the reference
GATED_SNR_MIN = 12.0         # swing over local robust noise (EMG bursts / movement score < 8) ...
GATED_NOISE_HALF_S = 0.2     # ... within +-this window
GATED_TEMPLATE_MS = 20.0
GATED_MAINS_HZ = 60.0


@dataclass
class GatedResult:
    r_peaks_s: np.ndarray
    amplitude: np.ndarray          # swing of each accepted beat
    corr: np.ndarray               # template correlation of each accepted beat
    snr: np.ndarray                # local SNR of each accepted beat
    ref_amplitude: float           # A0, baseline reference amplitude
    snr_min: float
    polarity: int
    fs: float
    candidates_s: np.ndarray = field(default=None, repr=False)   # all candidates (before gating)
    candidate_amplitude: np.ndarray = field(default=None, repr=False)
    candidate_corr: np.ndarray = field(default=None, repr=False)
    template: np.ndarray = field(default=None, repr=False)


def _gated_prefilter(ecg: np.ndarray, fs: float, target_fs: float = 1000.0):
    x, fs_d = downsample_signal(np.asarray(ecg, float).ravel(), fs, target_fs)
    x = highpass_filter(x, fs_d, HIGHPASS_CUTOFF_HZ, order=4)
    for f0 in np.arange(GATED_MAINS_HZ, min(481.0, 0.45 * fs_d), GATED_MAINS_HZ):
        b, a = signal.iirnotch(f0, f0 / 2.0, fs_d)
        x = signal.filtfilt(b, a, x)
    return x, fs_d


def _gated_rolling_median(t, v, mask, at, win):
    tt, vv = t[mask], v[mask]
    out = np.full(at.size, np.nan)
    lo, hi = np.searchsorted(tt, at - win), np.searchsorted(tt, at + win)
    for i in range(at.size):
        if hi[i] - lo[i] >= 5:
            out[i] = np.median(vv[lo[i]:hi[i]])
    return out


def _gated_snr(x, fs, cand, ptp):
    h = int(GATED_NOISE_HALF_S * fs)
    out = np.zeros(cand.size)
    for i in np.flatnonzero(ptp > 0):
        seg = x[max(cand[i] - h, 0):cand[i] + h]
        out[i] = ptp[i] / (1.4826 * np.median(np.abs(seg - np.median(seg))) + 1e-9)
    return out


def find_r_peaks_gated(
    ecg: np.ndarray, sampling_rate: float,
    baseline_s: Tuple[float, float] = (0.0, 300.0),
    refractory_s: float = GATED_REFRACTORY_S,
    gate: float = GATED_GATE, max_rel: float = GATED_MAX_REL,
    corr_min: float = GATED_CORR_MIN, snr_min: float = GATED_SNR_MIN,
    ref_win_s: float = GATED_REF_WIN_S, clip: Tuple[float, float] = GATED_CLIP,
    prefilter: bool = True, keep_candidates: bool = False,
) -> GatedResult:
    """R-peak detection with an absolute voltage gate, a dynamic amplitude reference and a shape check.

    Why: detectors that threshold against the *local* QRS energy follow the signal down when the real
    QRS fades (bradycardia, syncope), and then accept ripples and muscle bursts as R peaks.  Here the
    reference is anchored to the session baseline.

    Steps
    -----
    1. (``prefilter``) downsample to ~1 kHz, 20 Hz high-pass, notch of the 60 Hz harmonics.
    2. Candidates: local maxima of the dominant-polarity trace above ``GATED_NOISE_K`` x noise sigma,
       at least ``refractory_s`` apart.  Candidate amplitude = peak-to-peak within +-12 ms.
    3. ``A0`` = median amplitude of the most populated amplitude mode among candidates in ``baseline_s``
       (beats outnumber artefacts); QRS template = median shape of those beats.
    4. Dynamic reference ``A(t)`` = rolling median (+-``ref_win_s``) of already accepted beats, clipped to
       ``clip`` x ``A0``.
    5. Accept when ``gate`` x A(t) <= amplitude <= ``max_rel`` x A(t), template correlation >= ``corr_min``
       and local SNR >= min(``snr_min``, half the baseline beat SNR).  Of two accepted beats closer than
       ``refractory_s`` the larger is kept.  R times are refined to sub-sample (parabolic).

    baseline_s : (start, stop) seconds of the recording used for the reference; should be a stretch with
        visible beats (e.g. before the first stimulation).  Clipped to the recording.
    Returns :class:`GatedResult`; ``r_peaks_s`` are on the clock of the input ECG (seconds from sample 0).
    """
    if prefilter:
        x, fs = _gated_prefilter(ecg, sampling_rate)
    else:
        x, fs = np.asarray(ecg, float).ravel(), float(sampling_rate)
    x, nan_mask = _fill_nan(x)
    sigma = 1.4826 * np.median(np.abs(x - np.median(x)))
    up = np.percentile(x, 99.9) - np.median(x)
    dn = np.median(x) - np.percentile(x, 0.1)
    pol = 1 if up >= dn else -1
    y = pol * x
    dist = max(int(refractory_s * fs), 1)
    cand, _ = signal.find_peaks(y, height=GATED_NOISE_K * sigma, distance=dist)
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    w = max(int(GATED_PTP_MS * 1e-3 * fs), 1)
    ptp = (maximum_filter1d(x, 2 * w + 1) - minimum_filter1d(x, 2 * w + 1))[cand]
    t = cand / fs
    b0, b1 = baseline_s
    base = (t >= b0) & (t < min(b1, x.size / fs))
    if base.sum() < 100:  # baseline too short or empty: use the whole record
        base = np.ones(t.size, bool)
    hist, edges = np.histogram(np.log10(ptp[base] + 1e-12), bins=60)
    sm = np.convolve(hist, np.ones(3), "same")
    k = int(np.argmax(sm))
    mode = 10 ** ((edges[k] + edges[k + 1]) / 2)
    big = base & (ptp >= mode / 1.5) & (ptp <= mode * 1.5)
    a0 = float(np.median(ptp[big]))

    h = max(int(GATED_TEMPLATE_MS * 1e-3 * fs), 1)
    ok = (cand > h) & (cand < x.size - h)
    seg = np.array([y[c - h:c + h + 1] for c in cand[ok]])
    seg = seg - seg.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(seg, axis=1) + 1e-12
    tmpl = np.median(seg[big[ok]] / nrm[big[ok], None], axis=0)
    tmpl -= tmpl.mean()
    corr = np.zeros(cand.size)
    corr[ok] = seg @ tmpl / (nrm * np.linalg.norm(tmpl) + 1e-12)

    sure = (ptp >= 0.7 * a0) & (ptp <= 1.5 * a0) & (corr >= GATED_SURE_CORR)
    snr = _gated_snr(x, fs, cand, ptp)
    snr_gate = min(snr_min, 0.5 * float(np.median(snr[sure]))) if sure.any() else snr_min

    def reference(mask):
        r = _gated_rolling_median(t, ptp, mask, t, ref_win_s)
        return np.clip(np.where(np.isfinite(r), r, a0), clip[0] * a0, clip[1] * a0)

    def accept(ref):
        return (ptp >= gate * ref) & (ptp <= max_rel * ref) & (corr >= corr_min) & (snr >= snr_gate)

    acc = accept(reference(sure))
    for _ in range(2):
        acc = accept(reference(acc))
    idx = np.flatnonzero(acc)
    keep = np.ones(idx.size, bool)
    for i in range(1, idx.size):
        j = i - 1
        while j >= 0 and not keep[j]:
            j -= 1
        if j >= 0 and cand[idx[i]] - cand[idx[j]] < dist:
            if ptp[idx[i]] > ptp[idx[j]]:
                keep[j] = False
            else:
                keep[i] = False
    idx = idx[keep]
    r_t = _parabolic(y, cand[idx]) / fs
    res = GatedResult(r_peaks_s=r_t, amplitude=ptp[idx], corr=corr[idx], snr=snr[idx], ref_amplitude=a0,
                      snr_min=float(snr_gate), polarity=int(pol), fs=fs)
    if keep_candidates:
        res.candidates_s, res.candidate_amplitude, res.candidate_corr, res.template = t, ptp, corr, tmpl
    return res


# =============================================================================== rejection (cut-in-middle)
# Intervals i..i+m-1 (m = 2..SPLIT_MAX_PARTS) are one "cut cycle" when
#   * every part < SPLIT_PART_MAX x local reference RR          (really cut short)
#   * sum of parts within +-SPLIT_SUM_TOL of the reference RR   (together = one normal cycle)
#   * the two outer peaks look alike (QRS corr >= SPLIT_CORR_MIN)
#   * every inner peak is clearly not a QRS: amplitude outside SPLIT_AMP_BAND x outer,
#     or distinctness < SPLIT_DIST_FRAC x outer
# Reference RR = centred rolling median (MED_WIN intervals) after removing the cut
# candidates of a first pass.  Everything else is accepted, however fast or slow, except
# RR < RR_MIN (double detection of one QRS) and RR > RR_GAP when the rhythm resumes
# unchanged afterwards (signal dropout; a real asystole is followed by bradycardia).
MED_WIN = 21
RR_MIN = 0.050
RR_GAP = 3.0
GUARD_S = 0.020
SPLIT_PART_MAX = 0.80
SPLIT_SUM_TOL = 0.20
SPLIT_MAX_PARTS = 3
SPLIT_CORR_MIN = 0.80
SPLIT_AMP_BAND = (0.5, 2.0)
SPLIT_DIST_FRAC = 0.5
QRS_HALF_S = 0.025
REJECT_MAX_FS = 2000.0           # reject_cut_peaks works on a 500 Hz copy above this


def qrs_windows(ecg: np.ndarray, fs: float, r_peaks_s: np.ndarray, half_s: float = QRS_HALF_S):
    """(n_peaks, 2h+1) ECG snippets centred on each R-peak (edge peaks NaN-padded)."""
    ecg = np.asarray(ecg, float)
    h = int(round(half_s * fs))
    idx = np.round(np.asarray(r_peaks_s) * fs).astype(int)
    off = np.arange(-h, h + 1)
    j = idx[:, None] + off[None, :]
    ok = (j >= 0) & (j < ecg.size)
    return np.where(ok, ecg[np.clip(j, 0, ecg.size - 1)], np.nan)


def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - np.nanmean(a, axis=-1, keepdims=True)
    b = b - np.nanmean(b, axis=-1, keepdims=True)
    num = np.nansum(a * b, axis=-1)
    den = np.sqrt(np.nansum(a * a, axis=-1) * np.nansum(b * b, axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def peak_distinctness(ecg: np.ndarray, fs: float, r_peaks_s: np.ndarray,
                      guard_s: float = GUARD_S) -> np.ndarray:
    """R-peak prominence over the local background, per peak (positive-going R).

    background = ECG from (previous peak + guard) to (next peak - guard), with +-guard
    around the peak removed.  distinctness = (ECG[peak] - median(bg)) / (1.4826 * MAD(bg)).
    """
    ecg = np.asarray(ecg, dtype=float)
    idx = np.round(np.asarray(r_peaks_s) * fs).astype(int)
    g = int(round(guard_s * fs))
    n = idx.size
    out = np.full(n, np.nan)
    for k in range(n):
        a = (idx[k - 1] if k > 0 else idx[k] - 4 * g) + g
        b = (idx[k + 1] if k < n - 1 else idx[k] + 4 * g) - g
        a, b = max(a, 0), min(b, ecg.size)
        seg = np.r_[ecg[a:max(idx[k] - g, a)], ecg[min(idx[k] + g + 1, b):b]]
        if seg.size < 10:
            continue
        m = np.median(seg)
        noise = 1.4826 * np.median(np.abs(seg - m))
        if noise > 0:
            out[k] = (ecg[idx[k]] - m) / noise
    return out


def find_cut_cycles(ecg: np.ndarray, fs: float, r_peaks_s: np.ndarray,
                    distinct: Optional[np.ndarray] = None):
    """Detect cycles cut in the middle by false R-peaks.

    Returns (cut_interval mask [n_rr], false_peak mask [n_peaks], ref_rr_s [n_rr]).
    """
    t = np.asarray(r_peaks_s, float)
    rr = np.diff(t)
    n = rr.size
    if distinct is None:
        distinct = peak_distinctness(ecg, fs, t)
    W = qrs_windows(ecg, fs, t)
    amp = np.nanmax(W, axis=1) - np.nanmin(W, axis=1)
    usable = (rr >= RR_MIN) & (rr <= RR_GAP)

    def ref_of(exclude):
        x = np.where(usable & ~exclude, rr, np.nan)
        return pd.Series(x).rolling(MED_WIN, center=True, min_periods=5).median() \
            .bfill().ffill().to_numpy()

    def scan(ref):
        cut = np.zeros(n, bool)
        false_pk = np.zeros(t.size, bool)
        short = rr < SPLIT_PART_MAX * ref
        cand = np.flatnonzero(short[:-1] & short[1:])
        last_end = -1
        for i in cand:
            if i <= last_end:
                continue
            for m in range(2, SPLIT_MAX_PARTS + 1):
                if i + m > n or not short[i:i + m].all():
                    break
                r = ref[i]
                s = rr[i:i + m].sum()
                if abs(s - r) > SPLIT_SUM_TOL * r:
                    continue
                a, b = i, i + m                        # outer peaks
                inner = np.arange(i + 1, i + m)
                if not (_corr(W[a], W[b]) >= SPLIT_CORR_MIN):
                    continue
                ref_amp = 0.5 * (amp[a] + amp[b])
                ref_d = np.nanmin([distinct[a], distinct[b]])
                ar = amp[inner] / ref_amp
                # clearly not a QRS: much smaller / much less distinct than the flanking
                # beats, or an artefact spike far larger
                unlike = (ar < SPLIT_AMP_BAND[0]) | (ar > SPLIT_AMP_BAND[1]) \
                    | (distinct[inner] < SPLIT_DIST_FRAC * ref_d)
                if unlike.all():
                    cut[i:i + m] = True
                    false_pk[inner] = True
                    last_end = i + m - 1
                    break
        return cut, false_pk

    ref = ref_of(np.zeros(n, bool))
    cut, _ = scan(ref)
    ref = ref_of(cut)                                   # reference without the cut pieces
    cut, false_pk = scan(ref)
    return cut, false_pk, ref


DROPOUT_NB = 5               # beats each side of a long pause
DROPOUT_SAME = (0.7, 1.43)   # after/before median RR in this band -> rhythm unchanged -> signal dropout


def signal_dropout(rr: np.ndarray) -> np.ndarray:
    """Long pauses (> RR_GAP) after which the rhythm resumes unchanged are signal dropouts;
    a real pause (syncope asystole) is followed by bradycardia, so it is kept.  A pause
    also needs DROPOUT_NB uninterrupted beats on both sides, otherwise it is no-ECG."""
    out = np.zeros(rr.size, bool)
    for i in np.flatnonzero(rr > RR_GAP):
        b = rr[max(i - DROPOUT_NB, 0):i]
        a = rr[i + 1:i + 1 + DROPOUT_NB]
        if b.size < DROPOUT_NB or a.size < DROPOUT_NB or (b > RR_GAP).any() or (a > RR_GAP).any():
            out[i] = True                 # no continuous rhythm on one side: no ECG
            continue
        q = np.median(a) / np.median(b)
        out[i] = DROPOUT_SAME[0] <= q <= DROPOUT_SAME[1]
    return out


def rr_table_cut(r_peaks_s: np.ndarray, cut: np.ndarray, ref_rr_s: np.ndarray,
                 distinct: Optional[np.ndarray] = None,
                 extra_invalid: Optional[np.ndarray] = None) -> pd.DataFrame:
    """One row per RR interval for the cut-in-middle rule.

    ``valid`` = not cut, not RR < RR_MIN (``double``), not a signal dropout
    (``gap``: RR > RR_GAP with the rhythm unchanged afterwards, see :func:`signal_dropout`).
    ``extra_invalid`` (e.g. an upstream QC mask) is recorded as ``upstream_raw`` but not used.
    """
    t = np.asarray(r_peaks_s, dtype=float)
    rr = np.diff(t)
    t0, t1 = t[:-1], t[1:]
    double = rr < RR_MIN
    gap = (rr > RR_GAP) & signal_dropout(rr)
    cut = np.asarray(cut, bool) & ~double & ~gap
    valid = ~(double | gap | cut)
    d_int = np.full(rr.size, np.nan) if distinct is None else np.fmin(distinct[:-1], distinct[1:])
    upstream = np.zeros(rr.size, bool) if extra_invalid is None else np.asarray(extra_invalid, bool)
    z = np.zeros(rr.size, bool)
    return pd.DataFrame(dict(
        t_s=0.5 * (t0 + t1), t_end_s=t1, rr_ms=rr * 1e3, hr_bpm=60.0 / rr,
        distinct=d_int, ref_rr_ms=ref_rr_s * 1e3, ratio_to_median=rr / ref_rr_s,
        bad_quality=z, upstream_raw=upstream, upstream_invalid=z, implausible=double | gap,
        double=double, gap=gap, cut=cut, ectopic=cut, valid=valid))


def reject_cut_peaks(ecg: np.ndarray, sampling_rate: float, r_peaks_s: np.ndarray,
                     polarity: int = 1, max_fs: float = REJECT_MAX_FS):
    """Drop false R-peaks that cut a cycle in the middle.

    Returns ``(accepted_r_peaks_s, info)``; ``info`` holds ``false_peaks_s``,
    ``false_peak_mask``, ``rr`` (:func:`rr_table_cut` on all peaks; ``rr.valid`` also
    flags RR < 50 ms and RR > 3 s) and ``distinct``.  ``polarity=-1`` for ECG whose R
    wave points down.  Above ``max_fs`` the rule runs on a 500 Hz polyphase copy.
    """
    r = np.asarray(r_peaks_s, float)
    x, _ = _fill_nan(polarity * np.asarray(ecg, float))
    fs = float(sampling_rate)
    if fs > max_fs:
        x, fs = downsample_signal(x, fs, DSHZ)
    dist = peak_distinctness(x, fs, r)
    cut, false_pk, ref = find_cut_cycles(x, fs, r, dist)
    rr = rr_table_cut(r, cut, ref, distinct=dist)
    return r[~false_pk], dict(false_peaks_s=r[false_pk], false_peak_mask=false_pk, rr=rr, distinct=dist)


# =============================================================================== evaluation
def match_peaks(ref_s: np.ndarray, det_s: np.ndarray, tol_s: float):
    """One-to-one nearest matching within +-tol_s (both inputs sorted).

    Returns (ref_matched mask, det_matched mask, dt = det - ref of matched pairs,
    index of the matched detection per reference peak, -1 if none).
    """
    ref_s, det_s = np.asarray(ref_s, float), np.asarray(det_s, float)
    j = np.clip(np.searchsorted(det_s, ref_s), 1, max(det_s.size - 1, 1))
    cand = np.clip(np.stack([j - 1, j], axis=1), 0, det_s.size - 1)
    d = np.abs(det_s[cand] - ref_s[:, None])
    k = cand[np.arange(ref_s.size), np.argmin(d, axis=1)]
    dk = np.abs(det_s[k] - ref_s)
    ok = dk <= tol_s
    used = np.zeros(det_s.size, bool)
    ref_m = np.zeros(ref_s.size, bool)
    pair_det = np.full(ref_s.size, -1)
    for i in np.argsort(dk):
        if ok[i] and not used[k[i]]:
            used[k[i]] = True
            ref_m[i] = True
            pair_det[i] = k[i]
    dt = det_s[pair_det[ref_m]] - ref_s[ref_m]
    return ref_m, used, dt, pair_det


def detection_scores(ref_s, det_s, tol_s, exclude_s: Optional[np.ndarray] = None) -> dict:
    """Se / PPV / F1 and timing error of ``det_s`` against ``ref_s`` (``exclude_s``: (n, 2) segments)."""
    ref_s, det_s = np.asarray(ref_s, float), np.asarray(det_s, float)
    if exclude_s is not None and len(exclude_s):
        def out(t):
            m = np.ones(t.size, bool)
            for a, b in np.asarray(exclude_s).reshape(-1, 2):
                m &= ~((t >= a) & (t <= b))
            return m
        ref_s, det_s = ref_s[out(ref_s)], det_s[out(det_s)]
    rm, dm, dt, _ = match_peaks(ref_s, det_s, tol_s)
    tp, fn, fp = int(rm.sum()), int((~rm).sum()), int((~dm).sum())
    return dict(n_ref=ref_s.size, n_det=det_s.size, tp=tp, fn=fn, fp=fp,
                se_pct=100 * tp / max(tp + fn, 1), ppv_pct=100 * tp / max(tp + fp, 1),
                f1_pct=100 * 2 * tp / max(2 * tp + fp + fn, 1),
                dt_mean_ms=1e3 * dt.mean() if dt.size else np.nan,
                dt_sd_ms=1e3 * dt.std() if dt.size else np.nan,
                dt_abs_p95_ms=1e3 * np.percentile(np.abs(dt), 95) if dt.size else np.nan)


if __name__ == '__main__':
    from pathlib import Path
    folder = Path(r'C:\Users\bjmiao\The Augustine Lab Dropbox\Benjie Miao\Benjie_Jonny\SSA_Benjie\DPcachedata\iso\14T_5378529_AP_Amy_Day2_g0')
    ecg_file = folder / 'nidq_ECG.npy'
    ecg = np.load(ecg_file)

    sampling_rate = 42372.8
    r_peaks_in_seconds, threshold = find_r_peaks(ecg, sampling_rate)
    # Preprocessed 500 Hz ECG, fs-aware GMM, false peaks removed:
    # ecg_f, _, fs_ds = preprocess_ecg(ecg, sampling_rate)
    # r_peaks_in_seconds, threshold = find_r_peaks(ecg_f, fs_ds, method="gmm_fs", reject=True)
    # Wavelet detector:
    # r_peaks_in_seconds, _ = find_r_peaks(ecg_f, fs_ds, method="wavelet", reject=True)

    total_time = len(ecg) / sampling_rate
    bpm = get_heart_rate(r_peaks_in_seconds, total_time, timebin = 1, temporal_smoothing_window = 3)
