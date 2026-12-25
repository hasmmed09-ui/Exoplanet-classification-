"""Turn a Kepler light curve into the model's input views.

These functions are a direct port of the notebook's preprocessing cells.
"""
import numpy as np
from scipy.ndimage import median_filter


# ---------------------------------------------------------------------------
# Global view (full orbit) and local view (zoom on the transit)
# ---------------------------------------------------------------------------
def process_global_view_2channel(lc, period, t0, bins=2001):
    """
    Extracts full orbit global view.
    Returns shape: (bins, 2) -> [Channel 0: Flux, Channel 1: Flux Uncertainty]
    """
    try:
        folded = lc.fold(period=period, epoch_time=t0)
        binned = folded.bin(time_bin_size=period / bins)
        # Ensure flux and flux_err are numpy arrays, not masked arrays
        flux = np.asarray(binned.flux.value)
        flux_err = np.asarray(binned.flux_err.value)
        if len(flux) < bins:
            flux = np.pad(flux, (0, bins - len(flux)), mode='edge')
            flux_err = np.pad(flux_err, (0, bins - len(flux_err)), mode='edge')
        else:
            flux = flux[:bins]
            flux_err = flux_err[:bins]
        # Normalize Flux
        med_flux = np.nanmedian(flux)
        mad_flux = np.nanmedian(np.abs(flux - med_flux))
        if mad_flux != 0:
            flux = (flux - med_flux) / (1.4826 * mad_flux)
        else:
            flux = flux - med_flux
        # Standardize Flux Errors
        flux_err = np.nan_to_num(flux_err)
        norm_e = np.max(flux_err)
        if norm_e > 0:
            flux_err = flux_err / norm_e
        flux = np.nan_to_num(flux)
        return np.stack([flux, flux_err], axis=-1)
    except Exception as e:
        print(f"    process_global_view_2channel failed: {e}")
        return None


def centered_time(time, period, t0):
    return ((np.asarray(time, dtype=float) - t0 + 0.5 * period) % period) - 0.5 * period


def half_window(duration_hr, period):
    return min(3.0 * max(duration_hr / 24.0, 0.02), 0.45 * period)


def bin_view(x, y, half, bins=201):
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) <= half)
    s = np.histogram(x[ok], bins=bins, range=(-half, half), weights=y[ok])[0]
    c = np.histogram(x[ok], bins=bins, range=(-half, half))[0]
    v = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    good = np.isfinite(v)
    if good.sum() < 0.5 * bins:
        return None
    idx = np.arange(bins)
    return np.interp(idx, idx[good], v[good])


def process_local_view_2channel(lc, period, t0, duration_hr, bins=201):
    try:
        half = half_window(duration_hr, period)
        x = centered_time(lc.time.value, period, t0)
        flux = bin_view(x, np.asarray(lc.flux.value, dtype=float), half, bins)
        ferr = bin_view(x, np.asarray(lc.flux_err.value, dtype=float), half, bins)
        if flux is None or ferr is None:
            return None
        flux = flux - np.median(flux)
        peak = np.max(np.abs(flux))
        if peak > 0:
            flux = flux / peak
        ferr = ferr / (np.max(ferr) + 1e-12)
        return np.stack([flux, ferr], axis=-1)
    except Exception as ex:
        print(f"    process_local_view_2channel failed: {ex}")
        return None


# ---------------------------------------------------------------------------
# Diagnostic views: odd/even, secondary eclipse, centroid
# ---------------------------------------------------------------------------
def extract_odd_even_views(time, flux, period, t0, duration_hr, depth_ppm, bins=201):
    half = half_window(duration_hr, period)
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    x = centered_time(time, period, t0)
    n = np.floor((time - t0 + 0.5 * period) / period).astype(int)
    odd = bin_view(x[n % 2 != 0], flux[n % 2 != 0], half, bins)
    even = bin_view(x[n % 2 == 0], flux[n % 2 == 0], half, bins)
    if odd is None or even is None:
        return np.zeros((bins, 2))
    base = np.median(np.concatenate([odd, even]))
    depth = max(depth_ppm * 1e-6, 1e-5)
    return np.clip(np.column_stack([odd - base, even - base]) / depth, -5, 5)


def extract_secondary_eclipse_view(time, flux, period, t0, duration_hr, depth_ppm, bins=201):
    half = half_window(duration_hr, period)
    x = centered_time(time, period, t0 + 0.5 * period)   # centered on orbital phase 0.5
    v = bin_view(x, np.asarray(flux, dtype=float), half, bins)
    if v is None:
        return np.zeros((bins, 1))
    depth = max(depth_ppm * 1e-6, 1e-5)
    return np.expand_dims(np.clip((v - np.median(v)) / depth, -5, 5), axis=-1)


def detrend_by_segment(time, v, gap=0.5):
    time = np.asarray(time, dtype=float)
    v = np.asarray(v, dtype=float).copy()
    cuts = np.where(np.diff(time) > gap)[0] + 1
    for seg in np.split(np.arange(len(time)), cuts):
        v[seg] -= np.nanmedian(v[seg])
    return v


def depth_and_err(x, f, core, lo, hi):
    inn = f[np.abs(x) < core]
    out = f[(np.abs(x) > lo) & (np.abs(x) < hi)]
    if len(inn) < 3 or len(out) < 10:
        return 0.0, 1.0
    d = np.mean(out) - np.mean(inn)
    e = np.std(out) * np.sqrt(1.0 / len(inn) + 1.0 / len(out)) + 1e-12
    return d, e


def diagnostic_features(lc, period, t0, dur_hr, srad, slogg):
    """Six scalar vetting statistics (appended to the catalog metadata)."""
    try:
        time = np.asarray(lc.time.value, dtype=float)
        flux = np.asarray(lc.flux.value, dtype=float)
        cx = np.asarray(lc.centroid_col.value, dtype=float)
        cy = np.asarray(lc.centroid_row.value, dtype=float)
        ok = np.isfinite(time) & np.isfinite(flux) & np.isfinite(cx) & np.isfinite(cy)
        time, flux, cx, cy = time[ok], flux[ok], cx[ok], cy[ok]
        dur = max(dur_hr / 24.0, 0.02)
        hi, lo, core = min(3.0 * dur, 0.45 * period), 0.75 * dur, 0.3 * dur
        x = centered_time(time, period, t0)
        n = np.floor((time - t0 + 0.5 * period) / period).astype(int)
        odd = (n % 2 != 0)
        d_pri, e_pri = depth_and_err(x, flux, core, lo, hi)
        d_o, e_o = depth_and_err(x[odd], flux[odd], core, lo, hi)
        d_e, e_e = depth_and_err(x[~odd], flux[~odd], core, lo, hi)
        odd_even = (d_o - d_e) / np.sqrt(e_o**2 + e_e**2)
        x2 = centered_time(time, period, t0 + 0.5 * period)
        d_s, e_s = depth_and_err(x2, flux, core, lo, hi)
        shift = np.hypot(detrend_by_segment(time, cx), detrend_by_segment(time, cy))
        d_c, e_c = depth_and_err(x, -shift, core, lo, hi)
        rho = 10 ** (slogg - 4.438) / srad                  # stellar density, solar units
        t_exp = 13.0 * (period / 365.25) ** (1 / 3) * rho ** (-1 / 3)   # expected duration, hours
        dur_ratio = np.log(max(dur_hr, 0.1) / t_exp)
        f = [odd_even, d_s / e_s, d_s / max(d_pri, 1e-6), d_c / e_c,
             np.log1p(max(d_pri / e_pri, 0.0)), dur_ratio]
        f = np.nan_to_num(np.array(f, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(f, -10, 10)
    except Exception as ex:
        print(f"    diagnostic_features failed: {ex}")
        return np.zeros(6, dtype=np.float32)


def process_centroid_views(time, cx, cy, period, t0, duration_hr, bins=201):
    half = half_window(duration_hr, period)
    time = np.asarray(time, dtype=float)
    shift = np.hypot(detrend_by_segment(time, cx), detrend_by_segment(time, cy))
    v = bin_view(centered_time(time, period, t0), shift, half, bins)
    if v is None:
        return np.zeros((bins, 1))
    v = v - np.median(v)
    peak = np.max(np.abs(v))
    if peak > 0:
        v = v / peak
    return np.expand_dims(v, axis=-1)


# ---------------------------------------------------------------------------
# Detrending
# ---------------------------------------------------------------------------
def detrend_median(lc, dur_hr, gap=0.5):
    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)
    trend = np.empty_like(flux)
    win = int(max(4 * dur_hr / 24.0, 0.75) / 0.0204) | 1   # odd window, in 30-minute cadences
    win = min(win, 999)
    cuts = np.where(np.diff(time) > gap)[0] + 1
    for seg in np.split(np.arange(len(time)), cuts):
        trend[seg] = median_filter(flux[seg], size=win, mode='nearest')
    trend = np.where(trend > 0, trend, 1.0)
    out = lc.copy()
    out.flux = lc.flux / trend
    out.flux_err = lc.flux_err / trend
    return out
