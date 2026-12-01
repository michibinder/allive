import numpy as np
from scipy import signal

VERT_CUTOFF_KM = 15.0
HORIZ_CUTOFF_KM = 600.0
ASSUMED_SPEED_MS = 220.0
TIME_CUTOFF_S = HORIZ_CUTOFF_KM * 1000.0 / ASSUMED_SPEED_MS
BW_ORDER = 5
MIN_FILTER_POINTS = 10
TP_FILTERS = {
    "butterworth": {"primes": lambda curtain, mark_s: vertical_primes(curtain["data"], curtain["dz"]),
                    "label": rf"$\mathbf{{T'}}$ ($\boldsymbol{{\lambda_z}} <$ {VERT_CUTOFF_KM:.0f} km)"},
    "leg-mean": {"primes": lambda curtain, mark_s: leg_mean_primes(curtain["data"], curtain["time"], mark_s),
                 "label": r"$\mathbf{T'}$ (leg mean removed)"},
    "temporal": {"primes": lambda curtain, mark_s: temporal_primes(curtain["data"], curtain["time"]),
                 "label": rf"$\mathbf{{T'}}$ ($\boldsymbol{{\tau}} <$ {TIME_CUTOFF_S / 60.0:.0f} min, "
                          rf"$\boldsymbol{{\lambda_x}} \lesssim$ {HORIZ_CUTOFF_KM:.0f} km)"},
}
DEFAULT_TP_FILTER = next(iter(TP_FILTERS))


def highpass(values, cutoff_fraction):
    """Butterworth high-pass of a uniformly spaced finite 1-D array, cutoff as a fraction of the Nyquist
    frequency, the array mirrored in front of itself against edge effects."""
    b, a = signal.butter(BW_ORDER, cutoff_fraction, btype="high")
    mirrored = np.append(np.flip(values), values)
    return signal.filtfilt(b, a, mirrored)[values.size:]


def vertical_primes(data, dz_m):
    """T' of a (time, z) field: vertical Butterworth high-pass, cutoff VERT_CUTOFF_KM, rounded to the
    precision of data; profiles with fewer than MIN_FILTER_POINTS values are blanked."""
    fs = 1.0 / (dz_m / 1000.0)
    cutoff_fraction = (1.0 / VERT_CUTOFF_KM) / (0.5 * fs)
    primes = np.full(data.shape, np.nan)
    for row, profile in zip(primes, data):
        valid = ~np.isnan(profile)
        if valid.sum() >= MIN_FILTER_POINTS:
            row[valid] = highpass(profile[valid], cutoff_fraction).astype(data.dtype)
    return primes


def temporal_primes(data, time_s):
    """T' of a (time, z) field: temporal Butterworth high-pass at each height, cutoff TIME_CUTOFF_S, on a
    regular grid spanning each segment at about the median profile spacing; split at gaps longer than the
    cutoff, segments with fewer than MIN_FILTER_POINTS grid points stay NaN."""
    primes = np.full(data.shape, np.nan)
    if time_s.size < 2:
        return primes
    step = np.median(np.diff(time_s))
    for column, out in zip(data.T, primes.T):
        valid = np.flatnonzero(~np.isnan(column))
        gaps = np.flatnonzero(np.diff(time_s[valid]) > TIME_CUTOFF_S) + 1
        for segment in np.split(valid, gaps) if valid.size else ():
            times = time_s[segment]
            grid = np.linspace(times[0], times[-1], int(round((times[-1] - times[0]) / step)) + 1)
            if grid.size >= MIN_FILTER_POINTS:
                spacing = grid[1] - grid[0]
                filtered = highpass(np.interp(grid, times, column[segment]), 2.0 * spacing / TIME_CUTOFF_S)
                out[segment] = np.interp(times, grid, filtered).astype(data.dtype)
    return primes


def leg_mean_primes(data, time_s, mark_s):
    """T' of a (time, z) field: each value minus the mean profile of its leg, the curtain split at the
    marks (a profile at a mark starts the next leg); heights without values stay NaN."""
    leg = np.searchsorted(mark_s, time_s, side="right")
    primes = np.empty_like(data)
    for number in np.unique(leg):
        rows = leg == number
        primes[rows] = data[rows] - np.ma.masked_invalid(data[rows]).mean(axis=0).filled(np.nan)
    return primes
