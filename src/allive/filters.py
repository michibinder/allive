import numpy as np
from scipy import signal

from allive.track import GEOD

VERT_CUTOFF_KM = 15.0
RADIUS_KM = 300.0
RADIUS_HOURS = 4.0
RADIUS_CUTOFF_KM = 20.0
BW_ORDER = 5
MIN_FILTER_POINTS = 10
TP_FILTERS = {
    "butterworth": {"primes": lambda curtain, mark_s: vertical_primes(curtain["data"], curtain["dz"]),
                    "label": rf"$\mathbf{{T'}}$ ($\boldsymbol{{\lambda_z}} <$ {VERT_CUTOFF_KM:.0f} km)"},
    "leg-mean": {"primes": lambda curtain, mark_s: leg_mean_primes(curtain["data"], curtain["time"], mark_s),
                 "label": r"$\mathbf{T'}$ (leg mean removed)"},
    "radius": {"primes": lambda curtain, mark_s: vertical_primes(
                   radius_primes(curtain["data"], curtain["lon"], curtain["lat"], curtain["time"]),
                   curtain["dz"], RADIUS_CUTOFF_KM),
               "label": rf"$\mathbf{{T'}}$ ($\mathbf{{T}} - \overline{{\mathbf{{T}}}}_{{\mathbf{{r}}\,"
                        rf"\mathbf{{{RADIUS_KM:.0f}\,km}},\,{{\pm}}\mathbf{{{RADIUS_HOURS:.0f}\,h}}}}$, "
                        rf"$\boldsymbol{{\lambda_z}} <$ {RADIUS_CUTOFF_KM:.0f} km)"},
}
DEFAULT_TP_FILTER = next(iter(TP_FILTERS))


def vertical_primes(data, dz_m, cutoff_km=VERT_CUTOFF_KM):
    """T' of a (time, z) field: vertical Butterworth high-pass at cutoff_km, rounded to the precision of
    data; profiles with fewer than MIN_FILTER_POINTS values are blanked."""
    fs = 1.0 / (dz_m / 1000.0)
    b, a = signal.butter(BW_ORDER, (1.0 / cutoff_km) / (0.5 * fs), btype="high")
    primes = np.full(data.shape, np.nan)
    for row, profile in zip(primes, data):
        valid = ~np.isnan(profile)
        if valid.sum() >= MIN_FILTER_POINTS:
            mirrored = np.append(np.flip(profile[valid]), profile[valid])
            row[valid] = signal.filtfilt(b, a, mirrored)[valid.sum():].astype(data.dtype)
    return primes


def radius_primes(data, lon, lat, time_s):
    """T' of a (time, z) field: each value minus the mean of that height over all profiles within RADIUS_KM
    and RADIUS_HOURS of it (itself included); NaN with fewer than MIN_FILTER_POINTS values or no position."""
    located = np.isfinite(lon) & np.isfinite(lat)
    lon0, lat0 = np.where(located, lon, 0.0), np.where(located, lat, 0.0)
    row, column = np.indices((lon.size, lon.size))
    distance_m = GEOD.inv(lon0[row], lat0[row], lon0[column], lat0[column])[2]
    recent = np.abs(time_s[:, None] - time_s) <= RADIUS_HOURS * 3600.0
    near = ((distance_m <= RADIUS_KM * 1000.0) & recent & located[:, None] & located).astype(float)
    finite = np.isfinite(data)
    count = near @ finite
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (near @ np.where(finite, data, 0.0)) / count
    background = np.where(count >= MIN_FILTER_POINTS, mean, np.nan)
    return (data - background).astype(data.dtype)


def leg_mean_primes(data, time_s, mark_s):
    """T' of a (time, z) field: each value minus the mean profile of its leg, the curtain split at the
    marks (a profile at a mark starts the next leg); heights without values stay NaN."""
    leg = np.searchsorted(mark_s, time_s, side="right")
    primes = np.empty_like(data)
    for number in np.unique(leg):
        rows = leg == number
        primes[rows] = data[rows] - np.ma.masked_invalid(data[rows]).mean(axis=0).filled(np.nan)
    return primes
