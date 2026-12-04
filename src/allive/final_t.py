import numpy as np
import xarray as xr

from allive import track
from allive.stream import VALID_RANGE, height_range_km, invalid_mask
from allive.utc import utc_datetime

MAX_FIX_GAP_S = 300.0
SCAN_BEFORE_S = 90.0
SCAN_AFTER_S = 150.0
WIND_FILES = ("u.txt", "v.txt")
STAMPS = ("time", "integration_start_time", "integration_end_time")
MS_PER_S = 1000.0
VALID_T = VALID_RANGE["T.txt"]


def read_profiles(path):
    """(time, integration start, integration end, all in unix seconds, altitude in m, temperature in K as
    (time, altitude)) of a final temperature file, sorted by time with one profile per timestamp."""
    with xr.open_dataset(path, decode_times=False) as ds:
        offset = float(ds["time_offset"].values.ravel()[0])
        stamps = [offset + ds[name].values.astype(float) / MS_PER_S for name in STAMPS]
        altitude = ds["altitude"].values.astype(float)
        temperature = ds["temperature"].values.astype(float).reshape(stamps[0].size, altitude.size)
    _, index = np.unique(stamps[0], return_index=True)
    return *(stamp[index] for stamp in stamps), altitude, temperature[index]


def scan_times(parsed):
    """Unix seconds of the wind profiles of the live files, each of which marks a wind scan."""
    times = [parsed[name]["time"] for name in WIND_FILES if parsed.get(name) is not None]
    return np.concatenate(times) if times else np.empty(0)


def in_scans(start_s, end_s, scans_s):
    """True for the integration windows that overlap a wind scan, taken as SCAN_BEFORE_S before to
    SCAN_AFTER_S after the time of its wind profile."""
    return ((scans_s - SCAN_BEFORE_S <= end_s[:, None]) & (scans_s + SCAN_AFTER_S >= start_s[:, None])).any(1)


def interpolate_fixes(time_s, fixes):
    """(lon, lat) at the given times, interpolated along the fixes with unwrapped longitude; NaN outside the
    span of the fixes or more than MAX_FIX_GAP_S from the nearest fix."""
    if fixes is None:
        return np.full((2, time_s.size), np.nan)
    ft = fixes["time"]
    lon_deg = np.degrees(np.unwrap(np.radians(fixes["lon"])))
    lon = np.interp(time_s, ft, lon_deg, left=np.nan, right=np.nan)
    lat = np.interp(time_s, ft, fixes["lat"], left=np.nan, right=np.nan)
    above = np.clip(np.searchsorted(ft, time_s), 0, ft.size - 1)
    gap = np.minimum(np.abs(ft[above] - time_s), np.abs(ft[np.maximum(above - 1, 0)] - time_s))
    far = gap > MAX_FIX_GAP_S
    return np.where(far, np.nan, (lon + 180.0) % 360.0 - 180.0), np.where(far, np.nan, lat)


def final_curtain(path, fixes, scans_s, window=None):
    """(curtain of the final temperature file in the format of stream.build_curtain, counts of the profiles
    read and dropped in turns and in wind scans); profiles outside the (start, end) window in unix seconds are
    left out, positions come from the fixes. The curtain is None without a valid value."""
    time_s, start_s, end_s, altitude, temperature = read_profiles(path)
    inside = np.ones(time_s.size, bool) if window is None else (time_s >= window[0]) & (time_s <= window[1])
    turning = track.turning(time_s, fixes) | track.turning(end_s, fixes) if fixes is not None else False
    turned = inside & turning
    scanned = inside & ~turned & in_scans(start_s, end_s, scans_s)
    keep = inside & ~turned & ~scanned
    counts = {"read": time_s.size, "turns": int(turned.sum()), "scans": int(scanned.sum())}
    data = np.where(invalid_mask(temperature[keep], VALID_T), np.nan, temperature[keep])
    top = np.flatnonzero(np.isfinite(data).any(axis=0))
    if top.size == 0:
        return None, counts
    lon, lat = interpolate_fixes(time_s[keep], fixes)
    return ({"time": time_s[keep], "lon": lon, "lat": lat, "z": altitude[:top[-1] + 1],
             "dz": float(np.median(np.diff(altitude))), "data": data[:, :top[-1] + 1]}, counts)


def describe_final(curtain, counts):
    """One-line summary of the final temperature curtain."""
    dropped = f"{counts['turns']} flown in turns and {counts['scans']} in wind scans dropped"
    if curtain is None:
        return f"T final: {counts['read']} profiles read, {dropped}, no valid data"
    span = height_range_km(curtain)
    heights = f"valid {span[0]:.1f}-{span[1]:.1f} km" if span else "no valid level"
    positioned = int(np.isfinite(curtain["lon"] + curtain["lat"]).sum())
    return (f"T final: {counts['read']} profiles read, {curtain['time'].size} kept, {positioned} positioned, "
            f"{dropped}, {utc_datetime(curtain['time'][0]):%H:%M}-{utc_datetime(curtain['time'][-1]):%H:%M} "
            f"UTC, {heights}")
