import datetime as dt
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import patheffects, pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import make_axes
from matplotlib.colors import LinearSegmentedColormap, from_levels_and_colors, to_rgba
from matplotlib.path import Path as OutlinePath

from allive import figure, ifs, levels, mars, paths, style
from allive.track import GEOD
from allive.utc import utc_now

DEFAULT_AREA = "85/-50/45/30"
DEFAULT_LAST_STEP = 240
NAME_PREFIX = "ifs_t1hPa"
MAP_PREFIX = "nawaves"
CHUNK_STEPS = 24
REQUEST_FIXED = {"type": "fc"}
HODO_GRID_DEG = 0.25
HODO_ML = {"levtype": "ml", "grid": f"{HODO_GRID_DEG}/{HODO_GRID_DEG}"}
KINDS = {
    "full": {"levelist": "1", "param": "130", "grid": "0.1/0.1", "truncation": "none", "intgrid": "O1280"},
    "t63": {"levelist": "1", "param": "130", "grid": "0.1/0.1", "truncation": "63", "intgrid": "O1280"},
    "uvz300": {"levelist": "300", "param": "129/131/132", "grid": "0.25/0.25"},
    "uv850": {"levelist": "850", "param": "131/132", "grid": "0.25/0.25"},
    "msl": {"levtype": "sfc", "param": "151", "grid": "0.25/0.25"},
    "full10": {"levelist": "10", "param": "130", "grid": "0.1/0.1", "truncation": "none", "intgrid": "O1280"},
    "t63_10": {"levelist": "10", "param": "130", "grid": "0.1/0.1", "truncation": "63", "intgrid": "O1280"},
    "uvz1": {"levelist": "1", "param": "129/131/132", "grid": "0.25/0.25"},
    "uv150": {"levelist": "150", "param": "131/132", "grid": "0.25/0.25"},
    "pv2": {"levtype": "pv", "levelist": "2000", "param": "129", "grid": "0.25/0.25"},
    "hodo_ml_tuv": {**HODO_ML, "levelist": mars.LEVELS_ML, "param": "130/131/132"},
    "hodo_ml_lnsp": {**HODO_ML, "levelist": "1", "param": "152"},
}
HODO_SURFACE = {**HODO_ML, "type": "an", "levelist": "1", "param": "129"}
HODO_SURFACE_NAME = "hodo_ml_z"
HODO_KINDS = ("hodo_ml_tuv", "hodo_ml_lnsp")
HODO_KIND = "hodographs"
HODO_LOCATIONS = (
    ("Svalbard", 78.2, 16.0), ("upstream Kiruna", 68.3, 11.5),
    ("Jan Mayen", 71.0, -8.3), ("upstream middle Norway", 64.0, 7.0),
    ("Iceland", 64.8, -18.0), ("upstream Jotunheimen", 61.6, 3.0),
)
HODO_RADIUS_KM = 50.0
MAP_PRODUCT = "maps"
HODO_PRODUCT = "hodographs"
BOX_STEP_DEG = 0.5
FULL_CIRCLE_DEG = 360.0
FRAME_PAD = 0.02
FRAME_CUTS = {DEFAULT_AREA: (49.0, 16.0)}
MAP_PACKAGES = ("cartopy", "imageio_ffmpeg")
DATASET_SUFFIXES = {"tp": "-tp.nc", "pl300": "-300hPa.nc", "low": "-msl850hPa.nc", "tp10": "-tp10hPa.nc",
                    "pl1": "-1hPa.nc", "tropo": "-2pvu-150hPa.nc", HODO_KIND: "-hodographs.nc"}
TP_LEVELS = {"tp": "1", "tp10": "10"}
HEIGHT_WIND_LEVELS = {"pl300": "300", "pl1": "1"}
HEIGHT_WIND_PARAMS = "129/131/132"
TP_ATTRS = {"long_name": "temperature perturbation T - T63", "units": "K"}
WIND_ATTRS = {"long_name": "wind speed", "units": "m s-1"}
MSL_ATTRS = {"long_name": "mean sea level pressure", "units": "hPa"}
TROPO_ATTRS = {"long_name": "height of the 2 PVU surface", "units": "km"}
WIND_COMPONENT_ATTRS = {"units": "m s-1"}
HEIGHT_ATTRS = {"long_name": "geopotential height", "units": "km"}
DAM_PER_M = 0.1
KM_PER_M = 0.001
HPA_PER_PA = 0.01
ENCODING = {"zlib": True, "complevel": 4, "dtype": "float32"}
TIME_FORMAT = "%a %d %b %Y %H UTC"
LABEL_MATH_FONT = "stix"
TP_LABEL = r"$T' = T - T_{63}$ / K"
MAP_LEVELS = (-16.0, -12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0,
              12.0, 16.0)
TP_CMAP = style.wave_bins_cmap(MAP_LEVELS)
TP_LINE_KW = {"linewidths": 0.2, "zorder": 2.5}
TP_LINE_SHADE = 0.7
LEVEL_NUDGE = 1e-6
WIND_LEVELS = tuple(float(v) for v in range(50, 71, 5))
WIND_CMAP = "Greys"
WIND_GREY_RANGE = (0.15, 0.95)
WIND_COLOURS = tuple(map(tuple, plt.get_cmap(WIND_CMAP)(np.linspace(*WIND_GREY_RANGE, len(WIND_LEVELS)))))
WIND_LABEL = r"300 hPa wind / m$\,$s$^{-1}$"
WIND_EXTEND_FRAC = 0.1
LOW_WIND_EXTEND_FRAC = 0.05
WIND_ZORDER = 0.5
LOW_WIND_LEVELS = tuple(float(v) for v in range(0, 37, 2))
LOW_WIND_ANCHORS = ("#EDEFD2", "#D7E9C3", "#BDE1BB", "#96D2B8", "#7CC7BA", "#63B3BD", "#55A3BE", "#6696C4",
                    "#6761A2", "#704B94", "#762C78")
LOW_WIND_OVER = "#5A1450"
LOW_WIND_COLOURS = (*map(tuple, LinearSegmentedColormap.from_list("low_wind", LOW_WIND_ANCHORS)(
    np.linspace(0.0, 1.0, len(LOW_WIND_LEVELS) - 1))), to_rgba(LOW_WIND_OVER))
TROPO_LEVELS = tuple(float(v) for v in range(3, 20))
TERRAIN_STOPS = ((0.0, "#2351b7"), (0.05, "#1175db"), (0.1, "#00acc4"), (0.22, "#0fce68"), (0.45, "#fefd98"),
                 (0.65, "peru"), (0.8, "sienna"), (1.0, "maroon"))
TROPO_RAMP = LinearSegmentedColormap.from_list("terrain", TERRAIN_STOPS)(
    np.linspace(0.0, 1.0, len(TROPO_LEVELS) - 1))
TROPO_COLOURS = tuple(map(tuple, (TROPO_RAMP[0], *TROPO_RAMP, TROPO_RAMP[-1])))
TROPO_LABEL = "2 PVU height / km"
TROPO_EXTEND_FRAC = 0.05
BARB_COLUMNS = 28
BARB_KW = {"length": 5.5, "linewidth": 0.5, "color": "black", "zorder": 3.5}
LOW_WIND_LABEL = r"850 hPa wind / m$\,$s$^{-1}$"
HEIGHT_300HPA_LABEL_DAM = 10
HEIGHT_300HPA_LINES_PER_LABEL = 4
HEIGHT_1HPA_LABEL_DAM = 40
HEIGHT_1HPA_LINES_PER_LABEL = 5
MSL_LABEL_HPA = 4
MSL_LINES_PER_LABEL = 2
LINE_WIDTHS_PT = (0.35, 0.7)
HEIGHT_LINE_WIDTHS_PT = (0.25, 0.5)
LINE_KW = {"colors": "black", "zorder": 3}
LINE_LABEL_KW = {"fmt": "%d", "fontsize": 7, "inline": False}
LABEL_HALO = [patheffects.withStroke(linewidth=2.0, foreground="white")]
OVERLAYS = {
    "tropo": {"bins": TROPO_LEVELS, "colours": TROPO_COLOURS, "label": TROPO_LABEL, "fill": "height",
              "extend": "both", "extendfrac": TROPO_EXTEND_FRAC, "lines": None, "barbs": ("u", "v")},
    "pl1": {"fill": None, "lines": "gh", "label_step": HEIGHT_1HPA_LABEL_DAM,
            "per_label": HEIGHT_1HPA_LINES_PER_LABEL, "widths": HEIGHT_LINE_WIDTHS_PT, "barbs": None},
    "low": {"bins": LOW_WIND_LEVELS, "colours": LOW_WIND_COLOURS, "label": LOW_WIND_LABEL, "fill": "ws",
            "extend": "max", "extendfrac": LOW_WIND_EXTEND_FRAC, "lines": "msl", "label_step": MSL_LABEL_HPA,
            "per_label": MSL_LINES_PER_LABEL, "widths": LINE_WIDTHS_PT, "barbs": None},
    "pl300": {"bins": WIND_LEVELS, "colours": WIND_COLOURS, "label": WIND_LABEL, "fill": "ws",
              "extend": "max", "extendfrac": WIND_EXTEND_FRAC, "lines": "gh",
              "label_step": HEIGHT_300HPA_LABEL_DAM, "per_label": HEIGHT_300HPA_LINES_PER_LABEL,
              "widths": HEIGHT_LINE_WIDTHS_PT, "barbs": None},
}
PANELS = (
    {"overlay": "tropo", "tp": None, "left": "2 PVU height, 150 hPa wind", "right": "init",
     "graticule": {"left": ["x", "y"]}},
    {"overlay": "pl1", "tp": "tp", "left": "1 hPa: T\N{PRIME}, z", "right": "valid",
     "graticule": {"right": ["x", "y"]}},
    {"overlay": "low", "tp": None, "left": "MSLP", "right": None,
     "graticule": {"bottom": "x", "left": ["x", "y"]}},
    {"overlay": "pl300", "tp": "tp10", "left": "10 hPa: T\N{PRIME} | 300 hPa: wind, z", "right": None,
     "graticule": {"bottom": "x", "right": ["x", "y"]}},
)
BAR_ROWS = (("top", ("tropo", "tp")), ("bottom", ("low", "pl300")))
COLUMNS = 2
FIGURE_WIDTH_IN = 17.8
MAP_WIDTH_FRACTION = 0.48
BAND_HEIGHT_IN = 0.6
GRID_SPACE = {"wspace": 0.0, "hspace": 0.0}
COLORBAR_HEIGHT_IN = 0.2
BAR_WIDTH_SHARE = 0.8
BAR_ASPECT = BAR_WIDTH_SHARE * FIGURE_WIDTH_IN * MAP_WIDTH_FRACTION / COLORBAR_HEIGHT_IN
BAR_PAD = 0.02
TEXT_PT = 13.0
MAP_RC = {"font.size": TEXT_PT, "axes.labelsize": TEXT_PT, "xtick.labelsize": TEXT_PT,
          "ytick.labelsize": TEXT_PT}
CORNER_INSET_PT = style.PANEL_LABEL_PAD_PT
GRATICULE_DEG = 10.0
GRATICULE_KW = {"linewidth": 0.4, "color": "0.4", "alpha": 0.7, "linestyle": "-", "x_inline": False,
                "y_inline": False, "rotate_labels": False, "xpadding": -CORNER_INSET_PT,
                "ypadding": -CORNER_INSET_PT, "zorder": 5}
GRATICULE_LABEL_STYLE = {"size": TEXT_PT, "color": "black", "path_effects": LABEL_HALO}
COAST_KW = {"resolution": "50m", "linewidth": 0.8, "color": "black", "zorder": 4}
OUTLINE_POINTS = 200
SETTLE_PASSES = 12
FIT_TOLERANCE_IN = 0.005
CORNER_ANCHORS = {"left": (0.0, 1.0), "right": (1.0, 1.0)}
MOVIE_FPS = 4
MOVIE_CRF = 26
MOVIE_KEYFRAME_FRAMES = 8
MOVIE_PRESET = "slow"
MOVIE_FILTER = ("pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white,scale=out_color_matrix=bt709:out_range=tv,"
                "format=yuv420p,"
                "setparams=colorspace=bt709:color_primaries=bt709:color_trc=iec61966-2-1:range=tv")


def map_spec():
    """Colour spec of the T' maps: the quicklook's T' spec with its own MAP_LEVELS, all labelled."""
    return {**figure.FIELDS["tp"], "cbar": TP_LABEL, "cmap": TP_CMAP, "levels": MAP_LEVELS,
            "clim": (MAP_LEVELS[0], MAP_LEVELS[-1]),
            "cbar_ticks": MAP_LEVELS, "cbar_format": "{x:g}"}


def level_colours(spec):
    """RGBA of the bin on the outer side of every level of the spec, darkened by TP_LINE_SHADE."""
    bounds = np.array(spec["levels"])
    outer = bounds + np.sign(bounds) * LEVEL_NUDGE
    colours = plt.get_cmap(spec["cmap"])(figure.colour_norm(spec)(outer))
    colours[:, :3] *= TP_LINE_SHADE
    return colours


def fill_colours(overlay):
    """Colormap and norm of an overlay fill: one opaque colour per bin between its bins, the first colour
    below and the last colour above them as its extend asks."""
    return from_levels_and_colors(overlay["bins"], overlay["colours"], extend=overlay["extend"])


def coloured_only(values, bounds):
    """values masked inside the white bin around zero of the bounds, so the fill shows what lies below."""
    low, high = max(b for b in bounds if b < 0), min(b for b in bounds if b > 0)
    return np.ma.masked_where((values >= low) & (values < high), values)


def import_cartopy():
    """The cartopy crs module the maps need, or exit with the install hint."""
    mars.require_packages(("cartopy",), "maps")
    import cartopy.crs as ccrs
    return ccrs


def area_bounds(area):
    """West, east, south and north edge in degrees of a N/W/S/E area text."""
    north, west, south, east = (float(v) for v in area.split("/"))
    return west, east, south, north


def rectangle_outline(bounds):
    """Closed polygon (x, y) along the four edges of a (x0, x1, y0, y1) rectangle, OUTLINE_POINTS per edge."""
    x0, x1, y0, y1 = bounds
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return OutlinePath(corners).interpolated(OUTLINE_POINTS).vertices


def centre_longitude(area):
    """Middle longitude in degrees of an area."""
    west, east = area_bounds(area)[:2]
    return (west + east) / 2.0


def map_frame(area):
    """Polar stereographic projection centred on the area and its frame (x0, x1, y0, y1): the area's
    bounding rectangle, its bottom and right edge cut to FRAME_CUTS (bottom latitude, corner longitude)."""
    ccrs = import_cartopy()
    centre = centre_longitude(area)
    projection = ccrs.NorthPolarStereo(central_longitude=centre)
    ring = rectangle_outline(area_bounds(area))
    xy = projection.transform_points(ccrs.PlateCarree(), ring[:, 0], ring[:, 1])
    x0, x1, y0, y1 = xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()
    if area in FRAME_CUTS:
        bottom_lat, corner_lon = FRAME_CUTS[area]
        cut = projection.transform_points(ccrs.PlateCarree(), np.array([centre, corner_lon]),
                                          np.array([bottom_lat, bottom_lat]))
        y0 = max(y0, cut[0, 1])
        x1 = min(x1, cut[1, 0] * y0 / cut[1, 1])
    return projection, (x0, x1, y0, y1)


def box_bounds(area, grid_step):
    """West, east, south and north edge in degrees of the box covering the map frame, rounded outward; up to
    90 N and the full circle with the pole inside the frame; exit if the frame crosses the antimeridian."""
    ccrs = import_cartopy()
    projection, frame = map_frame(area)
    ring = rectangle_outline(frame)
    lonlat = ccrs.PlateCarree().transform_points(projection, ring[:, 0], ring[:, 1])
    south, north = mars.round_outward(lonlat[:, 1].min(), lonlat[:, 1].max(), BOX_STEP_DEG)
    if frame[0] <= 0.0 <= frame[1] and frame[2] <= 0.0 <= frame[3]:
        north, west, east = 90.0, -180.0, 180.0 - grid_step
    else:
        centre = centre_longitude(area)
        unwrapped = centre + (lonlat[:, 0] - centre + 180.0) % FULL_CIRCLE_DEG - 180.0
        if unwrapped.min() < -180.0 or unwrapped.max() > 180.0:
            raise SystemExit(f"the map frame of area {area} crosses the antimeridian, which is not supported")
        west, east = mars.round_outward(unwrapped.min(), unwrapped.max(), BOX_STEP_DEG)
    return west, east, south, north


def download_box(area, grid_step):
    """MARS area N/W/S/E text of box_bounds."""
    west, east, south, north = box_bounds(area, grid_step)
    return mars.area_text(north, west, south, east)


def maps_config(base, area, last_step):
    """mars-style config of the maps of one run: steps 0 to the grid step at or after last_step in chunks of
    CHUNK_STEPS consecutive steps, up to MAX_PARALLEL requests at once."""
    steps = ifs.forecast_steps(0, last_step)
    groups = [steps[i:i + CHUNK_STEPS] for i in range(0, len(steps), CHUNK_STEPS)]
    bounds = [(group[0], group[-1]) for group in groups]
    return {
        "name": f"{NAME_PREFIX}_{area.replace('/', '_')}",
        "outdir": str(paths.ifs_dir()),
        "base": base.isoformat(timespec="minutes"),
        "steps": steps,
        "step_chunks": bounds,
        "area": area,
        "parallel": min(len(bounds) * len(KINDS), mars.MAX_PARALLEL),
    }


def hodograph_area():
    """MARS area N/W/S/E text of the HODO_LOCATIONS plus HODO_RADIUS_KM (in longitude at the northernmost
    one), rounded outward to the HODO_GRID_DEG grid."""
    lats, lons = np.array([(lat, lon) for _, lat, lon in HODO_LOCATIONS]).T
    margin_lat = np.degrees(HODO_RADIUS_KM / (levels.EARTH_RADIUS * KM_PER_M))
    margin_lon = margin_lat / np.cos(np.radians(lats.max()))
    south, north = mars.round_outward(lats.min() - margin_lat, lats.max() + margin_lat, HODO_GRID_DEG)
    west, east = mars.round_outward(lons.min() - margin_lon, lons.max() + margin_lon, HODO_GRID_DEG)
    return mars.area_text(north, west, south, east)


def map_requests(cfg):
    """The (request, target) pairs of a run: per step chunk every kind of KINDS (T and T63 of 1 and 10 hPa,
    z, u, v of 1 and 300 hPa, u, v of 150 and 850 hPa, z of the 2 PVU surface, mean sea level pressure),
    each on the box that covers the map frame, and t, u, v on the 137 model levels and the surface pressure on
    the hodograph area, plus once the surface geopotential there."""
    stem = mars.file_stem(cfg)
    common = {**mars.request_common(cfg, "pl"), **REQUEST_FIXED}
    requests = [
        ({**common, **kind, "step": mars.step_list(chunk),
          "area": hodograph_area() if name in HODO_KINDS
          else download_box(cfg["area"], float(kind["grid"].split("/")[0]))},
         f"{stem}-{name}-s{a:03d}-{b:03d}.grb")
        for (a, b), chunk in zip(cfg["step_chunks"], mars.chunk_steps(cfg))
        for name, kind in KINDS.items()
    ]
    surface = {**common, **HODO_SURFACE, "area": hodograph_area()}
    return requests + [(surface, f"{stem}-{HODO_SURFACE_NAME}.grb")]


def kind_targets(requests, **keywords):
    """The GRIB targets of the requests that have all the given keyword values."""
    return [target for req, target in requests if all(req.get(k) == v for k, v in keywords.items())]


def dataset_files(cfg):
    """Paths of the converted netcdf files of a run by DATASET_SUFFIXES name."""
    return dict(zip(DATASET_SUFFIXES, mars.netcdf_files(cfg, DATASET_SUFFIXES.values())))


def read_fields(requests, window, **keywords):
    """The fields of the matching GRIB files as one dataset over time, latitude and longitude."""
    return mars.merged_records(kind_targets(requests, **keywords), *window).reset_coords(drop=True)


def tidy(ds):
    """The dataset with longitudes -180..180 and latitudes ascending, as (time, ..., latitude, longitude)."""
    return mars.normalize_longitude(ds).sortby("latitude").transpose("time", ..., "latitude", "longitude")


def labelled(array, **attrs):
    """The array without the attributes it inherited from the GRIB fields, with the given ones."""
    return array.drop_attrs(deep=False).assign_attrs(**attrs)


def wind_speed(ds):
    """Wind speed (m/s) of the u and v of a dataset."""
    return labelled(np.hypot(ds["u"], ds["v"]), **WIND_ATTRS)


def perturbation(requests, window, level):
    """Dataset with tp = T - T63 (K) of a pressure level in hPa."""
    full, t63 = xr.align(read_fields(requests, window, levelist=level, truncation="none")["t"],
                         read_fields(requests, window, levelist=level, truncation="63")["t"], join="exact")
    return xr.Dataset({"tp": labelled(full - t63, **TP_ATTRS)})


def height_wind(requests, window, level):
    """Dataset with the geopotential height (dam) and the wind speed (m/s) of a pressure level in hPa."""
    ds = read_fields(requests, window, levelist=level, param=HEIGHT_WIND_PARAMS)
    return xr.Dataset({
        "gh": labelled(ds["z"] / levels.GRAVITY * DAM_PER_M, long_name="geopotential height", units="dam"),
        "ws": wind_speed(ds),
    })


def tropopause(requests, window):
    """Dataset with the height of the 2 PVU surface (km) and the 150 hPa wind components (m/s)."""
    z, wind = xr.align(read_fields(requests, window, levtype="pv")["z"],
                       read_fields(requests, window, levelist="150"), join="exact")
    return xr.Dataset({
        "height": labelled(z / levels.GRAVITY * KM_PER_M, **TROPO_ATTRS),
        "u": labelled(wind["u"], long_name="eastward wind", **WIND_COMPONENT_ATTRS),
        "v": labelled(wind["v"], long_name="northward wind", **WIND_COMPONENT_ATTRS),
    })


def location_masks(ds):
    """Boolean (location, latitude, longitude) mask of the grid points of a dataset within HODO_RADIUS_KM of
    each of the HODO_LOCATIONS (great circle)."""
    lon, lat = np.meshgrid(ds["longitude"].values, ds["latitude"].values)
    masks = [GEOD.inv(np.full_like(lon, place_lon), np.full_like(lat, place_lat), lon, lat)[2]
             <= HODO_RADIUS_KM / KM_PER_M for _, place_lat, place_lon in HODO_LOCATIONS]
    return xr.DataArray(np.array(masks), dims=("location", "latitude", "longitude"),
                        coords={"location": [name for name, _, _ in HODO_LOCATIONS],
                                "latitude": ds["latitude"], "longitude": ds["longitude"]})


def location_boxes(masks):
    """Per location the latitude and longitude index slices of the smallest box that holds its mask points."""
    boxes = []
    for mask in masks.values:
        (rows, columns) = (np.flatnonzero(mask.any(axis=axis)) for axis in (1, 0))
        boxes.append({name: slice(index[0], index[-1] + 1)
                      for name, index in (("latitude", rows), ("longitude", columns))})
    return boxes


def box_profile(record, surface, weights, box, ml_coeff):
    """Dataset of u, v (m/s) and height (km) over (time, level) of a valid-time record, each the weighted mean
    within an index box (surface geopotential from its box), the levels lowest first."""
    ds = levels.normalize(record.rename({"hybrid": "level"}).isel(**box).load())
    ds["z"] = xr.full_like(ds["t"], np.nan)
    ds["z"].values[:, 0] = surface.isel(**box).values
    ds = levels.compute_z_level(ds, levels.half_level_pressure(ds, ml_coeff))
    fields = xr.Dataset({"u": ds["u"], "v": ds["v"], "height": ds["geop_height"] * KM_PER_M})
    mean = fields.map(lambda field: xr.dot(field, weights, dim=("latitude", "longitude")) / weights.sum())
    return mean.isel(level=slice(None, None, -1))


def hodograph_profiles(records, surface):
    """Dataset of u, v (m/s) and height (km) over (time, location, level) from valid-time records of t, u, v
    and lnsp on the model levels and the surface geopotential, each the mean over the grid points within
    HODO_RADIUS_KM of a location; only one record and one location's index box are in memory at a time."""
    masks = location_masks(surface)
    boxes, ml_coeff = location_boxes(masks), levels.coefficients()
    profiles = []
    for record in records:
        record = tidy(record)
        profiles.append(xr.concat([
            box_profile(record, surface, masks.isel(location=k, **box).astype(float), box, ml_coeff)
            for k, box in enumerate(boxes)], dim="location"))
    ds = xr.concat(profiles, dim="time").assign_coords(location=masks["location"])
    ds = ds.transpose("time", "location", "level")
    return xr.Dataset({"u": labelled(ds["u"], long_name="eastward wind", **WIND_COMPONENT_ATTRS),
                       "v": labelled(ds["v"], long_name="northward wind", **WIND_COMPONENT_ATTRS),
                       "height": labelled(ds["height"], **HEIGHT_ATTRS)})


def hodograph_records(requests, window):
    """Lazy valid-time records of the model-level t, u, v and lnsp, one chunk's GRIB files at a time."""
    for tuv, lnsp in zip(*(kind_targets(requests, **KINDS[name]) for name in HODO_KINDS)):
        yield from mars.valid_time_records([tuv, lnsp], window)


def convert(cfg, requests):
    """Write every dataset of DATASET_SUFFIXES to netcdf: T - T63 of 1 and 10 hPa, geopotential height and
    wind speed of 1 and 300 hPa, mean sea level pressure with the 850 hPa wind speed, the 2 PVU height
    with the 150 hPa wind, and the wind and height profiles on the model levels at the hodograph locations."""
    window = mars.announce_conversion(cfg)
    msl, low = xr.align(read_fields(requests, window, levtype="sfc")["msl"],
                        read_fields(requests, window, levelist="850"), join="exact")
    surface = tidy(read_fields(requests, window, **HODO_SURFACE)["z"]).isel(time=0, hybrid=0)
    datasets = {
        **{name: perturbation(requests, window, level) for name, level in TP_LEVELS.items()},
        **{name: height_wind(requests, window, level) for name, level in HEIGHT_WIND_LEVELS.items()},
        "low": xr.Dataset({"msl": labelled(msl * HPA_PER_PA, **MSL_ATTRS), "ws": wind_speed(low)}),
        "tropo": tropopause(requests, window),
        HODO_KIND: hodograph_profiles(hodograph_records(requests, window), surface),
    }
    for name, target in dataset_files(cfg).items():
        ds = datasets[name] if name == HODO_KIND else tidy(datasets[name])
        mars.write_netcdf(ds, target, {v: ENCODING for v in ds})


def dataset_current(cfg, requests):
    """True if all netcdf files hold exactly the configured valid times and are newer than the GRIBs."""
    targets = dataset_files(cfg).values()
    if not all(target.exists() for target in targets):
        return False
    newest = max((os.path.getmtime(t) for _, t in requests if os.path.exists(t)), default=0.0)
    expected = np.datetime64(mars.base_time(cfg)) + np.array(cfg["steps"]).astype("timedelta64[h]")
    for target in targets:
        if os.path.getmtime(target) < newest:
            return False
        with xr.open_dataset(target) as ds:
            if ds["time"].size != expected.size or not bool((ds["time"].values == expected).all()):
                return False
    return True


def projected_grid(lon, lat, projection):
    """Projection coordinates (x, y), each of shape (lat, lon), of the grid of the lon and lat vectors."""
    ccrs = import_cartopy()
    xy = projection.transform_points(ccrs.PlateCarree(), *np.meshgrid(lon, lat))
    return xy[..., 0], xy[..., 1]


def inside_frame(x, y, frame):
    """Mask of the projected points (x, y) inside the frame plus FRAME_PAD of its size."""
    pad = FRAME_PAD * max(frame[1] - frame[0], frame[3] - frame[2])
    return (x >= frame[0] - pad) & (x <= frame[1] + pad) & (y >= frame[2] - pad) & (y <= frame[3] + pad)


def wrap_columns(values, lon):
    """values and lon with the first column repeated at the end when the longitudes span the full circle."""
    step = float(lon[1] - lon[0])
    if lon[-1] - lon[0] + step < FULL_CIRCLE_DEG - step / 2.0:
        return values, lon
    from cartopy.util import add_cyclic_point
    return add_cyclic_point(values, coord=lon)


def line_levels(low, high, label_step, per_label):
    """Levels of per_label lines per label_step between low and high, and the labelled ones (the multiples of
    label_step)."""
    k = np.arange(int(np.ceil(low * per_label / label_step)),
                  int(np.floor(high * per_label / label_step)) + 1)
    values = k * label_step / per_label
    return values, values[k % per_label == 0]


def fit_width(fig, panels):
    """Lay the figure out and change its width until the aspect-locked maps of a row fill their cells (up to
    SETTLE_PASSES times, to within FIT_TOLERANCE_IN)."""
    for _ in range(SETTLE_PASSES):
        fig.draw_without_rendering()
        width, height = fig.get_size_inches()
        change = 0.0
        for ax in panels[:COLUMNS]:
            cell, used = ax.get_position(original=True), ax.get_position()
            room = (cell.height - used.height) * used.width / used.height
            change += (used.width - cell.width + room) * width
        if abs(change) < FIT_TOLERANCE_IN:
            return
        fig.set_size_inches(width + change, height)


def map_panel(fig, cell, projection, frame, area, graticule_labels):
    """Map axes of the frame in a grid cell with coastlines and the graticule, labelled on the given edges."""
    ccrs = import_cartopy()
    ax = fig.add_subplot(cell, projection=projection)
    ax.set_xlim(frame[0], frame[1])
    ax.set_ylim(frame[2], frame[3])
    ax.coastlines(**COAST_KW)
    west, east, south, north = box_bounds(area, 0.0)
    gl = ax.gridlines(draw_labels=graticule_labels, crs=ccrs.PlateCarree(),
                      xlocs=figure.step_ticks(west, east, GRATICULE_DEG),
                      ylocs=figure.step_ticks(south, north, GRATICULE_DEG), **GRATICULE_KW)
    gl.xlabel_style, gl.ylabel_style = dict(GRATICULE_LABEL_STYLE), dict(GRATICULE_LABEL_STYLE)
    return ax


def add_bar(fig, cax, name, spec, location):
    """Colorbar of a bar row entry in cax: the T' bar for "tp", else the fill of the named overlay."""
    if name == "tp":
        figure.add_colorbar(cax, spec, location=location)
        return
    overlay = OVERLAYS[name]
    cmap, norm = fill_colours(overlay)
    fig.colorbar(ScalarMappable(norm, cmap), cax=cax, location=location, extend=overlay["extend"],
                 extendfrac=overlay["extendfrac"], label=overlay["label"], ticks=overlay["bins"],
                 format="{x:g}")


def build_figure(tp_grids, area, spec, projection, frame, base):
    """Figure of the four panels with a T' mesh (see-through in its white bin) in the panels that have one,
    a colourbar attached above each top panel and below each bottom one (each with its own colormap and
    norm) and the corner labels; returns the figure, panels, meshes by panel and corner labels by panel."""
    ccrs = import_cartopy()
    map_height = FIGURE_WIDTH_IN * MAP_WIDTH_FRACTION * (frame[3] - frame[2]) / (frame[1] - frame[0])
    fig = plt.figure(layout="constrained", dpi=figure.DPI,
                     figsize=(FIGURE_WIDTH_IN, 2 * (BAND_HEIGHT_IN + map_height)))
    grid = fig.add_gridspec(len(BAR_ROWS), COLUMNS, **GRID_SPACE)
    panels = [map_panel(fig, grid[k // COLUMNS, k % COLUMNS], projection, frame, area, p["graticule"])
              for k, p in enumerate(PANELS)]
    meshes = {}
    for k, (ax, panel) in enumerate(zip(panels, PANELS)):
        if panel["tp"]:
            first = coloured_only(tp_grids[panel["tp"]].isel(time=0).values, spec["levels"])
            meshes[k] = ax.pcolormesh(tp_grids[panel["tp"]]["longitude"], tp_grids[panel["tp"]]["latitude"],
                                      first, shading="nearest", transform=ccrs.PlateCarree(),
                                      cmap=spec["cmap"], norm=figure.colour_norm(spec), rasterized=True,
                                      zorder=1)
    for k, (location, names) in enumerate(BAR_ROWS):
        caxes = [make_axes(ax, location=location, shrink=BAR_WIDTH_SHARE, aspect=BAR_ASPECT, pad=BAR_PAD)[0]
                 for ax in panels[k * COLUMNS:(k + 1) * COLUMNS]]
        for cax, name in zip(caxes, names):
            add_bar(fig, cax, name, spec, location)
        fig.align_xlabels(caxes)
    corners = [[style.add_corner_label(ax, text, x=CORNER_ANCHORS[side][0], y=CORNER_ANCHORS[side][1],
                                       inset_pt=CORNER_INSET_PT)
                for side, text in (("left", panel["left"]), ("right", right_text(panel["right"], base, 0)))
                if text]
               for ax, panel in zip(panels, PANELS)]
    for label in (label for labels in corners for label in labels):
        label.set_math_fontfamily(LABEL_MATH_FONT)
    return fig, panels, meshes, corners


def drop_hidden_labels(lines, ax, corners, renderer):
    """Remove the contour labels that are not fully inside the axes or overlap a corner label's box."""
    boxes = [figure.text_box(corner, renderer) for corner in corners]
    for k in reversed(range(len(lines.labelTexts))):
        if not figure.fits(lines.labelTexts[k].get_window_extent(renderer), ax.bbox, boxes):
            lines.labelTexts.pop(k).remove()
            del lines.labelCValues[k]
            del lines.labelXYs[k]


def overlay_layer(path, overlay, projection, frame):
    """Projected grid of a panel's netcdf file with the fill field (NaN outside the frame) and its bins and
    colours, the line field and levels, the labelled ones and widths, and the wind components of the barbs,
    each only where the overlay has them."""
    with xr.open_dataset(path) as opened:
        ds = opened.load()
    lon = ds["longitude"].values
    wrapped = wrap_columns(ds[overlay["fill"] or overlay["lines"]].values[0], lon)[1]
    x, y = projected_grid(wrapped, ds["latitude"].values, projection)
    outside = ~inside_frame(x, y, frame)
    layer = {"x": x, "y": y, "fill": None, "lines": None, "barbs": None}
    if overlay["fill"]:
        fill = wrap_columns(ds[overlay["fill"]].values, lon)[0]
        layer["fill"] = {"values": np.where(outside, np.nan, fill), "bins": overlay["bins"],
                         "colours": fill_colours(overlay), "extend": overlay["extend"]}
    if overlay["lines"]:
        lines = np.where(outside, np.nan, wrap_columns(ds[overlay["lines"]].values, lon)[0])
        values, labelled = line_levels(float(np.nanmin(lines)), float(np.nanmax(lines)),
                                       overlay["label_step"], overlay["per_label"])
        thin, thick = overlay["widths"]
        layer["lines"] = {"field": lines, "levels": values, "labelled": labelled,
                          "widths": np.where(np.isin(values, labelled), thick, thin)}
    if overlay["barbs"]:
        layer["barbs"] = barb_grid(ds, overlay["barbs"], projection, frame)
    return layer


def barb_grid(ds, components, projection, frame):
    """Map coordinates (x, y) of BARB_COLUMNS regular cell centres across the frame, and the wind components
    of the dataset at them for all times (bilinear), rotated to map directions; returns x, y, u, v."""
    ccrs = import_cartopy()
    rows = round(BARB_COLUMNS * (frame[3] - frame[2]) / (frame[1] - frame[0]))
    centres = [np.linspace(low, high, n, endpoint=False) + (high - low) / n / 2.0
               for low, high, n in ((frame[0], frame[1], BARB_COLUMNS), (frame[2], frame[3], rows))]
    x, y = np.meshgrid(*centres)
    lonlat = ccrs.PlateCarree().transform_points(projection, x, y)
    points = {"longitude": xr.DataArray(lonlat[..., 0], dims=("row", "column")),
              "latitude": xr.DataArray(lonlat[..., 1], dims=("row", "column"))}
    u, v = (ds[c].interp(**points).transpose("time", "row", "column").values for c in components)
    lon, lat = (np.broadcast_to(lonlat[..., k], u.shape) for k in (0, 1))
    u, v = (a.reshape(u.shape) for a in projection.transform_vectors(
        ccrs.PlateCarree(), *(a.reshape(u.shape[0], -1) for a in (lon, lat, u, v))))
    return x, y, u, v


def tp_layer(tp, spec, projection):
    """Projected grid, T' values, line levels and line colours of a T' array for its contour lines."""
    x, y = projected_grid(wrap_columns(tp.values[0], tp["longitude"].values)[1], tp["latitude"].values,
                          projection)
    return {"x": x, "y": y, "values": tp.values, "lon": tp["longitude"].values, "levels": spec["levels"],
            "colours": level_colours(spec)}


def draw_overlay(ax, layer, i, corners, renderer):
    """The fill, the black lines and the wind barbs of time i of a panel (each where it has them),
    contoured in map coordinates, line labels kept only where fully visible; returns the artists."""
    artists = []
    if layer["fill"]:
        fill = layer["fill"]
        cmap, norm = fill["colours"]
        artists.append(ax.contourf(layer["x"], layer["y"], fill["values"][i], levels=fill["bins"], cmap=cmap,
                                   norm=norm, extend=fill["extend"], zorder=WIND_ZORDER))
    if layer["lines"]:
        lines = layer["lines"]
        contours = ax.contour(layer["x"], layer["y"], lines["field"][i], levels=lines["levels"],
                              linewidths=lines["widths"], **LINE_KW)
        for label in ax.clabel(contours, levels=lines["labelled"], **LINE_LABEL_KW):
            label.set_path_effects(LABEL_HALO)
        drop_hidden_labels(contours, ax, corners, renderer)
        artists.append(contours)
    if layer["barbs"]:
        x, y, u, v = layer["barbs"]
        artists.append(ax.barbs(x, y, u[i], v[i], **BARB_KW))
    return artists


def draw_panel(ax, layers, i, corners, renderer):
    """The T' lines (where the panel has a T' layer) and the overlay of time i of a panel; returns the
    artists."""
    artists = draw_overlay(ax, layers["overlay"], i, corners, renderer)
    tp = layers["tp"]
    if tp:
        artists.append(ax.contour(tp["x"], tp["y"], wrap_columns(tp["values"][i], tp["lon"])[0],
                                  levels=tp["levels"], colors=tp["colours"], **TP_LINE_KW))
    return artists


def right_text(kind, base, step, time_format=TIME_FORMAT):
    """Text of a panel's top-right label: the run's initialisation time, the valid time of a step, or none."""
    texts = {"init": f"init {base:{time_format}}", "valid": valid_text(base, step, time_format), None: ""}
    return texts[kind]


def valid_text(base, step, time_format=TIME_FORMAT):
    """Valid time and lead time of a step of the run."""
    return f"{base + dt.timedelta(hours=step):{time_format}} (+{step:03d} h)"


def map_stamp(base, area, product=MAP_PRODUCT):
    """File stem shared by the folder and the movie of a product of a run, with the area unless it is the
    default and the product name unless it is the maps."""
    suffix = "" if area == DEFAULT_AREA else "_" + area.replace("/", "_")
    prefix = MAP_PREFIX if product == MAP_PRODUCT else f"{MAP_PREFIX}_{product}"
    return f"{prefix}_{base:%Y%m%d_%H}{suffix}"


def map_file(base, area, step, product=MAP_PRODUCT):
    """Path of the PNG of one step of a product of a run."""
    stamp = map_stamp(base, area, product)
    return paths.figure_dir() / product / stamp / f"{stamp}_{step:03d}h.png"


def draw_maps(cfg, datasets):
    """One PNG per time of the netcdf files, from one figure whose T' meshes, overlays and valid-time
    label are updated per step; returns the paths."""
    base = mars.base_time(cfg)
    tps = {}
    for name in TP_LEVELS:
        with xr.open_dataset(datasets[name]) as opened:
            tps[name] = opened["tp"].load()
    projection, frame = map_frame(cfg["area"])
    spec = map_spec()
    layers = [{"overlay": overlay_layer(datasets[p["overlay"]], OVERLAYS[p["overlay"]], projection, frame),
               "tp": tp_layer(tps[p["tp"]], spec, projection) if p["tp"] else None} for p in PANELS]
    steps = ((tps["tp"]["time"].values - np.datetime64(base)) / np.timedelta64(1, "h")).astype(int)

    outputs, artists = [], []
    with plt.style.context([style.STYLE_SHEET, MAP_RC]):
        fig, panels, meshes, corners = build_figure(tps, cfg["area"], spec, projection, frame, base)
        try:
            fit_width(fig, panels)
            renderer = figure.freeze_layout(fig, SETTLE_PASSES)
            for i, step in enumerate(steps):
                for artist in artists:
                    artist.remove()
                artists = []
                for k, (ax, panel) in enumerate(zip(panels, PANELS)):
                    if k in meshes:
                        meshes[k].set_array(coloured_only(tps[panel["tp"]].values[i], spec["levels"]))
                    if panel["right"] == "valid":
                        corners[k][-1].set_text(valid_text(base, int(step)))
                    artists += draw_panel(ax, layers[k], i, corners[k], renderer)
                outputs.append(map_file(base, cfg["area"], int(step)))
                figure.save_atomic(fig, outputs[-1])
        finally:
            plt.close(fig)
    return outputs


def make_movie(pngs, out):
    """MP4 of the PNGs in order, MOVIE_FPS frames per second, H.264 yuv420p; written atomically to out."""
    import imageio_ffmpeg
    with paths.atomic_target(out) as tmp:
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe",
                   "-framerate", str(MOVIE_FPS), "-i", "-", "-vf", MOVIE_FILTER, "-c:v", "libx264",
                   "-preset", MOVIE_PRESET, "-crf", str(MOVIE_CRF), "-g", str(MOVIE_KEYFRAME_FRAMES),
                   "-r", str(MOVIE_FPS), "-movflags", "+faststart", str(tmp)]
        subprocess.run(command, input=b"".join(png.read_bytes() for png in pngs), check=True)
    return out


def make(base, area, last_step):
    """Unless the netcdf files are current, download the missing GRIB files of a run and convert them; then
    draw all maps and the movie."""
    mars.require_packages(MAP_PACKAGES, "maps")
    cfg = maps_config(base, area, last_step)
    requests = map_requests(cfg)
    converting = not dataset_current(cfg, requests)
    if converting:
        missing = [(req, target) for req, target in requests if not os.path.exists(target)]
        mars.require_packages(mars.OPTIONAL_PACKAGES, "download")
        if missing:
            mars.run_requests(cfg, missing)
        started = time.monotonic()
        convert(cfg, requests)
    converted = time.monotonic()
    conversion = f"conversion {converted - started:.1f} s" if converting else "netcdf current"
    from allive import hodographs

    datasets = dataset_files(cfg)
    outputs = draw_maps(cfg, datasets)
    hodograph_outputs = hodographs.draw(cfg, datasets[HODO_KIND])
    drawn = time.monotonic()
    movies = [make_movie(pngs, pngs[0].parent / f"{stamp}.mp4") for pngs, stamp in (
        (outputs, map_stamp(base, area)), (hodograph_outputs, map_stamp(base, DEFAULT_AREA, HODO_PRODUCT)))]
    print(f"[done] {len(outputs)} maps and {len(hodograph_outputs)} hodograph frames, "
          f"{' and '.join(m.name for m in movies)} ({conversion}, drawing {drawn - converted:.1f} s, "
          f"movies {time.monotonic() - drawn:.1f} s)")


def newest_base(last_step):
    """Newest 00/12 UTC run that is in MARS now with its last step."""
    return mars.newest_base(ifs.forecast_steps(0, last_step)[-1], utc_now())
