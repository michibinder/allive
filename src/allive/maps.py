import datetime as dt
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import patheffects, pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import from_levels_and_colors
from matplotlib.path import Path as OutlinePath

from allive import figure, ifs, levels, mars, paths, style
from allive.utc import utc_now

DEFAULT_AREA = "85/-50/45/30"
DEFAULT_LAST_STEP = 120
NAME_PREFIX = "ifs_t1hPa"
CHUNK_HOURS = 24
REQUEST_FIXED = {"type": "fc"}
KINDS = {
    "full": {"levelist": "1", "param": "130", "grid": "0.1/0.1", "truncation": "none", "intgrid": "O1280"},
    "t63": {"levelist": "1", "param": "130", "grid": "0.1/0.1", "truncation": "63", "intgrid": "O1280"},
    "uvz300": {"levelist": "300", "param": "129/131/132", "grid": "0.25/0.25"},
}
BOX_STEP_DEG = 0.5
FULL_CIRCLE_DEG = 360.0
FRAME_PAD = 0.02
FRAME_CUTS = {DEFAULT_AREA: (49.0, 16.0)}
MAP_PACKAGES = ("cartopy", "imageio_ffmpeg")
DATASET_SUFFIXES = {"tp": "-tp.nc", "pl300": "-300hPa.nc"}
TP_ATTRS = {"long_name": "temperature perturbation T - T63", "units": "K"}
DAM_PER_M = 0.1
ENCODING = {"zlib": True, "complevel": 4, "dtype": "float32"}
ATTRIBUTION = "IFS HRES \N{COPYRIGHT SIGN} ECMWF, CC BY 4.0"
TIME_FORMAT = "%a %d %b %Y %H UTC"
TITLE = "T\N{PRIME} at 1 hPa (T \N{MINUS SIGN} $\\mathbf{T}_{\\mathbf{63}}$)"
LABEL_MATH_FONT = "stix"
MAP_LEVELS = (-16.0, -12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.5, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
TP_LINE_KW = {"linewidths": 0.3, "zorder": 2.5}
TP_LINE_SHADE = 0.7
LEVEL_NUDGE = 1e-6
WIND_LEVELS = tuple(float(v) for v in range(50, 71, 5))
WIND_EXTEND_FRAC = 0.1
WIND_ZORDER = 0.5
WIND_CMAP = "Greys"
WIND_GREY_RANGE = (0.15, 0.95)
WIND_LABEL = r"300 hPa wind / m$\,$s$^{-1}$"
HEIGHT_LABEL_DAM = 10
HEIGHT_LINES_PER_LABEL = 3
HEIGHT_KW = {"colors": "black", "linewidths": 0.15, "zorder": 3}
HEIGHT_LABEL_KW = {"fmt": "%d", "fontsize": 6, "inline": False}
LABEL_HALO = [patheffects.withStroke(linewidth=2.0, foreground="white")]
NOTE = (f"grey: 300 hPa wind speed \N{GREATER-THAN OR EQUAL TO} {WIND_LEVELS[0]:g} m/s | "
        f"black lines: 300 hPa geopotential height every "
        f"{HEIGHT_LABEL_DAM / HEIGHT_LINES_PER_LABEL:.1f} dam, labelled every {HEIGHT_LABEL_DAM} dam\n"
        f"{ATTRIBUTION}")
FIGURE_WIDTH_IN = 10.0
MAP_WIDTH_FRACTION = 0.845
NOTE_HEIGHT_IN = 0.8
COLORBAR_WIDTH_RATIO = 0.025
TP_BAR_SHARE = 2.0 / 3.0
BAR_GAP_SHARE = 0.04
GRATICULE_DEG = 10.0
GRATICULE_KW = {"linewidth": 0.4, "color": "0.4", "alpha": 0.7, "linestyle": "-", "x_inline": False,
                "y_inline": False, "rotate_labels": False, "zorder": 5}
GRATICULE_LABELS = {"bottom": "x", "top": "y", "left": ["x", "y"], "right": ["x", "y"]}
GRATICULE_LABEL_STYLE = {"size": 8, "color": "black", "path_effects": LABEL_HALO}
COAST_KW = {"resolution": "50m", "linewidth": 0.6, "color": "black", "zorder": 4}
OUTLINE_POINTS = 200
SETTLE_PASSES = 12
CORNER_INSET_PT = style.PANEL_LABEL_PAD_PT
CORNER_ANCHORS = ((0.0, 1.0), (0.0, 0.0), (1.0, 1.0))
MOVIE_FPS = 4
MOVIE_CRF = 26
MOVIE_KEYFRAME_FRAMES = 8
MOVIE_PRESET = "slow"
MOVIE_FILTER = ("pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white,scale=out_color_matrix=bt709:out_range=tv,"
                "format=yuv420p,"
                "setparams=colorspace=bt709:color_primaries=bt709:color_trc=iec61966-2-1:range=tv")


def map_spec():
    """Colour spec of the T' maps: the quicklook's T' spec with its own MAP_LEVELS, all labelled."""
    return {**figure.FIELDS["tp"], "levels": MAP_LEVELS, "clim": (MAP_LEVELS[0], MAP_LEVELS[-1]),
            "cbar_ticks": MAP_LEVELS, "cbar_format": "{x:g}"}


def level_colours(spec):
    """RGBA of the bin on the outer side of every level of the spec, darkened by TP_LINE_SHADE."""
    bounds = np.array(spec["levels"])
    outer = bounds + np.sign(bounds) * LEVEL_NUDGE
    colours = plt.get_cmap(spec["cmap"])(figure.colour_norm(spec)(outer))
    colours[:, :3] *= TP_LINE_SHADE
    return colours


def wind_colours():
    """Colormap and norm of the 300 hPa wind speed: opaque Greys colours from light to almost black, open at
    the top."""
    grey = plt.get_cmap(WIND_CMAP)(np.linspace(*WIND_GREY_RANGE, len(WIND_LEVELS)))
    return from_levels_and_colors(WIND_LEVELS, grey, extend="max")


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
    """mars-style config of the maps of one run: steps 0 to the grid step at or after last_step, day chunks,
    up to MAX_PARALLEL requests at once."""
    steps = ifs.forecast_steps(0, last_step)
    starts = range(0, max(steps[-1], 1), CHUNK_HOURS)
    bounds = [(a, a + CHUNK_HOURS - 1) for a in starts]
    bounds[-1] = (bounds[-1][0], steps[-1])
    return {
        "name": f"{NAME_PREFIX}_{area.replace('/', '_')}",
        "outdir": str(paths.ifs_dir()),
        "base": base.isoformat(timespec="minutes"),
        "steps": steps,
        "step_chunks": bounds,
        "area": area,
        "parallel": min(len(bounds) * len(KINDS), mars.MAX_PARALLEL),
    }


def map_requests(cfg):
    """The (request, target) pairs of a run: per day chunk the full and T63 fields of 1 hPa and z, u, v of
    300 hPa, each on the download box that covers the map frame."""
    stem = mars.file_stem(cfg)
    common = {**mars.request_common(cfg, "pl"), **REQUEST_FIXED}
    return [
        ({**common, **kind, "step": mars.step_list(chunk),
          "area": download_box(cfg["area"], float(kind["grid"].split("/")[0]))},
         f"{stem}-{name}-s{a:03d}-{b:03d}.grb")
        for (a, b), chunk in zip(cfg["step_chunks"], mars.chunk_steps(cfg))
        for name, kind in KINDS.items()
    ]


def kind_targets(requests, **keywords):
    """The GRIB targets of the requests that have all the given keyword values."""
    return [target for req, target in requests if all(req.get(k) == v for k, v in keywords.items())]


def dataset_files(cfg):
    """Paths of the two converted netcdf files of a run: tp, and the 300 hPa fields."""
    return dict(zip(DATASET_SUFFIXES, mars.netcdf_files(cfg, DATASET_SUFFIXES.values())))


def read_fields(requests, window, **keywords):
    """The fields of the matching GRIB files as one dataset over time, latitude and longitude."""
    return mars.merged_records(kind_targets(requests, **keywords), *window).reset_coords(drop=True)


def tidy(ds):
    """The dataset with longitudes -180..180 and latitudes ascending, as (time, latitude, longitude)."""
    return mars.normalize_longitude(ds).sortby("latitude").transpose("time", "latitude", "longitude")


def labelled(array, **attrs):
    """The array without the attributes it inherited from the GRIB fields, with the given ones."""
    return array.drop_attrs(deep=False).assign_attrs(**attrs)


def convert(cfg, requests):
    """Write tp = t - t63 (K) and the 300 hPa geopotential height (dam) and wind speed (m/s) to netcdf."""
    window = mars.announce_conversion(cfg)
    full, t63 = xr.align(read_fields(requests, window, truncation="none")["t"],
                         read_fields(requests, window, truncation="63")["t"], join="exact")
    pl = read_fields(requests, window, levelist="300")
    datasets = {
        "tp": xr.Dataset({"tp": labelled(full - t63, **TP_ATTRS)}),
        "pl300": xr.Dataset({
            "gh": labelled(pl["z"] / levels.GRAVITY * DAM_PER_M, long_name="geopotential height",
                           units="dam"),
            "ws": labelled(np.hypot(pl["u"], pl["v"]), long_name="wind speed", units="m s-1"),
        }),
    }
    for name, target in dataset_files(cfg).items():
        mars.write_netcdf(tidy(datasets[name]), target, {v: ENCODING for v in datasets[name]})


def dataset_current(cfg, requests):
    """True if both netcdf files hold exactly the configured valid times and are newer than the GRIBs."""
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


def height_levels(low, high):
    """Levels (dam) of HEIGHT_LINES_PER_LABEL lines per HEIGHT_LABEL_DAM between low and high, and the
    labelled ones (the multiples of HEIGHT_LABEL_DAM)."""
    k = np.arange(int(np.ceil(low * HEIGHT_LINES_PER_LABEL / HEIGHT_LABEL_DAM)),
                  int(np.floor(high * HEIGHT_LINES_PER_LABEL / HEIGHT_LABEL_DAM)) + 1)
    levels_dam = k * HEIGHT_LABEL_DAM / HEIGHT_LINES_PER_LABEL
    return levels_dam, levels_dam[k % HEIGHT_LINES_PER_LABEL == 0]


def stack_colorbars(ax, tp_cax, wind_cax):
    """Place the two colorbar axes right of the map axes, the T' bar on the upper TP_BAR_SHARE of the frame
    height, the wind bar on the rest below a small gap, both with the width and distance of the T' bar."""
    frame, bar = ax.get_position(), tp_cax.get_position()
    gap = BAR_GAP_SHARE * frame.height
    tp_height = TP_BAR_SHARE * (frame.height - gap)
    tp_cax.set_position([bar.x0, frame.y1 - tp_height, bar.width, tp_height])
    wind_cax.set_position([bar.x0, frame.y0, bar.width, frame.height - gap - tp_height])


def build_figure(tp, area, spec, projection, frame, base):
    """Figure with the T' mesh (see-through in its white bin), coastlines, graticule, colourbars, note and
    corner labels (the wind bar has its own wind_colours(), so no contourf changes its norm); returns them."""
    ccrs = import_cartopy()
    map_height = FIGURE_WIDTH_IN * MAP_WIDTH_FRACTION * (frame[3] - frame[2]) / (frame[1] - frame[0])
    fig = plt.figure(layout="constrained", dpi=figure.DPI,
                     figsize=(FIGURE_WIDTH_IN, NOTE_HEIGHT_IN + map_height))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, COLORBAR_WIDTH_RATIO))
    ax = fig.add_subplot(grid[0, 0], projection=projection)
    ax.set_xlim(frame[0], frame[1])
    ax.set_ylim(frame[2], frame[3])
    first = coloured_only(tp.isel(time=0).values, spec["levels"])
    mesh = ax.pcolormesh(tp["longitude"], tp["latitude"], first, shading="nearest",
                         transform=ccrs.PlateCarree(), cmap=spec["cmap"], norm=figure.colour_norm(spec),
                         rasterized=True, zorder=1)
    ax.coastlines(**COAST_KW)
    west, east, south, north = box_bounds(area, 0.0)
    gl = ax.gridlines(draw_labels=GRATICULE_LABELS, crs=ccrs.PlateCarree(),
                      xlocs=figure.step_ticks(west, east, GRATICULE_DEG),
                      ylocs=figure.step_ticks(south, north, GRATICULE_DEG), **GRATICULE_KW)
    gl.xlabel_style, gl.ylabel_style = dict(GRATICULE_LABEL_STYLE), dict(GRATICULE_LABEL_STYLE)
    tp_cax, wind_cax = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 1])
    figure.add_colorbar(tp_cax, spec)
    cmap, norm = wind_colours()
    fig.colorbar(ScalarMappable(norm, cmap), cax=wind_cax, extend="max", extendfrac=WIND_EXTEND_FRAC,
                 label=WIND_LABEL, ticks=WIND_LEVELS)
    figure.add_note(ax, NOTE)
    fig.align_ylabels([tp_cax, wind_cax])
    texts = (TITLE, f"init {base:{TIME_FORMAT}}", "")
    corners = [style.add_corner_label(ax, text, x=x, y=y, inset_pt=CORNER_INSET_PT)
               for text, (x, y) in zip(texts, CORNER_ANCHORS)]
    for label in corners:
        label.set_math_fontfamily(LABEL_MATH_FONT)
    return fig, ax, mesh, corners, (tp_cax, wind_cax)


def drop_hidden_labels(lines, ax, corners, renderer):
    """Remove the contour labels that are not fully inside the axes or overlap a corner label's box."""
    boxes = [figure.text_box(corner, renderer) for corner in corners]
    for k in reversed(range(len(lines.labelTexts))):
        if not figure.fits(lines.labelTexts[k].get_window_extent(renderer), ax.bbox, boxes):
            lines.labelTexts.pop(k).remove()
            del lines.labelCValues[k]
            del lines.labelXYs[k]


def draw_overlays(ax, layers, i, corners, renderer):
    """The T' lines, 300 hPa wind speed fills and geopotential height lines of time i, contoured in map
    coordinates, their labels kept only where fully visible; returns the contour sets."""
    cmap, norm = layers["wind"]
    xp, yp, speed, height = layers["pl"]
    xt, yt, tp_values = layers["tp"]
    wind = ax.contourf(xp, yp, speed[i], levels=WIND_LEVELS, cmap=cmap, norm=norm, extend="max",
                       zorder=WIND_ZORDER)
    lines = ax.contour(xp, yp, height[i], levels=layers["height_levels"], **HEIGHT_KW)
    for label in ax.clabel(lines, levels=layers["height_labelled"], **HEIGHT_LABEL_KW):
        label.set_path_effects(LABEL_HALO)
    drop_hidden_labels(lines, ax, corners, renderer)
    tp_lines = ax.contour(xt, yt, wrap_columns(tp_values[i], layers["tp_lon"])[0], levels=layers["tp_levels"],
                          colors=layers["tp_colours"], **TP_LINE_KW)
    return [tp_lines, wind, lines]


def valid_text(base, step):
    """Valid time and lead time of a step of the run."""
    return f"{base + dt.timedelta(hours=step):{TIME_FORMAT}} (+{step:03d} h)"


def map_stamp(base, area):
    """File stem shared by the maps folder and the movie of a run, with the area unless it is the default."""
    suffix = "" if area == DEFAULT_AREA else "_" + area.replace("/", "_")
    return f"tp1hPa_{base:%Y%m%d%H}{suffix}"


def map_file(base, area, step):
    """Path of the PNG of one step of a run."""
    stamp = map_stamp(base, area)
    return paths.figure_dir() / "maps" / stamp / f"{stamp}_{step:03d}h.png"


def draw_maps(cfg, datasets):
    """One PNG per time of the netcdf files, from one figure whose T' mesh, overlays and valid-time
    label are updated per step; returns the paths."""
    base = mars.base_time(cfg)
    with xr.open_dataset(datasets["tp"]) as opened:
        tp = opened["tp"].load()
    projection, frame = map_frame(cfg["area"])
    with xr.open_dataset(datasets["pl300"]) as opened:
        pl = opened.load()
    spec = map_spec()
    speed, pl_lon = wrap_columns(pl["ws"].values, pl["longitude"].values)
    height, _ = wrap_columns(pl["gh"].values, pl["longitude"].values)
    xp, yp = projected_grid(pl_lon, pl["latitude"].values, projection)
    outside = ~inside_frame(xp, yp, frame)
    speed, height = np.where(outside, np.nan, speed), np.where(outside, np.nan, height)
    line_levels, labelled_levels = height_levels(float(np.nanmin(height)), float(np.nanmax(height)))
    steps = ((tp["time"].values - np.datetime64(base)) / np.timedelta64(1, "h")).astype(int)
    tp_lon = tp["longitude"].values
    tp_values = tp.values
    xt, yt = projected_grid(wrap_columns(tp_values[0], tp_lon)[1], tp["latitude"].values, projection)
    layers = {"wind": wind_colours(), "pl": (xp, yp, speed, height), "tp": (xt, yt, tp_values),
              "tp_lon": tp_lon, "height_levels": line_levels, "height_labelled": labelled_levels,
              "tp_levels": spec["levels"], "tp_colours": level_colours(spec)}

    outputs, overlays = [], []
    with plt.style.context(style.STYLE_SHEET):
        fig, ax, mesh, corners, colorbars = build_figure(tp, cfg["area"], spec, projection, frame, base)
        try:
            renderer = figure.freeze_layout(fig, SETTLE_PASSES)
            stack_colorbars(ax, *colorbars)
            for i, step in enumerate(steps):
                for contours in overlays:
                    contours.remove()
                mesh.set_array(coloured_only(tp_values[i], spec["levels"]))
                corners[2].set_text(valid_text(base, int(step)))
                overlays = draw_overlays(ax, layers, i, corners, renderer)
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
    """Unless both netcdf files are current, download the missing GRIB files of a run and convert them; then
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
    outputs = draw_maps(cfg, dataset_files(cfg))
    drawn = time.monotonic()
    movie = make_movie(outputs, outputs[0].parent / f"{map_stamp(base, area)}.mp4")
    print(f"[done] {len(outputs)} maps and {movie.name} in {movie.parent} ({conversion}, "
          f"drawing {drawn - converted:.1f} s, movie "
          f"{time.monotonic() - drawn:.1f} s)")


def newest_base(last_step):
    """Newest 00/12 UTC run that is in MARS now with its last step."""
    return mars.newest_base(ifs.forecast_steps(0, last_step)[-1], utc_now())
