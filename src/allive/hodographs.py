import numpy as np
import xarray as xr
from cmcrameri import cm as crameri_cm
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Circle

from allive import figure, mars, style
from allive.maps import (BAR_WIDTH_SHARE, CORNER_ANCHORS, CORNER_INSET_PT, DEFAULT_AREA, HODO_LOCATIONS,
                         HODO_PRODUCT, HODO_RADIUS_KM, LABEL_HALO, LABEL_MATH_FONT, MAP_RC, SETTLE_PASSES,
                         fit_width, map_file, right_text, valid_text)

COLUMNS = 2
ROWS = len(HODO_LOCATIONS) // COLUMNS
FIGURE_SIZE_IN = (10.4, 14.9)
AXIS_LIMIT = 60.0
RING_STEP = 10.0
TICK_STEP = 20.0
RING_LABEL_DEG = 225.0
TIME_FORMAT = "%Y-%m-%d %H UTC"
MEAN_LABEL = f"mean within {HODO_RADIUS_KM:g} km radius"
MEAN_ANCHOR = (1.0, 0.0)
HEIGHT_STEP_KM = 5.0
HEIGHT_TOP_KM = 80.0
HEIGHT_BINS = np.arange(0.0, HEIGHT_TOP_KM + HEIGHT_STEP_KM / 2.0, HEIGHT_STEP_KM)
HEIGHT_TICKS = HEIGHT_BINS[::2]
HEIGHT_CMAP = crameri_cm.batlow_r.resampled(len(HEIGHT_BINS))
HEIGHT_NORM = BoundaryNorm(HEIGHT_BINS, len(HEIGHT_BINS), extend="max")
HEIGHT_LABEL = "height / km"
BAR_ASPECT = 45.0
BAR_PAD = 0.01
U_LABEL = r"$u$ / m$\,$s$^{-1}$"
V_LABEL = r"$v$ / m$\,$s$^{-1}$"
GRID_KW = {"linewidth": 0.6, "color": "0.6", "linestyle": ":", "zorder": 0.5}
RING_KW = {**GRID_KW, "fill": False}
RING_LABEL_KW = {"color": "0.45", "fontsize": 9.0, "ha": "center", "va": "center", "path_effects": LABEL_HALO,
                 "zorder": 1}
LINE_KW = {"linewidth": 3.4, "zorder": 3, "capstyle": "round"}
DOT_KW = {"s": 42, "linewidths": 0, "zorder": 4}
POINT_LABEL_KW = {"xytext": (4.0, 4.0), "textcoords": "offset points", "fontsize": 11.0,
                  "annotation_clip": True, "path_effects": LABEL_HALO, "zorder": 5}
LAYOUT_PADS = {"w_pad": 0.04, "h_pad": 0.04, "wspace": 0.0, "hspace": 0.0}


def style_axes(ax, column, bottom):
    """Square u-v axes of half width AXIS_LIMIT with grey-labelled speed rings and zero lines; ticks inside
    the limits and only on the outer sides (y outside the two columns, x under the bottom row)."""
    right = column == COLUMNS - 1
    ticks = np.arange(-AXIS_LIMIT + TICK_STEP, AXIS_LIMIT, TICK_STEP)
    ax.set(xlim=(-AXIS_LIMIT, AXIS_LIMIT), ylim=(-AXIS_LIMIT, AXIS_LIMIT), xticks=ticks, yticks=ticks)
    ax.set_aspect("equal", adjustable="box")
    direction = np.exp(1j * np.radians(RING_LABEL_DEG))
    for radius in np.arange(RING_STEP, AXIS_LIMIT * np.sqrt(2.0), RING_STEP):
        ax.add_patch(Circle((0.0, 0.0), radius, **RING_KW))
        ax.text(radius * direction.real, radius * direction.imag, f"{radius:.0f}", **RING_LABEL_KW)
    ax.axhline(0.0, **GRID_KW)
    ax.axvline(0.0, **GRID_KW)
    ax.minorticks_off()
    ax.tick_params(which="both", left=not right, labelleft=not right, right=right, labelright=right,
                   bottom=bottom, labelbottom=bottom, top=False, labeltop=False)
    ax.yaxis.set_label_position("right" if right else "left")
    ax.set_ylabel(V_LABEL)
    if bottom:
        ax.set_xlabel(U_LABEL)


def dot_levels(height):
    """Indices of the levels whose mean height over all times and locations is nearest to a multiple of
    HEIGHT_STEP_KM, so the dots along every profile are about equally spaced and stay on the same levels."""
    mean = height.mean(axis=(0, 1))
    targets = np.arange(0.0, mean.max() + HEIGHT_STEP_KM / 2.0, HEIGHT_STEP_KM)
    return np.unique(np.abs(mean[:, None] - targets).argmin(axis=0))


def profile_artists(ax, u, v, height, chosen):
    """Line coloured by height along the profile, dots at its chosen levels and their height labels, as (line,
    dots, labels)."""
    line = LineCollection([], cmap=HEIGHT_CMAP, norm=HEIGHT_NORM, **LINE_KW)
    ax.add_collection(line)
    dots = ax.scatter(u[chosen], v[chosen], c=height[chosen], cmap=HEIGHT_CMAP, norm=HEIGHT_NORM, **DOT_KW)
    labels = [ax.annotate("", (0.0, 0.0), **POINT_LABEL_KW) for _ in chosen]
    artists = (line, dots, labels)
    update_profile(artists, u, v, height, chosen)
    return artists


def update_profile(artists, u, v, height, chosen):
    """Move the line, the dots at the chosen levels and their height labels to the profile (u, v, height)."""
    line, dots, labels = artists
    points = np.column_stack([u, v])
    line.set_segments(np.stack([points[:-1], points[1:]], axis=1))
    line.set_array((height[:-1] + height[1:]) / 2.0)
    dots.set_offsets(points[chosen])
    dots.set_array(height[chosen])
    for label, point, km in zip(labels, points[chosen], height[chosen]):
        label.xy = tuple(point)
        label.set_text(f"{int(np.rint(km))}")


def build_figure(ds, base, chosen):
    """Figure of the location panels with one top colourbar and dots at the chosen levels; returns the figure,
    the profile artists and the valid-time label of the top-right panel."""
    fig, axes = plt.subplots(ROWS, COLUMNS, figsize=FIGURE_SIZE_IN, dpi=figure.DPI, layout="constrained",
                             squeeze=False)
    fig.get_layout_engine().set(**LAYOUT_PADS)
    artists, valid = [], None
    for k, ((name, _, _), ax) in enumerate(zip(HODO_LOCATIONS, axes.ravel())):
        row, column = divmod(k, COLUMNS)
        style_axes(ax, column, row == ROWS - 1)
        profile = ds.isel(time=0, location=k)
        artists.append(profile_artists(ax, *(profile[v].values for v in ("u", "v", "height")), chosen))
        labels = [style.add_corner_label(ax, name, x=CORNER_ANCHORS["left"][0], y=CORNER_ANCHORS["left"][1],
                                         inset_pt=CORNER_INSET_PT)]
        if row == 0:
            kind = ("init", "valid")[column]
            labels.append(style.add_corner_label(ax, right_text(kind, base, 0, TIME_FORMAT),
                                                 x=CORNER_ANCHORS["right"][0], y=CORNER_ANCHORS["right"][1],
                                                 inset_pt=CORNER_INSET_PT))
            valid = labels[-1] if kind == "valid" else valid
        for label in labels:
            label.set_math_fontfamily(LABEL_MATH_FONT)
    style.add_corner_label(axes.ravel()[-1], MEAN_LABEL, x=MEAN_ANCHOR[0], y=MEAN_ANCHOR[1],
                           inset_pt=CORNER_INSET_PT)
    bar = fig.colorbar(ScalarMappable(HEIGHT_NORM, HEIGHT_CMAP), ax=axes.ravel().tolist(), location="top",
                       extend="max", shrink=BAR_WIDTH_SHARE, aspect=BAR_ASPECT, pad=BAR_PAD,
                       label=HEIGHT_LABEL, ticks=HEIGHT_TICKS)
    bar.ax.set_xticks(HEIGHT_BINS, minor=True)
    return fig, artists, valid


def draw(cfg, path):
    """One PNG per time of the hodograph netcdf file, from one figure whose profiles and valid-time label are
    updated per step; returns the paths."""
    base = mars.base_time(cfg)
    with xr.open_dataset(path) as opened:
        ds = opened.load()
    steps = ((ds["time"].values - np.datetime64(base)) / np.timedelta64(1, "h")).astype(int)
    chosen = dot_levels(ds["height"].values)
    outputs = []
    with plt.style.context([style.STYLE_SHEET, MAP_RC]):
        fig, artists, valid = build_figure(ds, base, chosen)
        try:
            fit_width(fig, fig.axes)
            figure.freeze_layout(fig, SETTLE_PASSES)
            for i, step in enumerate(steps):
                for k, panel in enumerate(artists):
                    update_profile(panel, *(ds[v].values[i, k] for v in ("u", "v", "height")), chosen)
                valid.set_text(valid_text(base, int(step), TIME_FORMAT))
                outputs.append(map_file(base, DEFAULT_AREA, int(step), HODO_PRODUCT))
                figure.save_atomic(fig, outputs[-1])
        finally:
            plt.close(fig)
    return outputs
