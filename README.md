# allive

Real-time quicklook of the ALIMA lidar on HALO (alima-live).

allive reads the profiles the instrument sends to the ground during a flight and draws them as
time–height curtains (temperature, T′ high-passed in the vertical and in time; vertical wind on
request) and as wind profiles (zonal, meridional). Given the flight plan, it adds the IFS forecast
along the planned track as a virtual lidar, so the forecast is on the figure ahead of the aircraft.

## Install

```bash
git clone <url> allive
cd allive
python -m venv .venv && source .venv/bin/activate
pip install -e .               # the quicklook
pip install -e ".[download]"   # plus the IFS download (ecmwf-api-client, eccodes, cfgrib)
pip install -e ".[maps]"       # plus cartopy and imageio-ffmpeg, for allive maps
```

Python 3.10 or newer. Developed and tested with Python 3.13, numpy 2.4, scipy 1.18, matplotlib 3.11
and xarray 2026.7.

## Data directory

allive keeps everything except the flight plans in one directory:

| folder | content |
|---|---|
| `figures/` | the quicklooks: `allive_<plan>_<departure>.png`, without a flight plan `allive_<first profile>.png` |
| `alima/<first profile>/` | byte-exact copy of the live files of each flight |
| `figures/maps/nawaves_<YYYYMMDD>_<HH>/` | the maps of `allive maps`: one PNG per forecast step and one MP4 |
| `figures/hodographs/nawaves_hodographs_<YYYYMMDD>_<HH>/` | the wind hodographs of `allive maps`: one PNG per forecast step and one MP4 |
| `ifs/` | IFS downloads: `ifs_<plan>_<N_W_S_E>_s<steps>_<run>-ml.nc` and `-ml-p.nc`, `ifs_t1hPa_<N_W_S_E>_<run>-tp.nc`, `-tp10hPa.nc`, `-1hPa.nc`, `-300hPa.nc`, `-msl850hPa.nc`, `-2pvu-150hPa.nc` and `-hodographs.nc` of `allive maps`, the GRIB files, request logs |

The directory is `$ALLIVE_DATA` if that is set. Otherwise it is `data/` in this repository (for an
install with `pip install -e`), and `~/allive-data` for any other install. To use IFS data that was
downloaded on another machine, copy its two `.nc` files into `ifs/`.

## Use

```bash
allive plot --watch
allive plot --watch --flight plans/flight.ftml --departure 2026-11-15T15:30
allive plot data/alima/20261111-1846
allive plot --flight plans/flight.ftml --departure 2026-11-15T15:30 --ifs-only
allive plan plans/flight.ftml --departure 2026-11-15T15:30
allive download plans/flight.ftml --departure 2026-11-15T15:30
allive maps
allive maps --base 2026-11-27T12 --area 85/-50/45/30 --last-step 120
```

- `plot --watch` fetches the live files every 60 s (`--watch SECONDS` for another interval) and
  redraws when one of them has changed. The figure file is replaced in one step, so an image viewer
  can stay open on it. Every fetch is mirrored to `alima/`; the server empties its files between
  flights, so this mirror is the only copy.
- `plot DIRECTORY` draws from a directory with `T.txt`, `w.txt`, `u.txt` and `v.txt`, for example an
  archived flight.
- `--flight` with `--departure` (UTC) adds the planned track: the IFS curtains, the aircraft altitude
  and the IFS wind profiles at the planned waypoints. `--speed` sets the ground speed (default 230 m/s).
  Between the first and the newest profile the track is the measured one. Before and after that, the
  route is flown at this speed: to the first and from the last profile taken at cruise altitude (above
  7 km) within 30 km of the route, and from the departure time while there is no such profile, for
  example on the ground. A delay therefore shifts the IFS curtain ahead, the planned waypoints and the
  end of the time axis. The IFS download keeps to the departure time (from the planned take-off to one
  hour after the planned landing), so its file names do not change during the flight, and a track that
  runs past these hours has no IFS there. The flight plan is an FTML file (waypoints with flight
  levels, as written by the Mission Support System) or a KML file; from a KML the named points are read
  in file order, with border crossings left out. Only the profiles of that flight are drawn: from 3 h
  before the planned start to 3 h after the planned end, and on to the newest profile of any run of
  profiles (no gap over 2 h) that reaches into this window. A flight longer than planned is so drawn to
  its end; another flight in the same files stays out unless it reaches into this window or follows
  within 2 h.
- `plan` prints the MARS requests of a flight and the time their data are released. It sends nothing.
  `download` sends the requests and converts the result. Both take `--base 2026-11-13T00` to choose
  the forecast run.
- `maps` also draws wind hodographs of the same steps: one 3 × 2 figure per step in
  `figures/hodographs/nawaves_hodographs_<YYYYMMDD>_<HH>/` (`..._<step>h.png`, and the MP4
  `nawaves_hodographs_<YYYYMMDD>_<HH>.mp4` beside them), and `--last-step` applies to both. Left column,
  islands: Svalbard (78.2° N, 16.0° E), Jan Mayen (71.0° N, 8.3° W), Iceland (64.8° N, 18.0° W); right column,
  upstream of the Scandinavian mountains for westerly flow: upstream Kiruna (68.3° N, 11.5° E),
  middle Norway (64.0° N, 7.0° E), Jotunheimen (61.6° N, 3.0° E). u and v of the 137 IFS model levels (0.25°
  grid, own small MARS area) are averaged over all grid points within 50 km of a location, with heights from
  the same recipe as the flight curtains (geopotential height above sea level, dry virtual temperature, no
  humidity requested). Per step chunk of 24 steps, two requests: t, u, v on model levels 1 to 137 (411
  fields per step) and the surface pressure (lnsp, 1 field per step); once per run the surface geopotential
  from the analysis. The 125 steps of a run make 13 requests and 51 501 fields. The line runs from the
  lowest model level (about 10 m) to the top one (about 75 km, the 0.01 hPa level, with a spacing of 20 m at
  the ground, 280 m at 10 km, 660 m at 30 km and several km above 50 km), coloured by height (batlow
  reversed, 5 km bins up to 80 km, ticks every 10 km, darkest blue above). Dots with the height in whole km
  mark the levels whose run-mean height is nearest to a multiple of 5 km, so they are about equally spaced
  and stay on the same levels in every frame. All panels and frames share the axes, ±60 m/s, with dotted
  speed circles every 10 m/s labelled in grey along the lower-left diagonal. Init and valid time (as
  2026-12-04 15 UTC) sit in the top-right corners of the top row.
  The bottom-right panel carries the label "mean within 50 km radius".
- `maps` draws flight-planning maps of an IFS run, one PNG per forecast step from +0 h to the first step
  of the IFS grid at or after `--last-step` (default 240 h, the whole run: 125 maps, hourly to +90 h,
  3-hourly to +144 h, 6-hourly beyond) in `figures/maps/nawaves_<YYYYMMDD>_<HH>/`
  (`nawaves_<YYYYMMDD>_<HH>_<N_W_S_E>/` for another area than the default; the PNGs are
  `nawaves_<YYYYMMDD>_<HH>_<step>h.png`), and one MP4 of them, `nawaves_<YYYYMMDD>_<HH>.mp4` (with the area suffix
  likewise) in the same folder (4 frames per second, one frame per map, H.264, CRF 26, yuv420p, a keyframe
  every 2 s). Each map has four panels of the same size, projection and frame in two rows, as far apart
  as the columns (the figure width is fitted to the maps, and nothing lies between the panels): a (top left) the height of the dynamical tropopause (the 2 PVU surface) with 150 hPa wind barbs, b
  (top right) the temperature perturbation T′ = T − T63 at 1 hPa with 1 hPa geopotential height lines, c
  (bottom left) the mean sea level pressure over the 850 hPa wind speed, d (bottom right) T′
  at 10 hPa over the 300 hPa wind with 300 hPa geopotential height lines. T is the full-resolution field and
  T63 the same field truncated by MARS to wavenumber 63; both are interpolated through the O1280 grid, so
  their difference is the truncation only. `--base` (default: the newest run in MARS) and `--area N/W/S/E`
  (default `85/-50/45/30`) choose the run and the region that must be visible. The map is a polar
  stereographic projection (conformal, so wind and phase-line orientations are true) centred on the
  middle longitude of the area; its rectangular frame is the bounding rectangle of the area's outline, so
  it shows more than the area (for the default about 93°W at 60°N). For the default area the frame is
  then cut (`FRAME_CUTS`): its bottom edge crosses the central meridian at 49°N and its bottom-right corner
  is at 16°E (the right edge reaches about 70°E at 69°N). The MARS area is the box around that frame,
  rounded outward to 0.5° (default `86.5/-93/40.5/70`; with the pole inside the frame up to 90°N and the
  full circle of longitudes). All panels have black coastlines (0.8 pt) and a 10° graticule, labelled inside the
  frame, 8 pt in like the corner boxes, on the outer side of every panel and along the bottom of the
  bottom panels (none along the top, where the corner boxes are). Panel a draws
  the 2 PVU height z / g in km as an opaque fill (3 to 19 km in 1 km
  bins in the colours of mapy's terrain colour map, blue for a low through green and pale yellow to brown
  and maroon for a high tropopause; the first and last colour beyond the ends), and on
  top the 150 hPa wind as black barbs in m/s (half barb 5, full barb 10, flag 50 m/s) on a regular grid in
  map space, 28 across the panel (cell centres; the winds are interpolated to them and rotated to map
  directions once per run). Panel c draws, from bottom to top, the 850 hPa wind speed filled in
  opaque colours from light yellow-green through blue to purple (2 m/s bins from 0 to 36 m/s, open above
  36 m/s; the colours of a flight-planning web map, interpolated), and the mean sea level pressure as black
  lines every 2 hPa (0.35 pt), the multiples of 4 hPa labelled and twice as thick (0.7 pt). Panels b and d
  draw, from bottom to top, the T′ fill (in d over the 300 hPa wind speed in opaque "Greys" greys, 50 to
  70 m/s in 5 m/s bins, open above, which shows through the see-through white T′ bin, −1..1 K, so the wind
  shows only where T′ is weak and never changes the T′ colours; b has no wind fill); thin T′ contour lines
  (0.2 pt) at every colour boundary in the colour of the bin beyond the line, darkened to 70 %; and the
  geopotential height as black lines (0.25 pt): in b every 8 dam (five per 40 dam), labelled every 40 dam,
  in d every 2.5 dam (four per 10 dam), labelled every 10 dam; the labelled ones twice as thick (0.5 pt).
  The line labels are 7 pt with a white halo; a label is dropped where it would be cut by the frame or hidden by a
  corner box. The T′ colours are one per bin, taken from the quicklook's wave colour map: the blue bins
  evenly from its dark end to 0.34 (so the innermost, −1.5..−1 K, is a visible light blue rather than its
  near-white lavender), the yellow-red bins evenly from 0.6 (pale goldenrod) to its dark red end. Bins:
  -16, -12, -8, -6, -4, -3, -2, -1.5, -1 | 1, 1.5, 2, 3, 4, 6, 8, 12, 16 K (white between ±1 K, open
  beyond ±16 K), shared by b and d. There are four colourbars, each attached to its panel (`make_axes`, so
  the layout keeps them clear of the panels), 80 % as wide as it including the end triangles and centred
  on it, all the same thickness, every level ticked: above the top row the 2 PVU height bar (above a) and
  the T′ bar (above b, for b and d), ticks and labels on top; below the bottom row the 850 hPa wind bar
  (below c) and the 300 hPa wind bar (below d), ticks and labels below. Corner labels, colourbar text and
  graticule labels are 13 pt. There is no other text in the figure than boxed labels in the panel
  corners, 8 pt from the frame edges, top left of every panel ("2 PVU height, 150 hPa wind", "1 hPa: T′,
  z", "MSLP", "10 hPa: T′ | 300 hPa: wind, z"), the
  initialisation time of the run top right of a ("init Mon 30 Nov 2026 00 UTC") and the valid time with the
  lead time top right of b ("Wed 02 Dec 2026 21 UTC (+069 h)"); hours and lead times are zero-padded, so
  the format is the same in every map. The command sends one request per kind and chunk of 24 consecutive
  steps (60 for the default, up to 20 at once: the chunks +0–23, 24–47, 48–71, 72–105, 108–210 and 216–240
  h of T and T63 at 1 and 10 hPa on 0.1°, z, u, v of 1 and 300 hPa, u, v of 150 and 850 hPa, z of the
  2 PVU surface and the mean sea level pressure on 0.25°), converts the GRIB files to six netCDF files in
  `ifs/`, `ifs_t1hPa_<N_W_S_E>_<YYMMDDHH>-tp.nc` (tp in K at 1 hPa), `...-tp10hPa.nc` (tp at 10 hPa),
  `...-1hPa.nc` and `...-300hPa.nc` (gh in dam, ws in m/s), `...-msl850hPa.nc` (msl in hPa, ws of 850 hPa
  in m/s) and `...-2pvu-150hPa.nc` (height of the 2 PVU surface in km, u and v of 150 hPa in m/s), and
  draws the maps. The netCDF files are rebuilt when their times differ from the requested steps or a GRIB
  file is newer. It needs the `maps` extra, and
  the `download` extra to download or convert (cartopy fetches the Natural Earth coastlines on first use;
  imageio-ffmpeg brings the ffmpeg binary). When the netCDF files are current, or all GRIB files are
  already in `ifs/` and `--base` names that run, it does not contact ECMWF. The chunks are counted in steps
  from +0 h and the last one ends at the last step, so another `--last-step` than the default shares all
  full chunks with it and downloads at most its shorter last chunk again. Areas with S < 0 or whose frame
  crosses ±180° are rejected.

Further options of `plot`:

| option | effect |
|---|---|
| `--panels t tp tpr u v` | rows from top to bottom (default: these five; `w` is also available); other rows add them to the file name, e.g. `_t-tp-w-u-v` |
| `--tp-filter butterworth\|leg-mean\|radius` | how T′ of the `tp` row is computed: vertical Butterworth high-pass (default), the mean profile of each leg removed, or the filter of the `tpr` row (mean within 300 km and 4 h removed); the figure then gets the file name suffix `_leg-mean` or `_radius` |
| `--final-t FILE.nc` | temperature rows (`t`, `tp`, `tpr` and their profile panels) from a final temperature file of the instrument team (channel 0, e.g. `alima-wg05_ch0_T2Z1500.nc`) instead of `T.txt`; the file has no positions, so each profile gets its longitude and latitude interpolated from the measured fixes of the live files (blank when outside the fixes or more than 5 min from the nearest one), profiles flown in turns are dropped as for `T.txt`, and winds, track and cursor stay from the live files; the figure name gets the suffix `_final` |
| `--w-offset M_S` | subtract M_S from the measured w (provisional bias correction, IFS unchanged); the w row label becomes w − M_S m s⁻¹ |
| `--hours H` | only the last H hours |
| `--zlim A B` | altitude range in km (default: 20 85) |
| `--time HH:MM` or ISO | cursor and profile time (default: newest profile, else take-off + 30 min) |
| `--ifs-only` | do not read the measurements |
| `--above-aircraft` | height grids without explicit heights start at the aircraft, not at sea level |

## The figure

- The time axis starts 30 min before the first profile with valid values (without one: at the start of
  the track) and ends at the end of the track or at the newest such profile, whichever is later. All
  rows show 20–85 km altitude unless `--zlim` is given.
- The rows T, T′, T′ (T − T̄<sub>r 300 km, ±4 h</sub>) and w are curtains: a
  time–height panel, a narrow panel with the profiles at the cursor (IFS green, ALIMA red), and a
  colorbar. IFS is drawn first and ALIMA on top of it. T′ is the temperature after a 5th-order Butterworth
  high-pass in the vertical with a cutoff of 15 km, for ALIMA and IFS alike. With `--tp-filter leg-mean`,
  T′ is instead the temperature minus the mean profile of its leg, where the waypoint marks split each
  curtain into legs, again for ALIMA and IFS alike. Its colour scale is logarithmic with two bins per
  doubling, ±1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24 and 32 K, white between ±1 K, one colour per bin as in the
  maps (since 1 December 2026; before, one bin per doubling). The row T′ (T − T̄<sub>r 300 km, ±4 h</sub>)
  is the temperature minus, at each height, the mean over all profiles of the curtain within 300 km (great
  circle) and 4 h of the profile, itself included: a running mean over 600 km on a straight leg; after a
  turn the profiles of earlier legs within the radius count too, unless they were measured more than 4 h
  apart. There is no vertical filter, so all vertical scales stay. The time limit dates from 3 December
  2026; from 3 to 4 December the residual was also high-passed in the vertical at 20 km. Heights with
  fewer than 10 values in the radius stay blank, as do profiles without a position, for ALIMA and IFS
  alike. It has the same colour scale as T′. Near the newest profile the mean
  lacks the later half of its window, so the values there change as profiles come in; above about 65 km
  the measured values are dominated by profile-to-profile noise. It replaced the w row in the default on 1
  December 2026, because the vertical-wind mode is not run.
- The lidar temperature is wrong while the aircraft turns. A T profile is dropped when the course changes
  at the measured fixes (thinned to fixes at least 2 km apart) from 2 min before the profile up to its own
  position add up to more than 15°; this happens before the T curtain is built, so the profile is missing
  from every T row, the T profile panel and every T′ filter. On the flight of 1 December 2026 this drops
  74 of 418 profiles, among them every spike of 10–20 K after a turn. w, u, v and the IFS are not
  screened.
- The colour scales are fixed, and the x ranges of the profile panels equal them: T 180–300 K, T′ ±32 K,
  w ±4 m/s. Figures of different flights therefore compare directly, and the axes do not change when
  the measurements come in. A profile that leaves the range runs off the panel edge, and one wholly
  beyond it does not show in the profile panel (as often for the measured w). The T range is the
  0.1–99.9 % range of the ALIMA temperatures of 18 Nov 2026 (184–292 K), rounded outward to 10 K.
- The T profile panel has two thin grey dashed lines of the dry-adiabatic lapse rate, −9.8 K/km, 10 km
  apart over its full width: from 60 and 50 km at its right edge (300 K) up to 72.2 and 62.2 km at its
  left edge (180 K). The upper line has a label that runs along it, above its lower-right end, or below
  its upper-left end when fewer profiles cross it there. The label lies under the profiles.
- Every row with an IFS curtain has faded grey contour lines of the IFS field, with or without
  measurements, so the IFS stays visible under the measurements and an IFS-only figure looks the same:
  every 10 K for T, 1 K for T′ and 0.2 m/s for w, solid for positive and dashed for negative values.
  A line of the notes names these steps. Left of the cursor, the times of the profiles with valid values
  show only the measurement colours under the contour lines: there the IFS colours are left out over the
  full height, elsewhere they stay.
- The dashed cursor marks the newest measured profile, with the aircraft symbol centred on it. Without
  measurements it sits 30 min after take-off, about where the first profile is expected, so an IFS-only
  figure reads as a forecast. The label of the first profile panel gives its time.
- The rows u and v show wind profiles in small sub-axes at the time of their measurement. Profiles at
  most 15 min apart share one sub-axes. A sub-axes with two or more profiles has a legend with their
  times at its lower centre, in the first wind row only. With IFS data, every sub-axes of measured
  profiles also shows the IFS profile, and every planned waypoint still ahead of the aircraft (in an
  IFS-only figure: every waypoint of the plan) gets a sub-axes with the IFS profile at its time, unless
  that sub-axes would stick out of the panel, the waypoint lies within 15 min of a measured profile, or
  it lies within one sub-axes width (a tenth of the time axis) of the previous waypoint that got one. The
  next waypoint ahead therefore keeps its sub-axes. Where sub-axes overlap, the layout moves them apart,
  so they can sit off their times (by up to about 13 min with the wind timing of the past flights); the
  legends give the measured times.
- Waypoints are marked in the first time-height panel by a tick above the time axis with a boxed label
  at the height of the aircraft symbol, and by a thin dotted line through the time-height panels of the
  rows T, T′ and w.
  - Measured waypoints are black. These are the planned waypoints the aircraft passed within 30 km, at
    the time it passed them, and every turn of the measured track: a course change of more than
    35 degrees above 7 km altitude, where turns within 10 minutes count as one.
  - Planned waypoints are grey. They are shown only ahead of the aircraft, at times estimated from the
    progress along the plan.
  - Labels: a planned waypoint carries its number in the flight plan, counted from 0 as in the
    Mission Support System, never its name. A turn within 30 km of a planned waypoint is that
    waypoint; any other turn is "•". Without a flight plan the turns are numbered 1, 2, ...
  - Labels that would overlap the previous one are hidden, the ticks and lines stay.
- The corner right of the wind rows gives the take-off time and the name of the flight plan and, while
  the IFS is drawn, its run. A line wider than the corner gets a smaller font, down to 5 pt. Below the
  lines is a sketch of the flight in longitude and latitude at equal distances, without a map: the
  route of the flight plan grey, along the great circles between its waypoints as flown, the measured
  track black, every waypoint mark of the flight with its label and colour from the time axis, and the
  aircraft symbol at the cursor. As on the time axis, a
  label that would overlap one shown before it is left out, so not every label of the time axis appears
  in the sketch. The corner takes no room from the panels. Without wind rows the lines are joined into
  one line above the top panel, and there is no sketch.

## Live files

Format as observed on 11 November 2026 (server address: `SOURCE_URL` in `stream.py`):

- One profile per line: `unix_time latitude longitude aircraft_altitude_m stride values…`.
- `T.txt` has values only, on the grid `z_k = k · stride · 100 m`.
- `w.txt`, `u.txt` and `v.txt` have three equal blocks after the five leading numbers: heights in km,
  values, uncertainties.
- `u.txt` and `v.txt` carry no position (latitude, longitude and altitude are 0).
- Fill values are 0.00 and −999.00. Lines can repeat; the line written last for a time stamp counts.

## IFS forecast

- Request for a flight: the box around the track (0.5° margin, rounded outward to whole degrees) on a
  0.1° grid; temperature, wind and omega on the 137 model levels; hourly steps from take-off to one
  hour after landing (3-hourly beyond +90 h, 6-hourly beyond +144 h).
- Run: the newest 00 or 12 UTC run at or before take-off. The quicklook uses the newest downloaded
  run that covers the flight.
- Access: an ECMWF API key in `~/.ecmwfapirc`. The DLR key has had real-time access since
  19 Nov 2026, so `EMBARGO_HOURS = None` in `src/allive/mars.py`: the default run is no newer than
  the newest run in MARS (7 h after its base time), so a flight days ahead gets today's run. A key
  without real-time access receives a field 25 h after its valid time; for such a key set
  `EMBARGO_HOURS = 25`, and `allive plan` prints when the fields are released.
- Virtual lidar: the model-level fields are interpolated linearly in time, latitude and longitude to
  the track and then to geometric height (0–80 km in 200 m steps); `w = −ω R T / (p g)`.

## Code

| module | content |
|---|---|
| `track.py` | flight plan → track, progress along the route, waypoint marks |
| `mars.py` | MARS requests of one forecast run, download, GRIB → netCDF |
| `maps.py` | four-panel maps (2 PVU height with 150 hPa barbs, T′ at 1 hPa, MSLP over 850 hPa wind, T′ at 10 hPa with 300 hPa overlays): requests, GRIB → netCDF, cartopy figures, MP4 |
| `hodographs.py` | wind hodograph figures (3 × 2 locations, one PNG per step) drawn by `allive maps` |
| `levels.py` | model levels → pressure and geometric height |
| `ifs.py` | request for a flight, IFS curtains along the track |
| `stream.py` | the live files: fetch, parse, archive, curtains |
| `filters.py` | T′ |
| `figure.py`, `style.py` | the figure |
| `quicklook.py` | from the files to the figure, watch loop |
| `cli.py` | command line |

Tests: `pip install -e ".[test]"`, then `pytest`.

## Origin of the code

`levels.py` is adapted from `era5_processor.py` of ma-lidar-visualizations (DLR, LGPL-3.0-or-later).
The colormaps, the label helpers, the Butterworth filter and the MARS download are copies from mapy
by the same author, so that allive runs without it.
