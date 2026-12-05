import argparse
import datetime as dt

import numpy as np
import pytest
import xarray as xr

from allive import cli, filters, final_t, ifs, levels, maps, mars, stream, track
from allive.figure import spread_centres, wind_groups
from allive.utc import time_clusters

DEPARTURE = "2026-11-10T05:30"
DEPARTURE_S = dt.datetime.fromisoformat(DEPARTURE).replace(tzinfo=dt.timezone.utc).timestamp()
BASE = dt.datetime(2026, 11, 10, 0)
WAYPOINTS = ((10.0, 50.0, 0.0), (10.0, 51.0, 340.0), (10.5, 51.5, 360.0), (11.0, 51.5, 360.0),
             (11.0, 52.0, 360.0), (10.5, 52.0, 360.0), (10.5, 51.5, 360.0), (10.0, 50.5, 0.0))
NAMES = ("EDMO", "", "", "", "", "", "", " EDMO ")
FTML = """<?xml version="1.0" encoding="utf-8"?>
<FlightTrack><ListOfWaypoints>
{}
</ListOfWaypoints></FlightTrack>
"""
WAYPOINT = '<Waypoint flightlevel="{2}" lat="{1}" location="{3}" lon="{0}"><Comments></Comments></Waypoint>'
KML = """<?xml version="1.0" encoding="utf-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document>
{}
<Placemark><name>route</name><LineString><coordinates>9,48,0 10,50,0</coordinates></LineString></Placemark>
</Document></kml>
"""
KML_POINT = "<Placemark><name>{0}</name><Point><coordinates>{1},{2},{3}</coordinates></Point></Placemark>"
KML_POINTS = (("MAH - Way point", 9.5, 48.5, 10000), ("MAH again - Way point", 9.5, 48.5, 10000),
              ("Germany - Country intersection", 10.0, 49.0, 0), ("ALOSO - Way point", 11.0, 50.0, 11500))
SLOW_SPEED_MS = 40.0
FIX_STEP_S = 30.0
STRIDE = 1
LEVEL_STEP_M = STRIDE * stream.DZ_M
TEMPERATURE_K = 250.0
HOURLY_WARMING_K = 10.0
SURFACE_PRESSURE_PA = 1.0e5


def write_plan(path):
    """Write the test flight plan as FTML and return its path."""
    path.write_text(FTML.format("\n".join(WAYPOINT.format(*w, name) for w, name in zip(WAYPOINTS, NAMES))))
    return path


def line(when, lat, lon, alt, numbers):
    """One stream line of bytes: unix time, position, aircraft altitude, stride and numbers."""
    return (f"{when} {lat} {lon} {alt} {STRIDE} " + " ".join(str(n) for n in numbers) + "\n").encode()


def three_blocks(first_km, values):
    """Heights in km, values and uncertainties of the three-block layout."""
    heights = first_km + np.arange(len(values)) * LEVEL_STEP_M / 1000.0
    return [*heights, *values, *np.zeros(len(values))]


def test_flight_plan_to_track(tmp_path):
    """Track times increase, end at the landing point and keep the delay of the cruise fixes after the
    newest one; areas round outward."""
    plan = write_plan(tmp_path / "plan.ftml")
    planned = track.planned_flight(plan, DEPARTURE_S, track.DEFAULT_SPEED_MS)
    assert np.all(np.diff(planned["time"]) > 0)
    assert (planned["lon"][-1], planned["lat"][-1]) == pytest.approx(WAYPOINTS[-1][:2])
    plan_data = track.read_flight_plan(plan)
    kml = tmp_path / "plan.kml"
    kml.write_text(KML.format("\n".join(KML_POINT.format(*point) for point in KML_POINTS)))
    route = track.read_flight_plan(kml)
    assert route["name"] == ["MAH", "ALOSO"] and list(route["lon"]) == [9.5, 11.0]
    assert list(route["lat"]) == [48.5, 50.0] and list(route["alt"]) == [10000.0, 11500.0]
    with pytest.raises(ValueError, match="supported"):
        track.read_flight_plan(tmp_path / "plan.gpx")
    dense = track.planned_track(plan_data, DEPARTURE_S, SLOW_SPEED_MS, FIX_STEP_S)
    delay_s, kept = 420.0, slice(dense["time"].size // 5, -(dense["time"].size // 5))
    fixes = {key: dense[key][kept] for key in track.TRACK_KEYS}
    fixes["time"] = fixes["time"] + delay_s
    expected = DEPARTURE_S + track.leg_geometry(plan_data)[2] / SLOW_SPEED_MS + delay_s
    assert fixes["alt"].max() > track.MIN_TURN_ALTITUDE_M
    parked = {key: np.repeat(dense[key][:1], 3) for key in track.TRACK_KEYS}
    assert track.route_progress(plan_data, parked, DEPARTURE_S, SLOW_SPEED_MS) is None
    progress = track.route_progress(plan_data, fixes, DEPARTURE_S, SLOW_SPEED_MS)
    retimed = track.planned_track(plan_data, DEPARTURE_S, SLOW_SPEED_MS, FIX_STEP_S, progress)
    merged = track.merge_fixes(retimed, fixes, dense["time"])
    later = merged["time"] > fixes["time"][-1]
    assert later.any()
    for key in ("lon", "lat"):
        shifted = np.interp(merged["time"][later] - delay_s, dense["time"], dense[key])
        assert merged[key][later] == pytest.approx(shifted, abs=0.02)
    marks = track.waypoint_marks(plan_data, fixes, progress, DEPARTURE_S, SLOW_SPEED_MS)
    flown = marks["measured"]
    assert marks["label"][:flown.sum()] == ["1", "2", "3", "4", "5", "6"]
    assert marks["time"][flown] == pytest.approx(expected[1:7], abs=120.0)
    ahead = expected > fixes["time"][-1]
    assert marks["label"][flown.sum():] == [str(k) for k in np.flatnonzero(ahead)]
    assert marks["time"][~flown] == pytest.approx(expected[ahead], abs=60.0)
    places = np.c_[plan_data["lon"], plan_data["lat"]][np.r_[1:7, np.flatnonzero(ahead)]]
    assert np.c_[marks["lon"], marks["lat"]] == pytest.approx(places, abs=0.05)
    assert track.waypoint_marks(None, fixes, None, None, SLOW_SPEED_MS)["label"] == ["1", "2", "3", "4"]
    step = np.arange(20)
    corner = {"time": 30.0 * np.arange(40), "lon": np.r_[np.full(20, 10.0), 10.0 + 0.054 * (step + 1)],
              "lat": np.r_[0.054 * step, np.full(20, 0.054 * 19)], "alt": np.full(40, 1.0e4)}
    asked = np.array([400.0, 569.0, 570.0, 690.0, 700.0, 900.0])
    assert list(track.turning(asked, corner)) == [False, False, True, True, False, False]
    north, west, south, east = (float(v) for v in ifs.mars_area(planned).split("/"))
    assert all(v == round(v) for v in (north, west, south, east))
    assert 0 <= north - (planned["lat"].max() + ifs.AREA_MARGIN_DEG) < ifs.AREA_ROUND_DEG
    assert 0 <= planned["lon"].min() - ifs.AREA_MARGIN_DEG - west < ifs.AREA_ROUND_DEG
    assert south <= planned["lat"].min() - ifs.AREA_MARGIN_DEG and east >= planned["lon"].max()


def test_forecast_request(monkeypatch):
    """Steps bracket the grid, the config of a fixed track is as expected, the base follows the embargo,
    the maps requests are twelve kinds per chunk of 24 steps and one surface field, the hodograph profiles
    the mean within 50 km over the model levels."""
    assert ifs.forecast_steps(5, 7) == [5, 6, 7]
    assert ifs.forecast_steps(89, 91) == [89, 90, 93]
    assert ifs.forecast_steps(145, 146) == [144, 150]
    for first, last in ((-1, 5), (0, 241)):
        with pytest.raises(ValueError):
            ifs.forecast_steps(first, last)
    fixed = {"time": np.array([DEPARTURE_S, DEPARTURE_S + 3600.0]), "lat": np.array([48.2, 49.1]),
             "lon": np.array([10.3, 11.7]), "alt": np.array([0.0, 0.0])}
    cfg = ifs.flight_config("plans/plan.ftml", fixed)
    assert cfg["name"] == "ifs_plan_50_9_47_13_s005-008"
    assert (cfg["base"], cfg["steps"], cfg["area"]) == ("2026-11-10T00:00", [5, 6, 7, 8], "50/9/47/13")
    assert cfg["step_chunks"] == [(5, 8)] and cfg["parallel"] == 3
    first_valid = dt.datetime(2026, 11, 10, 5)
    monkeypatch.setattr(ifs, "utc_now", lambda: dt.datetime(2026, 11, 10, 3))
    assert ifs.default_base(first_valid) == dt.datetime(2026, 11, 9, 12)
    monkeypatch.setattr(mars, "EMBARGO_HOURS", 25)
    assert ifs.default_base(first_valid) == BASE
    base = dt.datetime(2026, 11, 28, 12)
    map_cfg = maps.maps_config(base, maps.DEFAULT_AREA, maps.DEFAULT_LAST_STEP)
    assert map_cfg["parallel"] == mars.MAX_PARALLEL
    assert map_cfg["step_chunks"] == [(0, 23), (24, 47), (48, 71), (72, 105), (108, 210), (216, 240)]
    assert cli.map_area("85.0/-35/45/15") == "85/-35/45/15"
    for bad in ("85/-35/45/200", "45/-35/85/15", "85/-35/-10/15"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.map_area(bad)
    assert cli.last_step("24") == 24
    for bad in ("-5", "300"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.last_step(bad)
    pytest.importorskip("cartopy")
    requests = maps.map_requests(map_cfg)
    assert len(requests) == 73
    common = {"class": "od", "stream": "oper", "expver": "1", "type": "fc", "date": "2026-11-28",
              "time": "12", "levtype": "pl", "area": "86.5/-93/40.5/70"}
    steps = "24/25/26/27/28/29/30/31/32/33/34/35/36/37/38/39/40/41/42/43/44/45/46/47"
    expected = {
        "full": {"levelist": "1", "param": "130", "grid": "0.1/0.1", "truncation": "none",
                 "intgrid": "O1280"},
        "t63": {"levelist": "1", "param": "130", "grid": "0.1/0.1", "truncation": "63",
                "intgrid": "O1280"},
        "uvz300": {"levelist": "300", "param": "129/131/132", "grid": "0.25/0.25"},
        "uv850": {"levelist": "850", "param": "131/132", "grid": "0.25/0.25"},
        "msl": {"levtype": "sfc", "param": "151", "grid": "0.25/0.25"},
        "full10": {"levelist": "10", "param": "130", "grid": "0.1/0.1", "truncation": "none",
                   "intgrid": "O1280"},
        "t63_10": {"levelist": "10", "param": "130", "grid": "0.1/0.1", "truncation": "63",
                   "intgrid": "O1280"},
        "uvz1": {"levelist": "1", "param": "129/131/132", "grid": "0.25/0.25"},
        "uv150": {"levelist": "150", "param": "131/132", "grid": "0.25/0.25"},
        "pv2": {"levtype": "pv", "levelist": "2000", "param": "129", "grid": "0.25/0.25"},
        "hodo_ml_tuv": {"levtype": "ml", "levelist": "1/to/137", "param": "130/131/132", "grid": "0.25/0.25",
                        "area": "78.75/-20.25/61/18.25"},
        "hodo_ml_lnsp": {"levtype": "ml", "levelist": "1", "param": "152", "grid": "0.25/0.25",
                         "area": "78.75/-20.25/61/18.25"},
    }
    for (req, target), (kind, keywords) in zip(requests[12:24], expected.items(), strict=True):
        assert req == {**common, **keywords, "step": steps}
        assert target.endswith(f"/ifs_t1hPa_85_-50_45_30_26112812-{kind}-s024-047.grb")
    assert maps.download_box("90/-180/60/180", 0.25) == "90/-180/48/179.75"
    surface_request, surface_target = requests[-1]
    assert surface_request["type"] == "an" and "step" not in surface_request
    assert surface_target.endswith("/ifs_t1hPa_85_-50_45_30_26112812-hodo_ml_z.grb")
    assert mars.expected_fields(requests[10][0]) == 24 * 3 * 137
    lat, lon = np.arange(61.0, 78.76, 0.25), np.arange(-20.25, 18.26, 0.25)
    dims = ("time", "hybrid", "latitude", "longitude")
    ones = np.ones((1, 137, lat.size, lon.size), dtype=np.float32)
    record = xr.Dataset({"t": (dims, 250.0 * ones), "u": (dims, ones * lat[:, None]),
                         "v": (dims, 2.0 * ones), "lnsp": (dims, np.log(1e5) * ones)},
                        coords={"time": [np.datetime64("2026-12-04T00")], "hybrid": np.arange(1.0, 138.0),
                                "latitude": lat, "longitude": lon})
    surface = xr.DataArray(np.zeros((lat.size, lon.size)), dims=dims[2:],
                           coords={"latitude": lat, "longitude": lon})
    profiles = maps.hodograph_profiles([record], surface)
    assert profiles["u"].dims == ("time", "location", "level") and profiles["level"][0] == 137
    iceland = profiles.sel(location="Iceland").isel(time=0)
    assert float(iceland["u"][0]) == pytest.approx(64.8, abs=0.1) and float(iceland["v"][0]) == 2.0
    assert 0.0 < float(iceland["height"][0]) < 0.05 and float(iceland["height"][-1]) > 60.0
    assert bool((iceland["height"].diff("level") > 0).all())
    with pytest.raises(SystemExit):
        maps.download_box("85/100/45/180", 0.25)


def test_stream_formats(tmp_path):
    """Line layouts, repeated timestamps, unterminated lines, invalid values and the flight window."""
    when = 1794289322
    meta, heights, values = stream.parse_line(line(when, 49.0, 10.2, 10000, [200, 201, 202]))
    assert heights is None and list(values) == [200, 201, 202] and meta[4] == STRIDE
    meta, heights, values = stream.parse_line(line(when, 0, 0, 0, three_blocks(10.0, [3.0, 4.0, 5.0])))
    assert list(heights) == pytest.approx([10000.0, 10000.0 + LEVEL_STEP_M, 10000.0 + 2 * LEVEL_STEP_M])
    assert list(values) == [3.0, 4.0, 5.0]
    payload = (line(when, 49.0, 10.2, 10000, [1, 2, 3]) + line(when, 49.0, 10.2, 10000, [4, 5, 6])
               + line(when + 1, 0, 0, 0, [7, 8, 9]) + line(when + 2, 49.0, 10.2, 10000, [1, 2, 3])[:-1])
    raw = stream.parse_profiles(payload)
    assert list(raw["time"]) == [when, when + 1] and list(raw["values"][0]) == [4, 5, 6]
    assert list(stream.located(raw)) == [True, False]
    bad = stream.parse_profiles(line(when, 49.0, 10.2, 10000, [250, 0.0, 251, -999, 252, 500, 253, 254]))
    data = stream.build_curtain(bad, stream.VALID_RANGE["T.txt"], False)["data"][0]
    assert list(np.isnan(data)) == [False, True, False, True, False, True, False, False]
    flight = b"".join(line(when + s, 49.0, 10.2, 10000, [1]) for s in (0, 7000, 14000, 21201))
    parsed = {**dict.fromkeys(stream.VALID_RANGE), "T.txt": stream.parse_profiles(flight)}
    kept = stream.flight_profiles(parsed, {"time": np.array([when, when + 1000.0])})
    assert list(kept["T.txt"]["time"] - when) == [0, 7000, 14000]
    offset, altitude = 1795046400, 50 + 100 * np.arange(6)
    temperature = np.array([[0.0, 210.0, 211.0, 0.0, 0.0, 0.0], [np.nan, 5.0, 220.0, 221.0, 0.0, 0.0],
                            [0.0] * 6, [230.0] * 6], dtype="float32")
    stamp_ms = np.array([0, 60000, 7200000, 7400000], "uint32")
    xr.Dataset({"time_offset": ("value", np.array([offset], "uint32")),
                "temperature": (("time", "altitude"), temperature),
                "integration_start_time": ("time", stamp_ms - 30000),
                "integration_end_time": ("time", stamp_ms + 30000)},
               {"time": ("time", stamp_ms),
                "altitude": ("altitude", altitude.astype("uint32"))}).to_netcdf(tmp_path / "final.nc")
    fixes = {"time": offset + np.array([-60.0, 0.0, 120.0]), "lon": np.array([179.0, -179.0, -177.0]),
             "lat": np.full(3, 10.0), "alt": np.full(3, 1e4)}
    curtain, counts = final_t.final_curtain(tmp_path / "final.nc", fixes, offset + np.array([7500.0]))
    assert counts == {"read": 4, "turns": 0, "scans": 1}
    assert list(curtain["time"]) == [offset, offset + 60, offset + 7200]
    assert np.allclose(curtain["z"], altitude[:4]) and curtain["dz"] == 100.0
    assert np.isnan(curtain["data"][:, 0]).all() and np.isnan(curtain["data"][1, 1])
    assert np.allclose([curtain["lon"][0], curtain["lat"][0], curtain["lon"][1], curtain["lat"][1]],
                       [-179.0, 10.0, -178.0, 10.0])
    assert np.isnan(curtain["lon"][2]) and "2 positioned" in final_t.describe_final(curtain, counts)


def test_wind_layout():
    """Wind sub-axes keep the order and spacing inside the panel; profiles cluster by time gap; planned
    times fit the panel, 15 min from the measured and one sub-axes width from earlier planned ones."""
    rng = np.random.default_rng(1)
    xlim, width = (0.0, 10000.0), 1000.0
    for _ in range(20):
        times = np.sort(rng.uniform(*xlim, size=int(rng.integers(1, 6))))
        centres = spread_centres(times, width, xlim)
        assert np.all(np.diff(centres) >= width - 1e-6)
        assert centres[0] >= xlim[0] + width / 2 - 1e-6 and centres[-1] <= xlim[1] - width / 2 + 1e-6
    clusters = time_clusters(np.array([0.0, 800.0, 1600.0, 3000.0, 3500.0]), 1000.0)
    assert [list(c) for c in clusters] == [[0, 1, 2], [3, 4]]
    panel = {"IFS": {"time": np.arange(*xlim, 60.0)},
             "ALIMA": {"time": np.array([5000.0]), "data": np.ones((1, 1))}}
    planned = np.array([0.0, 100.0, 1500.0, 1600.0, 3000.0, 5500.0, 6000.0, 9800.0])
    shown = [group["time"] for group in wind_groups(panel, planned, xlim, width)]
    assert shown == [1500.0, 3000.0, 5000.0, 6000.0]


def write_ifs(cfg):
    """Write a tiny IFS file pair under the names the config expects: isothermal columns that warm by
    HOURLY_WARMING_K per step, so that the temperature row has a contour line to draw."""
    north, west, south, east = (float(v) for v in cfg["area"].split("/"))
    times = [BASE + dt.timedelta(hours=h) for h in cfg["steps"]]
    coords = {"level": np.arange(1.0, 138.0), "latitude": np.linspace(south, north, 3),
              "longitude": np.linspace(west, east, 3)}
    shape = (len(times), 137, 3, 3)
    ml = xr.Dataset({name: (("time", "level", "latitude", "longitude"), np.full(shape, value, "float32"))
                     for name, value in (("t", TEMPERATURE_K), ("w", 0.0), ("u", 0.0), ("v", 0.0))},
                    {"time": times, **coords})
    ml["t"] = ml["t"] + HOURLY_WARMING_K * xr.DataArray(np.arange(len(times), dtype="float32"), dims="time")
    p_times = [BASE, *times]
    p_coords = {**coords, "level": [1.0], "time": p_times}
    p_shape = (len(p_times), 1, 3, 3)
    p = xr.Dataset({"z": (("time", "level", "latitude", "longitude"), np.zeros(p_shape, "float32")),
                    "lnsp": (("time", "level", "latitude", "longitude"),
                             np.full(p_shape, np.log(SURFACE_PRESSURE_PA), "float32"))}, p_coords)
    file_ml, file_ml_p = mars.netcdf_files(cfg)
    file_ml.parent.mkdir(parents=True, exist_ok=True)
    ml.to_netcdf(file_ml)
    p.to_netcdf(file_ml_p)
    return file_ml, file_ml_p


def test_pipeline_and_levels(tmp_path, monkeypatch, capsys):
    """The plot command writes one figure per T' filter with the IFS layer, leg means split at the marks;
    model levels of an isothermal column are hydrostatic."""
    monkeypatch.setenv("ALLIVE_DATA", str(tmp_path))
    plan = write_plan(tmp_path / "plan.ftml")
    planned = track.planned_flight(plan, DEPARTURE_S, track.DEFAULT_SPEED_MS)
    files = write_ifs(ifs.flight_config(plan, planned, BASE))
    source = tmp_path / "source"
    source.mkdir()
    levels_m = 500.0 * np.arange(60) + 5000.0
    for name, base_value in (("T.txt", 220.0), ("w.txt", 0.5), ("u.txt", 20.0), ("v.txt", -10.0)):
        values = base_value + np.sin(levels_m / 3000.0)
        lines = b"".join(
            line(int(DEPARTURE_S) + 600 + 30 * k, planned["lat"][5], planned["lon"][5], 10000,
                 values if name in ("T.txt", "w.txt") else three_blocks(5.0, values))
            for k in range(3))
        (source / name).write_bytes(lines)
    cli.main(["plot", str(source), "--flight", str(plan), "--departure", DEPARTURE])
    cli.main(["plot", str(source), "--flight", str(plan), "--departure", DEPARTURE,
              "--tp-filter", "leg-mean", "--panels", "tp"])
    assert len(list((tmp_path / "figures").glob("*.png"))) == 2
    assert "IFS" not in capsys.readouterr().out
    primes = filters.leg_mean_primes(np.array([[1.0, np.nan], [3.0, np.nan], [5.0, 2.0]]),
                                     np.array([0.0, 1.0, 2.0]), np.array([2.0]))
    assert np.allclose(primes, [[-1.0, np.nan], [1.0, np.nan], [0.0, 0.0]], equal_nan=True)
    lat = 40.0 + 0.125 * np.arange(120)
    sine = np.sin(2.0 * np.pi * np.arange(120) / 12.0)
    column = np.stack([sine + 5.0, np.full(120, np.nan), sine], axis=1)
    lon = np.full(120, 10.0)
    lon[7] = np.nan
    time_s = 60.0 * np.arange(120)
    primes = filters.radius_primes(column, lon, lat, time_s)
    assert np.allclose(primes[30:-30, 0], sine[30:-30], atol=0.3) and np.isnan(primes[:, 1]).all()
    assert np.isnan(primes[7]).all() and np.isfinite(primes[20, 2])
    time_s[60:] += (filters.RADIUS_HOURS + 1.0) * 3600.0
    assert np.allclose(filters.radius_primes(column, lon, lat, time_s)[:60],
                       filters.radius_primes(column[:60], lon[:60], lat[:60], time_s[:60]), equal_nan=True)
    ds = ifs.open_ifs(*files).isel(time=[0], latitude=[0], longitude=[0]).copy(deep=True)
    z = np.arange(0.0, 60001.0, 1000.0)
    result = levels.on_heights(ds, levels.coefficients(), z, ("t", "p"), "geom_height")
    column = result.isel(time=0, latitude=0, longitude=0)
    geopotential = levels.EARTH_RADIUS * z / (levels.EARTH_RADIUS + z)
    expected = SURFACE_PRESSURE_PA * np.exp(-levels.GRAVITY * geopotential / (levels.R_DRY * TEMPERATURE_K))
    assert np.allclose(column["t"].values[1:], TEMPERATURE_K, atol=1e-3)
    assert np.allclose(column["p"].values, expected, rtol=0.05)
