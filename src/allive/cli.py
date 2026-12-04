import argparse
import datetime as dt
from functools import partial
from xml.etree.ElementTree import ParseError

from allive import ifs, maps, mars, quicklook, track
from allive.figure import FIELDS
from allive.filters import DEFAULT_TP_FILTER, RADIUS_HOURS, RADIUS_KM, TP_FILTERS
from allive.stream import SOURCE_URL
from allive.utc import iso_seconds

MAX_CLOCK_CHARS = 5


def run_base(text):
    """Forecast run base (00 or 12 UTC) from an ISO string, for argparse."""
    try:
        base = dt.datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an ISO time: {text}")
    if base.hour % mars.BASE_CYCLE_HOURS or base.minute or base.second or base.tzinfo:
        raise argparse.ArgumentTypeError(f"{text} is not a naive 00 or 12 UTC run time")
    return base


def map_area(text):
    """N/W/S/E area in degrees as normalised text, for argparse."""
    try:
        west, east, south, north = maps.area_bounds(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text} is not four numbers N/W/S/E")
    if not (0 <= south < north <= 90 and -180 <= west < east <= 180):
        raise argparse.ArgumentTypeError(f"{text} needs 0 <= S < N <= 90 and -180 <= W < E <= 180")
    return mars.area_text(north, west, south, east)


def last_step(text):
    """Last forecast step in hours that the IFS step grid covers, for argparse."""
    try:
        hours = int(text)
        if hours < 0:
            raise ValueError(f"{text} h is negative")
        ifs.forecast_steps(0, hours)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error))
    return hours


def readable_plan(text):
    """Path of a flight plan that can be read, for argparse."""
    try:
        track.read_flight_plan(text)
    except (OSError, ValueError, KeyError, ParseError) as error:
        raise argparse.ArgumentTypeError(f"{type(error).__name__}: {error}")
    return text


def clock_or_iso(text):
    """HH or HH:MM as a time of day, anything else as an ISO datetime, for argparse."""
    try:
        if text.replace(":", "").isdigit() and len(text) <= MAX_CLOCK_CHARS:
            hour, _, minute = text.partition(":")
            return dt.time(int(hour), int(minute or 0))
        return dt.datetime.fromisoformat(text.upper())
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{error}; use HH, HH:MM or an ISO time")


def add_flight_arguments(parser, required):
    """The arguments that define a flight: departure time and ground speed."""
    hint = "" if required else " (required with --flight)"
    parser.add_argument("--departure", type=iso_seconds, metavar="ISO", required=required,
                        help=f"departure time, UTC, e.g. 2026-11-10T05:30{hint}")
    parser.add_argument("--speed", type=float, default=track.DEFAULT_SPEED_MS, metavar="MS",
                        help="ground speed of the planned track (default: %(default)s m/s)")


def add_plot_parser(commands):
    """The plot subcommand: the ALIMA quicklook."""
    p = commands.add_parser("plot", description="Real-time quicklook of the ALIMA lidar profiles.")
    p.add_argument("source", nargs="?", default=SOURCE_URL,
                   help="base URL (http/https) or local directory with T.txt, w.txt, u.txt, v.txt")
    p.add_argument("--watch", nargs="?", type=float, const=quicklook.DEFAULT_WATCH_S, default=None,
                   metavar="SECONDS", help="keep running, re-fetch every SECONDS (60 if omitted) "
                   "and redraw when any file changed")
    p.add_argument("--hours", type=float,
                   help="show only the last H hours of measurements (of the track when there are none)")
    p.add_argument("--zlim", nargs=2, type=float, default=quicklook.DEFAULT_ZLIM_KM,
                   metavar=("ZMIN_KM", "ZMAX_KM"),
                   help="altitude limits in km (default: {:g} {:g})".format(*quicklook.DEFAULT_ZLIM_KM))
    p.add_argument("--panels", nargs="+", choices=list(FIELDS), default=quicklook.DEFAULT_PANELS,
                   help="panel rows from top to bottom (t, tp, tpr, w, u, v; tpr is T' with the mean "
                   f"within {RADIUS_KM:g} km and {RADIUS_HOURS:g} h removed)")
    p.add_argument("--tp-filter", choices=list(TP_FILTERS), default=DEFAULT_TP_FILTER,
                   help="how T' of the tp row is computed: vertical Butterworth high-pass, the mean profile "
                   "of each leg between two waypoints removed, or the tpr filter (mean of all profiles "
                   f"within {RADIUS_KM:g} km and {RADIUS_HOURS:g} h removed) (default: %(default)s)")
    p.add_argument("--w-offset", type=float, default=0.0, metavar="M_S",
                   help="subtract this from the measured vertical wind, a provisional bias correction; the w "
                   "row label then shows it (default: %(default)g)")
    p.add_argument("--final-t", metavar="NETCDF",
                   help="draw the temperature rows from this final temperature file instead of T.txt; "
                   "positions, winds and the track stay from the live files")
    p.add_argument("--above-aircraft", action="store_true",
                   help="height grid starts at each profile's aircraft altitude, not at sea level")
    p.add_argument("--flight", type=readable_plan, metavar="PLAN",
                   help="flight plan (.ftml or .kml) for the IFS virtual curtains")
    add_flight_arguments(p, required=False)
    p.add_argument("--time", type=clock_or_iso, metavar="WHEN", help="cursor and profile time: HH, "
                   "HH:MM or ISO UTC (default: newest measured profile, else 30 min after take-off)")
    p.add_argument("--ifs-only", action="store_true", help="do not read the measurements")
    p.set_defaults(handler=partial(run_plot, p))


def add_ifs_parser(commands, name, description):
    """A subcommand that plans or runs the IFS download of a flight plan."""
    p = commands.add_parser(name, description=description)
    p.add_argument("flight_plan", type=readable_plan, metavar="PLAN", help="flight plan file (.ftml or .kml)")
    add_flight_arguments(p, required=True)
    p.add_argument("--base", type=run_base, metavar="ISO",
                   help="forecast run to use, 00 or 12 UTC, e.g. 2026-11-13T00 (default: newest usable)")
    p.set_defaults(handler=run_ifs)


def add_maps_parser(commands):
    """The maps subcommand: four-panel maps and wind hodographs from an IFS run."""
    p = commands.add_parser("maps", description="Four-panel maps of an IFS run (T' at 1 and 10 hPa, 2 PVU "
                            "height, MSLP, winds) and wind hodographs at six mountain-wave locations, each "
                            "as PNGs and an MP4.")
    p.add_argument("--base", type=run_base, metavar="ISO",
                   help="forecast run, 00 or 12 UTC, e.g. 2026-11-27T12 (default: newest in MARS)")
    p.add_argument("--area", type=map_area, default=maps.DEFAULT_AREA, metavar="N/W/S/E",
                   help="map area in degrees (default: %(default)s)")
    p.add_argument("--last-step", type=last_step, default=maps.DEFAULT_LAST_STEP, metavar="H",
                   help="last forecast step in hours, for maps and hodographs (default: %(default)s)")
    p.set_defaults(handler=run_maps)


def run_maps(args):
    """Unless both netcdf files are current, download the missing GRIB files and convert them; then draw the
    maps and the hodographs."""
    maps.make(args.base or maps.newest_base(args.last_step), args.area, args.last_step)


def run_plot(parser, args):
    """Check the combination of options of the plot subcommand and run the quicklook."""
    if args.flight and args.departure is None:
        parser.error("--departure is required with --flight")
    if args.ifs_only and args.watch is not None:
        parser.error("--ifs-only draws once and cannot be combined with --watch")
    if args.final_t and args.ifs_only:
        parser.error("--final-t needs the measurements, so it cannot be combined with --ifs-only")
    quicklook.watch(args)


def run_ifs(args):
    """Build the planned track and the download config and run the plan or download stage."""
    planned = track.planned_flight(args.flight_plan, args.departure, args.speed)
    try:
        cfg = ifs.flight_config(args.flight_plan, planned, args.base)
    except ValueError as error:
        raise SystemExit(str(error))
    notice, released = ifs.release_notice(cfg)
    if args.command == "plan":
        mars.plan(cfg)
        if not released:
            print(notice)
    elif released:
        mars.download(cfg)
    else:
        raise SystemExit(notice)


def main(argv=None):
    """Command line entry point: plot, plan, download or maps."""
    parser = argparse.ArgumentParser(prog="allive",
                                     description="ALIMA real-time quicklook with IFS curtains.")
    commands = parser.add_subparsers(dest="command", required=True)
    add_plot_parser(commands)
    add_ifs_parser(commands, "plan", "Print the MARS requests of the IFS download for a flight plan.")
    add_ifs_parser(commands, "download", "Run the IFS download for a flight plan.")
    add_maps_parser(commands)
    args = parser.parse_args(argv)
    args.handler(args)
