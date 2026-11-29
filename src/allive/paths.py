import os
from contextlib import contextmanager
from pathlib import Path

DATA_ENV = "ALLIVE_DATA"
CHECKOUT = Path(__file__).resolve().parents[2]


def data_dir():
    """The data directory: $ALLIVE_DATA, else data/ of a source checkout, else ~/allive-data."""
    if os.environ.get(DATA_ENV):
        return Path(os.environ[DATA_ENV]).expanduser()
    if (CHECKOUT / "pyproject.toml").is_file():
        return CHECKOUT / "data"
    return Path.home() / "allive-data"


def figure_dir():
    """Directory of the figures."""
    return data_dir() / "figures"


def archive_dir():
    """Directory of the archived raw ALIMA files."""
    return data_dir() / "alima"


def ifs_dir():
    """Directory of the IFS downloads."""
    return data_dir() / "ifs"


@contextmanager
def atomic_target(out, keep_suffix=True):
    """Temporary path beside out, ending in out's suffix if keep_suffix, that replaces out in one step
    when the block succeeds."""
    pid = os.getpid()
    tmp = out.with_name(f"{out.stem}.{pid}.tmp{out.suffix}" if keep_suffix else f"{out.name}.{pid}.tmp")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        yield tmp
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
