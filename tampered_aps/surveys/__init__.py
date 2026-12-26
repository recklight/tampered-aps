"""One module per public data set, each with `read(folder, part)`.

`folder` is where the archive was unpacked. The part "map" is what a map is made of, "test" what is
located on it. A reader opens no file of another part.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from ..radiomap import Scans

TITLES = {
    "uji_library": "UJI library",
    "uminho": "Minho",
    "dlu_library": "DLULIB",
    "uji_buildings": "UJIIndoorLoc",
    "tuji_phones": "TUJI1",
}


def read(survey: str, data: Path, part: str = "map") -> Scans:
    folder = Path(data) / survey
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is missing; `tampered-aps download {survey}` fills it")
    return import_module(f"{__name__}.{survey}").read(folder, part)


def no_such_part(survey: str, part: str) -> ValueError:
    return ValueError(f"{TITLES[survey]} has no part {part!r}")
