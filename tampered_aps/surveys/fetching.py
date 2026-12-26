"""Get the archives of the data sets from their publishers.

`downloads.json` names the address, the SHA-256 of the archive that my results come from, and the
folders in it that are needed. An archive with another checksum is refused: its scans could be
others than mine.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

ARCHIVES = json.loads(Path(__file__).with_name("downloads.json").read_text(encoding="utf-8"))


def digest_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def refuse_another(path: Path, source: dict, advice: str) -> None:
    if (found := digest_of(path)) != source["sha256"]:
        raise ValueError(
            f"{path}: SHA-256 is {found}, that of my copy is {source['sha256']}. {advice}"
        )


def get(survey: str, data: Path) -> None:
    """Leaves the archive next to the unpacked folder. What is there already is not downloaded
    again."""
    source = ARCHIVES[survey]
    archive = data / "archives" / f"{survey}.zip"
    unfinished = archive.with_suffix(".unfinished")
    if archive.exists():
        refuse_another(archive, source, "Move it away to download it again")
    else:
        print(f"{survey}: about {source['megabytes']} MB from {source['url']}", flush=True)
        archive.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(source["url"], timeout=60) as answer, unfinished.open("wb") as file:
            copyfileobj(answer, file)
        # a connection that breaks off looks like the end of the file
        refuse_another(
            unfinished,
            source,
            "Run it again; if the checksum stays the same, the publisher has changed the file",
        )
        unfinished.replace(archive)
    with ZipFile(archive) as packed:  # `extract` keeps every file below the folder it is given
        wanted = [n for n in packed.namelist() if n.startswith(tuple(source["folders"]))]
        packed.extractall(data / survey, wanted)
    print(f"{survey}: {len(wanted)} files and folders in {data / survey}", flush=True)
