from __future__ import annotations

import argparse
import logging
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory, TemporaryFile
from urllib import request
from zipfile import ZipFile

logger = logging.getLogger(__name__)

DATASET_URL = "https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/apple2orange.zip"
DOMAIN_X_DIR = Path("src/data/domain_x")
DOMAIN_Y_DIR = Path("src/data/domain_y")
IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}


def _extract_domain(archive: ZipFile, split: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        staged = Path(temp_dir) / destination.name
        staged.mkdir()
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if (
                not member.is_dir()
                and len(path.parts) == 3
                and path.parts[:2] == ("apple2orange", split)
                and path.suffix.lower() in {".jpg", ".jpeg"}
            ):
                with archive.open(member) as source, (staged / path.name).open("wb") as target:
                    copyfileobj(source, target)

        images = list(staged.iterdir())
        if not images:
            raise ValueError(f"No training JPEGs found in apple2orange/{split}")

        if not destination.exists() or not any(destination.iterdir()):
            staged.rename(destination)
        else:
            for image in images:
                image.replace(destination / image.name)

    logger.info("Extracted %d images to %s", len(images), destination)


def fetch_data(domain_x: Path = DOMAIN_X_DIR, domain_y: Path = DOMAIN_Y_DIR, *, force: bool = False) -> None:
    destinations = {"trainA": domain_x, "trainB": domain_y}
    missing = {
        split: directory
        for split, directory in destinations.items()
        if force or not any(path.suffix.lower() in IMAGE_SUFFIXES and path.is_file() for path in directory.rglob("*"))
    }
    if not missing:
        logger.info("Both image domains are present. Use --force to download them again.")
        return

    logger.info("Downloading %s", DATASET_URL)
    with TemporaryFile() as download:
        with request.urlopen(DATASET_URL, timeout=60) as response:
            copyfileobj(response, download)
        with ZipFile(download) as archive:
            for split, directory in missing.items():
                _extract_domain(archive, split, directory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the CycleGAN Apple-to-Orange training images.")
    parser.add_argument("--force", action="store_true", help="Redownload and refresh the reference images")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    fetch_data(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
