import subprocess
import sys
from io import BytesIO
from pathlib import Path
from urllib import request
from zipfile import ZipFile

from scripts import fetch_data

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_fetch_data_keeps_training_jpegs_and_supports_force(tmp_path, monkeypatch):
    download = BytesIO()
    with ZipFile(download, "w") as archive:
        archive.writestr("apple2orange/trainA/apple.jpg", b"apple")
        archive.writestr("apple2orange/trainB/orange.jpg", b"orange")
        archive.writestr("apple2orange/testA/held-out.jpg", b"test")
        archive.writestr("apple2orange/trainB/notes.txt", b"not an image")
        archive.writestr("apple2orange/trainA/../../outside.jpg", b"unexpected path")

    requests = []

    def open_archive(url, *, timeout):
        requests.append(url)
        return BytesIO(download.getvalue())

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(request, "urlopen", open_archive)
    assert fetch_data.main([]) == 0
    files = {path.relative_to(tmp_path).as_posix(): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert files == {
        "src/data/domain_x/apple.jpg": b"apple",
        "src/data/domain_y/orange.jpg": b"orange",
    }

    apple = tmp_path / "src/data/domain_x/apple.jpg"
    apple.write_bytes(b"local image")
    assert fetch_data.main([]) == 0
    assert apple.read_bytes() == b"local image"
    assert len(requests) == 1

    assert fetch_data.main(["--force"]) == 0
    assert apple.read_bytes() == b"apple"
    assert len(requests) == 2


def test_fetch_data_cli_help_from_repository_root():
    result = subprocess.run(
        [sys.executable, "-m", "scripts.fetch_data", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--force" in result.stdout
