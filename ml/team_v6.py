"""Bootstrap the pinned, inference-only V6 release. No fitting or corpus access."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "artifacts/runtime-v6-94e63928"
ARCHIVE_NAME = "ute-v6-94e63928-inference.zip"
ARCHIVE_SHA = "5d7fd95f2f3323d9d6004bc0ef8f8a312eb80419f57e546b9320fd16b8d85920"
MANIFEST_SHA = "3f71cd92fd6c5ffc0e5862d2c4e97589e60a576b34a8ecbe42252722e4ac8b74"
TAG = "v6-94e63928"
ROSTER_SHA = "94e63928687d39f0bf1286f1eb3075ee60f69a3ec37d343c5913f5d779624f37"
ANCHOR = "artifacts/v6sem/anchors.npy"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def team_manifest(root):
    payload = (root / "runtime.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA:
        raise ValueError("V6 manifest checksum mismatch")
    return json.loads(payload)


def unpack(archive, dest):
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("Wrong V6 bundle. Check the release tag and download again.")
    with zipfile.ZipFile(archive) as z:
        payload = z.read("runtime.json")
        if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA:
            raise ValueError("Invalid V6 manifest")
        pairs = json.loads(payload)["pairs"]
        members = {p for r in pairs.values() for p in r["models"]}
        if len(pairs) != 36 or len(members) != 39:
            raise ValueError("Incomplete V6 roster")
        members.update({"runtime.json", ANCHOR})
        if set(z.namelist()) != members or len(z.namelist()) != len(members):
            raise ValueError("Unexpected V6 archive entries")
        for name in members:
            target = dest / name
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError("Unsafe member path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)


RELEASE_URL = (
    f"https://github.com/lwd7071/ute-insight/releases/download/{TAG}/{ARCHIVE_NAME}"
)


def encoder_url(path):
    if path.parent.as_posix() == "artifacts/v6sem/encoder":
        name = "onnx/model.onnx" if path.name == "model.onnx" else "tokenizer.json"
        return (
            "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/"
            + name
        )
    if path.parent.as_posix() != "artifacts/v6affect/visobert":
        raise ValueError("Not a public encoder file")
    return (
        "https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert/resolve/d7738b85200272f10ba8b048d80236c8c582b581/"
        + path.name
    )


def download(url, dest, expected):
    dest.parent.mkdir(exist_ok=True, parents=True)
    print("Downloading", dest.name, flush=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            if sha(dest) != expected:
                raise ValueError(f"Invalid download checksum for {dest.name}")
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def verify(root):
    from ml.inference.v6_live_features import PINS
    from ml.training.v6os36_run import PIN

    cfg = team_manifest(root)
    if cfg["roster"] != PIN or PIN != ROSTER_SHA:
        raise ValueError("V6 roster mismatch")
    pins = {Path(p): h for r in cfg["pairs"].values() for p, h in r["models"].items()}
    pins.update(PINS)
    for path, expect in pins.items():
        full = root / path
        if not full.resolve().is_relative_to(root.resolve()) or sha(full) != expect:
            raise ValueError(
                f"Unexpected file for {path.name}. Restore a clean V6 runtime."
            )
    print(
        "V6 verified: 36 pairs, 39 model files, 8 encoder assets. Test locked.",
        flush=True,
    )


def install(bundle=None, root=RUNTIME):
    if bundle and sha(bundle) != ARCHIVE_SHA:
        raise ValueError("Wrong V6 bundle or incomplete ZIP")
    if root.exists():
        verify(root)
        return
    root.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".setup-v6-") as temp:
        tmp = Path(temp)
        zipped = bundle or tmp / ARCHIVE_NAME
        if not bundle:
            download(RELEASE_URL, zipped, ARCHIVE_SHA)
        staging = tmp / "runtime"
        staging.mkdir()
        unpack(zipped, staging)
        from ml.inference.v6_live_features import PINS

        for path, expected in PINS.items():
            if path.as_posix() != ANCHOR:
                download(encoder_url(path), staging / path, expected)
        verify(staging)
        staging.rename(root)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    install(args.bundle)
