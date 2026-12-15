"""Pack the hash-bound GLMR inference release as one flat Kaggle model attachment."""

import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from src.common.content_hash import file_sha256

RELEASE = "formula-i4-hard-v1"
MANIFEST_SHA256 = "9ae74bb025d7192287a85139c64b871a25d7388f196cda709accba8aa01fad03"
BUNDLE = Path("models/glmr") / RELEASE / "inference.bundle"


def pack(data: Path) -> Path:
    root = data / BUNDLE.parent
    manifest = root / "manifest.json"
    if file_sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("the GLMR release differs from the held-confirmation model")
    files = json.loads(manifest.read_text())["files"] | {"manifest.json": MANIFEST_SHA256}
    output = data / BUNDLE
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / output.name
        with zipfile.ZipFile(staged, "w") as archive:
            for name, digest in sorted(files.items()):
                path = root / name
                if file_sha256(path) != digest:
                    raise ValueError(f"{name} differs from the verified GLMR release")
                with path.open("rb") as source, archive.open(zipfile.ZipInfo(name), "w") as dest:
                    shutil.copyfileobj(source, dest)
        if output.exists():
            if file_sha256(output) != file_sha256(staged):
                raise ValueError(f"a different bundle exists at {output}")
        else:
            staged.replace(output)
    return output


def unpack(path: Path, expected: str, dest: Path) -> None:
    if file_sha256(path) != expected:
        raise ValueError("the attached GLMR bundle differs from its profile")
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if set(archive.namelist()) != (set(manifest["files"]) | {"manifest.json"}):
            raise ValueError("the attached GLMR files differ from their release manifest")
        for name in archive.namelist():
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("invalid GLMR release path")
        archive.extractall(dest)
    if file_sha256(dest / "manifest.json") != MANIFEST_SHA256:
        raise ValueError("the attached GLMR release is not the selected checkpoint")
