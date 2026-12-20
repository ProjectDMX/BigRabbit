"""Reject build-machine paths in the Linux shared libraries shipped in wheels."""

import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def check_library(artifact, data, library):
    library.write_bytes(data)
    dynamic = subprocess.check_output(
        ["readelf", "-dW", library], env={**os.environ, "LC_ALL": "C"}, text=True
    )
    for tag, value in re.findall(r"\((RPATH|RUNPATH|NEEDED)\).*?\[(.*?)\]", dynamic):
        if tag == "NEEDED" and "/" not in value:
            continue
        for entry in value.split(":"):
            if not re.fullmatch(r"\$(?:ORIGIN|\{ORIGIN\})(?:/.*)?", entry):
                raise SystemExit(f"{artifact}: nonportable {tag} entry")

    # Source paths can survive stripping in assertion messages and CUDA code.
    roots = (Path.home(), Path.cwd(), Path(sys.prefix), Path(sys.base_prefix))
    if re.search(rb"/(?:home|Users|root|data\d+|tmp|workspace|scratch|mnt)/", data) or any(
        os.fsencode(root) + b"/" in data for root in roots if str(root) not in ("/", "/usr", "/usr/local")
    ):
        raise SystemExit(f"{artifact}: embedded build path")


with TemporaryDirectory() as tmp:
    for wheel in sys.argv[1:]:
        with ZipFile(wheel) as archive:
            for member in archive.namelist():
                if member.endswith(".so"):
                    check_library(f"{Path(wheel).name} {member}", archive.read(member), Path(tmp) / "lib.so")
