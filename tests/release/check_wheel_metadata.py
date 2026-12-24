"""Check each built bigrabbit wheel's METADATA: Python 3.10 floor, video packages only in the pinned `video` extra.

    python3 tests/release/check_wheel_metadata.py dist/bigrabbit-*.whl

Standard library only, so it runs wherever the wheel was built.
"""

import email.parser
import re
import sys
import zipfile

VIDEO_PINS = {"diffusers": "==0.43.0", "accelerate": "==1.16.0", "av": "==18.0.0"}


def metadata(wheel):
    with zipfile.ZipFile(wheel) as z:
        [name] = [n for n in z.namelist() if re.fullmatch(r"[^/]+\.dist-info/METADATA", n)]
        return email.parser.Parser().parsestr(z.read(name).decode())


def problems(meta):
    found = []
    if meta["Requires-Python"] != ">=3.10":
        found.append(f"Requires-Python is {meta['Requires-Python']!r}, expected '>=3.10'")
    video = {}
    for line in meta.get_all("Requires-Dist") or []:
        req, _, marker = line.partition(";")
        name = re.match(r"[A-Za-z0-9._-]+", req.strip()).group(0).lower()
        if name not in VIDEO_PINS:
            continue
        # Installed only with the extra: the marker requires it and offers no `or` around it.
        if 'extra == "video"' not in marker or " or " in marker:
            found.append(f"{line!r} is not limited to the video extra")
        else:
            video[name] = req.strip()[len(name):].replace(" ", "")
    if video != VIDEO_PINS:
        found.append(f"video extra pins {video}, expected {VIDEO_PINS}")
    return found


def main(wheels):
    if not wheels:
        sys.exit(f"usage: {sys.argv[0]} <bigrabbit wheel>...")
    failed = False
    for wheel in wheels:
        found = problems(metadata(wheel))
        for p in found:
            print(f"FAIL {wheel}: {p}")
        if not found:
            print(f"OK {wheel}")
        failed |= bool(found)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
