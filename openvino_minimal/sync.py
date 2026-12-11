"""Find upstream openvino releases that openvino-minimal has not published yet,
then download and strip their wheels.

Only x86_64 Windows and Linux wheels are mirrored: those are the platforms
with Intel NPUs. Every CPython tag upstream ships for them is included.

    python -m openvino_minimal.sync pending            # versions with wheels missing on PyPI
    python -m openvino_minimal.sync pending --uploads  # the missing wheels themselves
    python -m openvino_minimal.sync build VERSION      # download + strip
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

from packaging.version import Version

from openvino_minimal.strip import DIST_NAME, strip_wheel

# Oldest upstream release mirrored when nothing has been published yet.
FIRST_VERSION = Version("2026.4.1")


def pypi(project):
    request = urllib.request.Request(f"https://pypi.org/pypi/{project}/json",
                                     headers={"User-Agent": "openvino-minimal-sync"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def is_mirrored_wheel(filename):
    if not filename.endswith(".whl"):
        return False
    platform = filename[: -len(".whl")].split("-")[-1]
    return platform == "win_amd64" or (platform.startswith("manylinux") and platform.endswith("_x86_64"))


def minimal_filename(upstream_filename):
    return "openvino_minimal" + upstream_filename[len("openvino"):]


def pending(only_version=None):
    """Return the stripped wheels still missing from PyPI as {version, wheel} dicts.

    A version is complete only when every mirrored upstream wheel has been
    uploaded, so a run that published part of a version is finished later.
    """
    upstream = pypi("openvino")
    published = pypi(DIST_NAME)
    uploaded = {f["filename"] for files in (published or {"releases": {}})["releases"].values() for f in files}
    uploads = []
    for version, files in sorted(upstream["releases"].items(), key=lambda item: Version(item[0])):
        parsed = Version(version)
        if only_version:
            if version != only_version:
                continue
        elif parsed.is_prerelease or parsed < FIRST_VERSION:
            continue
        for f in files:
            if is_mirrored_wheel(f["filename"]) and not f.get("yanked"):
                wheel = minimal_filename(f["filename"])
                if wheel not in uploaded:
                    uploads.append({"version": version, "wheel": wheel})
    return uploads


def download(url, target, sha256):
    request = urllib.request.Request(url, headers={"User-Agent": "openvino-minimal-sync"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=300) as response, open(target, "wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        target.unlink()
        raise ValueError(f"SHA-256 mismatch for {target.name}")


def build(version, downloads, outdir, python_tag=None):
    files = pypi(f"openvino/{version}")["urls"]
    wheels = [f for f in files if is_mirrored_wheel(f["filename"]) and not f.get("yanked")]
    if python_tag:
        wheels = [f for f in wheels if f"-{python_tag}-" in f["filename"]]
    if not wheels:
        raise SystemExit(f"openvino {version} has no mirrored wheels")
    downloads.mkdir(parents=True, exist_ok=True)
    for wheel in wheels:
        source = downloads / wheel["filename"]
        if not source.exists():
            print(f"Downloading {wheel['filename']}", flush=True)
            download(wheel["url"], source, wheel["digests"]["sha256"])
        strip_wheel(source, outdir)
        if os.environ.get("CI"):
            source.unlink()  # keep runner disk usage low


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    pending_parser = commands.add_parser("pending")
    pending_parser.add_argument("--version", help="only this upstream version")
    pending_parser.add_argument("--json", action="store_true", help="print the versions as a JSON list")
    pending_parser.add_argument("--uploads", action="store_true",
                                help="print the missing wheels as a JSON list of {version, wheel}")
    build_parser = commands.add_parser("build")
    build_parser.add_argument("version")
    build_parser.add_argument("--python-tag", help="only this CPython tag, e.g. cp312")
    build_parser.add_argument("--downloads", type=Path, default=Path("downloads"))
    build_parser.add_argument("--outdir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    if args.command == "pending":
        uploads = pending(args.version)
        versions = list(dict.fromkeys(item["version"] for item in uploads))
        if args.uploads:
            print(json.dumps(uploads))
        else:
            print(json.dumps(versions) if args.json else "\n".join(versions))
    else:
        build(args.version, args.downloads, args.outdir, args.python_tag)


if __name__ == "__main__":
    sys.exit(main())
