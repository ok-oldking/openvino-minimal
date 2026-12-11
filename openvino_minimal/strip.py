"""Repackage an upstream ``openvino`` wheel as ``openvino-minimal``.

The result keeps the OpenVINO runtime, the CPU and NPU plugins, and the ONNX
and IR model readers. Everything else is removed: the GPU plugin and its
kernel cache, the AUTO/HETERO/BATCH virtual devices, the PyTorch, TensorFlow,
TensorFlow Lite, Paddle, JAX and GGUF frontends, the model conversion and
benchmark tools, and the C/C++ development files.

Usage: python -m openvino_minimal.strip WHEEL [--outdir DIR]
"""

import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import zipfile

DIST_NAME = "openvino-minimal"
WHEEL_NAME = "openvino_minimal"
REPOSITORY = "https://github.com/ok-oldking/openvino-minimal"

# Native libraries removed from every platform, matched against file names.
REMOVED_LIBRARY = re.compile(
    r"openvino_("
    r"intel_gpu_plugin|auto_plugin|auto_batch_plugin|hetero_plugin"
    r"|(pytorch|tensorflow|tensorflow_lite|paddle|jax|gguf)_frontend"
    r")\b"
)
# Whole directories of the ``openvino`` package that are removed.
REMOVED_DIRECTORIES = (
    "openvino/include/",
    "openvino/cmake/",
    "openvino/lib/",
    "openvino/tools/",
    "openvino/torch/",
    "openvino/frontend/pytorch/",
    "openvino/frontend/tensorflow/",
    "openvino/frontend/paddle/",
    "openvino/frontend/jax/",
)
# Files that must survive; a missing one means upstream changed its layout.
REQUIRED_LIBRARIES = ("openvino_intel_cpu_plugin", "openvino_onnx_frontend", "openvino_ir_frontend")
NPU_PLATFORMS = ("win_amd64", "x86_64")

README = Path(__file__).resolve().parents[1] / "README.md"


def is_removed(path):
    if path.startswith(REMOVED_DIRECTORIES):
        return True
    name = PurePosixPath(path).name
    if not path.startswith("openvino/libs/"):
        return False
    if name == "cache.json" or name.endswith(".lib") or name.endswith(".pc"):
        return True  # GPU kernel cache and C/C++ link-time files
    return bool(REMOVED_LIBRARY.search(name))


def parse_wheel_name(filename):
    # openvino-2026.5.1-23908-cp312-cp312-win_amd64.whl
    parts = filename[: -len(".whl")].split("-")
    if parts[0] != "openvino" or len(parts) not in (5, 6):
        raise ValueError(f"Not an upstream openvino wheel: {filename}")
    return parts[1], parts[2:]


def record_line(path, data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return [path, f"sha256={digest}", str(len(data))]


def rewrite_metadata(text, upstream_version):
    headers, _, _ = text.replace("\r\n", "\n").partition("\n\n")
    # Drop upstream identity and description; keep license, Python and
    # dependency metadata unchanged.
    dropped = ("Name:", "Summary:", "Home-page:", "Download-URL:", "Author", "Description-Content-Type:",
               "Project-URL:", "Maintainer", "Dynamic: home-page", "Dynamic: download-url")
    kept = [line for line in headers.splitlines() if not line.startswith(dropped)]
    version_index = next(i for i, line in enumerate(kept) if line.startswith("Version:"))
    kept[version_index:version_index] = [f"Name: {DIST_NAME}"]
    kept += [
        "Summary: Unofficial CPU and NPU only repackaging of the OpenVINO Runtime "
        f"{upstream_version} wheel (not affiliated with Intel)",
        f"Project-URL: Source, {REPOSITORY}",
        f"Project-URL: Upstream, https://pypi.org/project/openvino/{upstream_version}/",
        "Description-Content-Type: text/markdown",
    ]
    return "\n".join(kept) + "\n\n" + README.read_text(encoding="utf-8")


def strip_wheel(source, outdir):
    source = Path(source)
    version, tags = parse_wheel_name(source.name)
    platform = tags[-1]
    old_info = f"openvino-{version}.dist-info/"
    new_info = f"{WHEEL_NAME}-{version}.dist-info/"
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / ("-".join([WHEEL_NAME, version, *tags]) + ".whl")
    records, removed, kept_names = [], [], set()
    with zipfile.ZipFile(source) as wheel, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as out:
        for info in wheel.infolist():
            path = info.filename
            if info.is_dir():
                continue
            if path.startswith(old_info):
                path = new_info + path[len(old_info):]
                if path.endswith(("/RECORD", "/entry_points.txt")):
                    continue  # rebuilt below / console tools are removed
            elif is_removed(path):
                removed.append((path, info.file_size))
                continue
            data = wheel.read(info)
            if path == new_info + "METADATA":
                data = rewrite_metadata(data.decode("utf-8"), version).encode("utf-8")
            entry = zipfile.ZipInfo(path, info.date_time)
            entry.external_attr = info.external_attr
            entry.compress_type = zipfile.ZIP_DEFLATED
            out.writestr(entry, data)
            records.append(record_line(path, data))
            kept_names.add(PurePosixPath(path).name)
        notice = (
            "This wheel is an unofficial repackaging of the upstream openvino "
            f"{version} wheel ({source.name}).\nThe following upstream files were removed; "
            "no other file was changed except the wheel metadata.\n\n"
            + "".join(f"{path}\n" for path, _ in removed)
        ).encode("utf-8")
        notice_path = new_info + "licenses/MODIFICATIONS.txt"
        out.writestr(notice_path, notice)
        records.append(record_line(notice_path, notice))
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerows(records)
        writer.writerow([new_info + "RECORD", "", ""])
        out.writestr(new_info + "RECORD", buffer.getvalue())
    for library in REQUIRED_LIBRARIES:
        if not any(library in name for name in kept_names):
            target.unlink()
            raise RuntimeError(f"{source.name} has no {library}; upstream layout changed")
    if platform.endswith(NPU_PLATFORMS) and not any("openvino_intel_npu_plugin" in n for n in kept_names):
        target.unlink()
        raise RuntimeError(f"{source.name} has no NPU plugin; upstream layout changed")
    saved = sum(size for _, size in removed)
    print(f"{target.name}: removed {len(removed)} files ({saved / 2**20:.0f} MiB uncompressed)")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wheels", nargs="+", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    for wheel in args.wheels:
        strip_wheel(wheel, args.outdir)


if __name__ == "__main__":
    main()
