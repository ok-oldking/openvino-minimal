"""Check an installed openvino-minimal wheel.

Runs a tiny ONNX model (written here without the onnx package) on CPU and,
when present, NPU, and checks that only the expected devices and frontends
remain. Pass --require-npu on machines that have an Intel NPU.
"""

import argparse
from importlib import metadata
from pathlib import Path
import sys
import tempfile

import numpy as np
import openvino as ov


def varint(value):
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def field(number, payload):
    if isinstance(payload, int):
        return varint(number << 3) + varint(payload)
    if isinstance(payload, str):
        payload = payload.encode()
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def relu_onnx(size):
    shape = field(2, field(1, field(1, size)))          # TensorShapeProto{dim{dim_value}}
    tensor = field(1, field(1, 1) + shape)               # TypeProto{tensor_type{FLOAT, shape}}
    x, y = field(1, "x") + field(2, tensor), field(1, "y") + field(2, tensor)
    node = field(1, "x") + field(2, "y") + field(4, "Relu")
    graph = field(1, node) + field(2, "smoke") + field(11, x) + field(12, y)
    opset = field(1, "") + field(2, 13)
    return field(1, 8) + field(8, opset) + field(7, graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-npu", action="store_true")
    args = parser.parse_args()

    dist_version = metadata.version("openvino-minimal")
    runtime_version = ov.get_version()
    assert runtime_version.startswith(dist_version), (dist_version, runtime_version)
    try:
        metadata.version("openvino")
    except metadata.PackageNotFoundError:
        pass
    else:
        raise AssertionError("the full openvino distribution is also installed; test is not isolated")

    frontends = set(ov.frontend.FrontEndManager().get_available_front_ends())
    assert {"onnx", "ir"} <= frontends, frontends
    assert not frontends & {"pytorch", "tf", "tflite", "paddle", "jax", "gguf"}, frontends

    core = ov.Core()
    devices = core.available_devices
    print(f"openvino-minimal {dist_version} (runtime {runtime_version}); devices {devices}; frontends {sorted(frontends)}")
    assert "CPU" in devices and set(devices) <= {"CPU", "NPU"}, devices
    if args.require_npu:
        assert "NPU" in devices, devices
    assert core.get_versions("CPU"), "CPU plugin did not load"
    for removed in ("GPU", "AUTO", "HETERO", "BATCH"):
        # A plugin whose library is missing reports no versions.
        assert not core.get_versions(removed), f"the {removed} plugin still loads"

    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "relu.onnx"
        path.write_bytes(relu_onnx(8))
        model = core.read_model(path)
    data = np.linspace(-4, 3, 8, dtype=np.float32)
    for device in devices:
        result = core.compile_model(model, device)(data)[0]
        np.testing.assert_allclose(result, np.maximum(data, 0), atol=1e-2)
        print(f"{device}: ONNX Relu inference OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
