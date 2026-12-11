# openvino-minimal

An **unofficial**, smaller repackaging of the [OpenVINO™ Runtime](https://pypi.org/project/openvino/)
Python wheel that keeps only **CPU and NPU** inference. It is not made, endorsed or supported by
Intel. OpenVINO is a trademark of Intel Corporation.

Each `openvino-minimal` release has the same version number as the upstream `openvino` release it
was built from, and it installs the same `openvino` Python module.

```
pip install openvino-minimal
```

```python
import openvino as ov

core = ov.Core()
print(core.available_devices)          # ['CPU', 'NPU'] on a machine with an Intel NPU
model = core.read_model("model.onnx")  # ONNX or OpenVINO IR
compiled = core.compile_model(model, "NPU" if "NPU" in core.available_devices else "CPU")
```

## What is kept and what is removed

Kept unchanged from the upstream wheel: the OpenVINO runtime, the CPU plugin, the NPU plugin
(with its compiler), the ONNX and OpenVINO IR model readers, oneTBB, the full Python API, and
the dependencies (`numpy`, `openvino-telemetry`).

Removed:

- GPU plugin and its kernel cache (`cache.json`)
- AUTO, HETERO and BATCH virtual devices
- PyTorch, TensorFlow, TensorFlow Lite, PaddlePaddle, JAX and GGUF frontends
- `ovc` / `openvino.convert_model`, `benchmark_app` and `openvino.torch`
- C/C++ headers, import libraries, CMake and pkg-config files

No upstream binary is modified. Each wheel lists the removed files in
`openvino_minimal-<version>.dist-info/licenses/MODIFICATIONS.txt`.

Convert models from other frameworks with the full `openvino` package, then deploy the
ONNX or IR file with `openvino-minimal`.

## Platforms

Windows x86_64 and Linux x86_64 (manylinux), for every CPython version upstream ships.
These are the platforms with Intel NPUs. Install the full `openvino` package elsewhere.

Do not install `openvino` and `openvino-minimal` in the same environment: both provide the
`openvino` module and would overwrite each other's files.

## Automatic sync

A scheduled GitHub Actions workflow checks PyPI every day. For each stable `openvino` release
(2026.4.1 and later) with wheels missing from `openvino-minimal`, it downloads the upstream
wheels, verifies their SHA-256 hashes, removes the files listed above, smoke-tests the result on
Windows and Linux, uploads each missing wheel to PyPI in its own job (with retries) and creates a
GitHub release. A wheel that fails to upload is retried by the next run.

Build locally:

```
pip install packaging
python -m openvino_minimal.sync pending
python -m openvino_minimal.sync build 2026.5.1 --python-tag cp312
pip install dist/openvino_minimal-*-cp312-*.whl
python tests/smoke_test.py
```

## License

Apache-2.0, like OpenVINO. The upstream license and third-party notices are kept in every wheel.
