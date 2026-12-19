# Contour native backend

The wheel exposes a required CPython extension, `contour._native.backend`.
Use Python 3.14 and the locked Cargo dependencies. The existing setuptools
build compiles the Rust library, libopencif and Multi-Separator. Rebuild
after changing Rust with `.venv/Scripts/python plugins/contour/scripts/build_rust.py`
from the repository root. Stop local processes that have the development
extension loaded before replacing it on Windows.

## Ownership

| Area | Rust | Python boundary |
|---|---|---|
| Geometry | `geometry`, `vector`, `outputs`, `stitched` | PolygonData and Qt scene items, undo, verified source access and publication |
| Topology | `topology`, `detectors`, `detectors/spatial`, `detectors/trace`, `bands`, `structural`, `graphs` | Editor selection, traversal events, parameters and result records |
| Raster and recognition | `pipeline`, `image`, `display`, `edgeguided`, `metal`, `stages`, `watershed`, `sem`, `via`, `bright`, `legacy`, `tune` | Settings, registered handlers, preview callbacks, debug displays and cache lifetime |
| CIF | `cif`, `cif/exchange`, `cif/paint`, `cif/records`, `cif/parser`, `cif/stitch` | Paths, character encodings, immutable input checks, native reader selection and error translation |
| Execution | `batch`, `graphs/solver` | Process creation and hard termination, Qt signals, Kraken manifests, transport and storage |

Pipeline steps, result sets, geometric operations and batches cross the
extension as groups. Existing single-operation interfaces remain callable.
The GUI owns editable records and exporter metadata. Rust owns spatial
indexes, graph traversal state and local work buffers. Frame arrays are
worker-local. PyO3 borrows NumPy buffers when their layout permits and
invokes the installed OpenCV, NumPy and GEOS bindings. This preserves
library versions and avoids transporting frames through an extra service.
The extension depends on CPython. Calls to Python bindings and record
construction still require the interpreter.

CIF output passes one collection to `cif_body`. Rust groups families,
orders holes and reuses indexed paths while linking them. Python writes
the header and body to a temporary file, then atomically publishes it.
Qt still supplies winding fill for the editor and repair masks. The editor
passes candidate IDs to Rust for hit testing and keeps selection, undo
and rendering in Qt. The trace cursor keeps its current layer and query
position across cancellation and resume.

The scheduler limits in-flight chunks to the worker count. Preview
cancellation and assignment to the current request remain explicit. Hard
termination still uses the existing spawned-process lifecycle. The metal
cache has a 256 MiB array budget and a 16-entry cap. Worker admission uses
the configured memory estimate and reserve. These bounds are separate
from allocations made inside third-party libraries for a single frame.
Avoid holding references to scene objects in computational graph data.
New analysis can consume domain IDs, rings, labels and adjacency without
depending on a Qt view. This migration adds no new recognition or electrical
analysis features.

## Checks

```powershell
cargo test --locked --offline --manifest-path plugins/contour/rust/Cargo.toml
cargo fmt --manifest-path plugins/contour/rust/Cargo.toml -- --check
cargo clippy --locked --offline --all-targets --manifest-path plugins/contour/rust/Cargo.toml -- -D warnings
.venv/Scripts/python -m pytest -o addopts= plugins/contour/tests/unit -k test_rust
```

The extension must be present before importing Contour.
The offline kit stores a local compiler and vendored Cargo sources.
When either Cargo lockfile changes, rebuild the kit. The Windows specs
package the extension in Contour, Kraken Desktop and Kraken Server.
Use the existing release process to assign versions. Roll back the whole
plugin or package to its prior matching build if needed. Mixing a new
adapter with an older binary can leave required symbols missing.

## Real-layer benchmark

Run `plugins/contour/scripts/benchmark_layer.py` from the workspace root.
Select the baseline plugin using `PYTHONPATH` in a separate process before
switching to the native checkout. Use fresh output directories. The script
refuses to overwrite a previous run. It records time through pool shutdown,
sampled process-tree RSS, frame order, settings, polygon counts and hashes.
The comparison exits nonzero on a difference.

```powershell
.venv/Scripts/python plugins/contour/scripts/benchmark_layer.py tests/test_storage/test_big/img/m1 .test_runtime/m1-current --workers 6 --count 4900 --compare .test_runtime/m1-reference/report.json
.venv/Scripts/python plugins/contour/scripts/benchmark_layer.py tests/test_storage/test_big/img/m1 .test_runtime/m1-structural --workers 4 --start 1793 --count 48 --structural
```

## Profiling worker overhead

Use the same plugin snapshot, CPython interpreter and input range as the
layer benchmark. The worker profiler runs two-frame requests in one process
so profiler output covers the actual computation, including garbage
collection, and excludes pool startup and IPC. The default sample is
1793–1840. Pass `--structural` to either command for the structural profile.

```powershell
.venv/Scripts/python plugins/contour/scripts/profile_worker.py tests/test_storage/test_big/img/m1 .test_runtime/worker-profile
.venv/Scripts/python plugins/contour/scripts/profile_worker.py tests/test_storage/test_big/img/m1 .test_runtime/worker-probe --probe
```

The first command saves `worker.prof` and `profile.json`. Inspect call counts
and cumulative time with `python -m pstats`. A PyO3 call can include native
work that cProfile cannot attribute to individual library calls. The separate
probe records counts and inclusive nanoseconds at selected Python-visible
entry points in `probe.json`, including calls made from Rust using the Python
bindings. It temporarily wraps functions in the profiling process. Aliases
captured before wrapping and direct native calls are outside the probe.
Timings overlap and include useful work as well as binding costs. Compare
CIF hashes and use the uninstrumented layer benchmark for performance claims.
