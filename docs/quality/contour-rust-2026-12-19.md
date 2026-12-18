# Contour native backend verification

The reference is commit `0e490454`. The replacement dataset chosen by the user
is `tests/test_storage/test_big/img/m1`, 4,900 JPEGs numbered 0000 through 4899
at 2,000 × 2,000. All writes went to isolated directories. Original inputs
were preserved. No recognition accuracy evaluation was performed.

## Results

Windows 11, Core i9-14900HX, 32 logical CPUs, 33.94 GB physical RAM,
CPython 3.14.2, OpenCV 5.0.0, NumPy 2.4.4 and Shapely 2.1.2.

| Workload | Workers | Build | Seconds | Frames/s | Peak RSS in MB |
|---|---:|---|---:|---:|---:|
| Gaussian 5×5, σ=0.8, Otsu and default conductor extraction, all 4,900 | 6 | Original | 225.24 | 21.75 | 1,209 |
| Same | 6 | Delivery binary | 155.52 | 31.51 | 971 |
| Same | 6 | Earlier matched build | 132.24 | 37.05 | 977 |
| Structural metal, empty preprocessing, frames 1793–1840 | 1 | Original | 78.22 | 0.61 | 704 |
| Same | 1 | Matched native build | 51.16 | 0.94 | 609 |
| Same | 4 | Original | 29.96 | 1.60 | 1,883 |
| Same | 4 | Matched native build | 18.78 | 2.56 | 1,717 |

The delivery run was 30.95% shorter with 19.64% lower sampled peak RSS.
The ordered frame results, configuration and SHA-256 of every CIF matched.
No errors were reported. The earlier structural runs matched all 48 files
at both worker counts. Their native throughput scaled by 2.72× from one
worker to four. These are observed runs on a development workstation.
Other work, file caching and thermal state can affect timings.

The harness runs the actual `process_batch_chunk` worker with two paths per
request, measuring pool startup through shutdown and excluding output hashing.
The delivery harness also bounds the executor queue. The original and earlier
matched runs used the same unbuffered map submission harness. Memory is
summed resident bytes across the process tree at 100 ms intervals. Shared
pages may be counted multiple times and shorter peaks missed. This does
not measure remote transfers or end-to-end GUI latency.

Local evidence is under `.test_runtime/contour-rust`. The paired reports
are `baseFull/report.json` and `shipFull/report.json`. The baseline contract
was assembled from the original ordered `measure.json`, `config.json` and
`layer.py` settings. The delivery binary and the frozen bundle have SHA-256
`33eec398d90a4e4466038543dac2c701c953772dc8d49c47985fb5d44bae07fe`.
The matched runs use `matchedFull`, `matched-1`, `matched-4`, `base1matched`
and `base4`. See the [benchmark instructions](../../plugins/contour/rust/README.md).

## Application checks

* `guiBase` and `guiMatched` used the assembled offscreen application, actual
  BatchProcessor, 4 workers and a 16 ms precise Qt timer on the same 48
  Gaussian/Otsu inputs. The original took 10.98 s and the matched native build
  6.59 s. Timer p95 was 16.71 and 16.57 ms. Worst gaps were 24.26 and
  27.65 ms. Both had zero gaps over 50 ms and identical CIFs. This measures
  event-loop responsiveness. No physical display paint latency was measured.
* `uiShip` and `live-ship.log` show the frozen application controlled through
  Hub's Live MCP registry. Enabled Conductors, processed Frame and All frames,
  verified three files, declined optional repair, disabled recognition,
  fitted the view, drew a rectangle, saw Modified, saved and reloaded the CIF.
  Only 0000 changed, from `80821a22…` to `f0a2ef36…`. All three final digests
  matched the source GUI run. The Inspector-managed Hub suppresses the Live
  MCP menu, so the two interfaces were exercised in separate isolated sessions.
* Inspector launched its own PostgreSQL server, agent and connected Hub.
  The separate MCP stdio test inspected and acted on the Hub. The HTTP
  pool used two selected identities and an excluded worker. The packaged
  Contour worker and local daemon completed leases out of order and the
  project published both results. See `ship-pool-final.log`. This is a
  single-machine distributed test. Physical inter-host networking was
  not exercised.
* `jobFinal` ran the actual packaged executable with two spawned workers and
  three original JPEG copies. Publication digests, frame IDs and output bytes
  matched the original layer. The remote vector-stitch test passed against a
  fresh database on a disposable Inspector cluster after its initial skip
  without a configured test URL. Logs are `delivery-kraken.log` and
  `delivery-remote.log`.

## Regression checks

* 1,751 Contour tests and 78 subtests passed, split between `ship-suite.log`
  and `ship-icons.log` so Qt's global palette test runs in its own process.
  Two speed checks skipped because `KEEL_3W4_BS_12749.jpg` and
  `KALIBR3_2W3_10557.jpg` are absent. Excluded `test_via_regression.py`
  and `test_metal_golden.py` per the restriction on accuracy testing.
* 24 Kraken tests passed across the main and disposable database runs.
  Four native Rust tests passed. Mypy passed on 154 changed source files.
  Ruff and rustfmt passed. Clippy exited successfully with 67 advisory
  warnings, including argument counts and complex return types at the binding
  boundary. The integration tests also reported a Starlette deprecation.
* Exact synthetic comparisons covered 180 seeded-solver outputs, 18 SEM
  cases, 18 Auto Tune statistics records, legacy via helper responses,
  graph partitions, marker consolidation, structural variants and stitched
  editing. Development evidence is in `.omo/evidence/contour-rust-*`.
* Regression fixes cover stale same-count template caches, label/debug
  memory accounting, resetting minimum area, strided coordinates, sparse
  region IDs, large spatial extents, profile callbacks overtaken by a new
  request and Windows thumbnail readers holding temporary files open.
  A million-polygon synthetic CIF initially held up a Python heartbeat for
  684 ms. The chunked decoder with a counting consumer measured 16.49 ms
  worst gap. This stress check excludes constructing the final editor scene.

## Packaging and limits

`delivery` holds the Contour 0.10.1, Kraken Desktop 0.2.0 and Kraken Admin
0.2.0 installers and the CPython 3.14 Windows x64 wheel. The module was
verified in all three staging trees before Inno Setup compilation. The Kraken
bundles were produced by `packaging/build_windows.ps1 -SkipInstallers`.
The final external native library and third-party notices were staged before
compiling the existing installer scripts with isolated output paths.

The copied MSVC Rust sysroot, 146-package vendor tree and empty Cargo home
built the backend offline. The delivery wheel built with offline uv, installed
without a package index to a private target, imported all three native
extensions and passed 70 tests. This used existing Python dependencies,
MSVC and the SDK on this workstation. Fresh-machine provisioning and running
the system installers were not tested. No release was published or version
bumped.
