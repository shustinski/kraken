# test_big follow-up implementation plan

**Goal:** Resolve the ten follow-up findings from the real `test_big / m1` cycle while preserving server-backed workflows and accurate progress.

**Architecture:** Keep immutable source frames on Kraken Server. HTTP clients fetch authenticated bytes into bounded local temporary storage and never open server package paths. Reuse existing work-order, review, Agent progress, and MCP interfaces before adding endpoints.

**Tech stack:** Python 3.14, PyQt6, FastAPI, PostgreSQL, Contour, NeuralImage, pytest.

**Evidence and requirements:** [Cycle audit](../../quality/test-big-cycle-2026-12-02.md); user request on 2 December 2026. Preserve existing CIF output and review package integrity. All live actions inside Hub/Contour/NeuralImage use Kraken MCP.

## Tasks

- [ ] Profile the slow 1793–1840 Contour frames, isolate recognition versus CIF serialization, optimize the expensive algorithm, and compare output and timing on representative inputs. Profiling and a bounded algorithmic optimization are done; a representative full-frame comparison remains.
- [x] Make server-placed review packages downloadable through authenticated HTTP into a bounded temporary client cache; open Contour against that cache and upload returns through the existing review API. Remove client dependence on server absolute paths.
- [x] Add a completed review state to the frame matrix with ordering for reissued work, and relabel the period report counter to match its calculation.
- [x] Make external review issuance compensate for a package created before work-order registration fails when the server confirms no order exists.
- [ ] Measure and improve full NeuralImage inference and avoid avoidable repeated staging while retaining immutable input validation. Per-frame phase timings are now emitted; a real full-run measurement remains.
- [x] Expose real interactive Contour and NeuralImage frame progress, NeuralImage training epoch/batch progress, progress bars for jobs and review transfer, and keep partial import off the Hub UI thread.
- [x] Retry transient MCP connection failures for a bounded interval, without retrying dispatched actions.
- [x] Run focused tests and a real one-frame MCP workflow, update the graph, inspect the diff, and record measured results and residual limits. Full-batch performance and a second-computer review remain open.

## Review focus

- A reviewer on another computer cannot see a server filesystem path; downloading and returning must work solely through HTTP.
- A cancelled or interrupted transfer must leave no partial package that looks complete.
- A reissued frame must show its newest review state.
- A progress bar must count confirmed completed units and finish or fail truthfully.
- A Contour speed change must preserve CIF semantics on holes and complex conductors.

## Current evidence (2 December)

- Real Contour profile, frames 1793–1840: 48 frames in 217.7 s wall time. Mean per frame: 83.5 ms loading, 5192 ms contour processing, 2445 ms CIF saving. The expensive functions were `detect_metalization` (248.6 s cumulative across worker calls), `_select_vertex_slit_for_hole` (115.4 s), and `_BoundaryEdgeIndex.crosses` (111.0 s). HTTP transfer was not the bottleneck: headers averaged 61.4 ms, body 4.6 ms, decoding 17 ms.
- The boundary crossing filter now evaluates large candidate sets with NumPy and retains the scalar path for small sets. A 3000-query synthetic benchmark on a 2400-edge ring measured 1.646 s scalar and 0.494 s vectorized, with the same 2971 crossings. This measures the filter, not full-frame throughput; a representative real-frame rerun remains necessary.
- The server review API requires the assigned principal and streams an archive. Hub downloads it into a temporary cache, launches Contour there, and offers a direct return action. Unit/API tests cover authorization, transfer, and dispatch. A second-computer test remains necessary.
- The historical report metric now says “Выдано минус принято за период”; it is not presented as current pending work.
- NeuralImage uses server asset streams and does not create an 8 GB source staging copy in this managed mode. It now publishes confirmed completed-frame progress. A measured full-run performance profile is still outstanding; the prior ~1 frame/s observation does not identify a safe algorithmic change.
- NeuralImage now records mean per-frame `prepare`, `predict`, and `save` durations in managed `progress.json`; `prepare` includes source loading. These counters identify the dominant phase on the next real HTTP run. No full-run speed gain is claimed yet.
- Hub now keeps a slow poll for interactive local jobs and refreshes progress of visible server jobs every 10 seconds in a background worker. Review archive extraction checks cancellation between chunks and removes a partial cache on failure.
- Managed NeuralImage training reports confirmed completed epochs and batch progress, capped below the next epoch boundary until the epoch finishes. Dataset selection has no automatic total and remains user driven.
- At this check, `kraken-live` reported no enabled session and local server health timed out. A server restart with the saved `server.toml` failed during startup because its blob gateway could not bind `127.0.0.1:8081` (Windows error 10048). A temporary alternate-port config started on 18080/18081, but health requests and PostgreSQL connections timed out; it was stopped. No live MCP rerun was possible. The original Contour/NeuralImage full 4900-frame runs remain incomplete.
- A stale bridge-test fixture used an incomplete CIF without the required structure marker; the fixture now uses a valid minimal CIF. Root and Contour suites are run separately because their pytest configurations differ. Final focused results: root 62 passed, 1 skipped; Contour 29 passed. Ruff and `git diff --check` passed. The skipped case is gated on an explicit real NeuralImage training subprocess.

## Live MCP verification (3 December)

- The previous connection timeout was specific to the sandbox. The saved server configuration passed `kraken-admin doctor`; an isolated server was started on 18080/18081 while the existing 8080/8081 server was left running. Mark's Hub and a reviewer Hub were connected to the isolated server. Every action inside Hub and the plugins below was dispatched through Kraken Live MCP.
- Issued one frame of `test_big / m1` for server-placed review. The reviewer opened it in Contour from `C:\Users\user1\AppData\Local\Temp\kraken-review-cache-*\package`, with image and CIF paths inside that temporary package, then returned it through the review UI. Hub confirmed the completed order and the frame matrix showed `Проверено`. This validates the HTTP path on one computer; a separate reviewer computer remains untested.
- Selected frame 1830 (`10_27.jpg`) and ran managed Contour vectorization. The job read a virtual image via `ServerAssetSource` with an empty local `inputs` folder, wrote `1829.cif`, and reported `1/1` in `progress.json`. Returned the result through Contour's Kraken menu. The first apparent stall was the visible confirmation dialog for “All frames”, not a processing failure. A separate single-frame Contour profile measured 1394 ms on first display and 312 ms on a warm repeat; these do not establish full-batch throughput.
- Used the previously trained and published `EfficientUNet_shift_12_epoch1.pth` model through the model node in Hub. Managed NeuralImage recognized the selected frame, produced a binary PNG, and the graph displayed the binary image node. Its one-frame phase averages were 224.39 ms preparation (including image loading), 3162.50 ms prediction, and 278.52 ms saving. Prediction dominated this sample; the 4900-frame run remains unmeasured.
- Started Contour from that binary image node, generated `000001_10_27_0.cif`, and returned it through the Kraken menu. Reopening the layer manager showed the binary image and CIF nodes; “Моя работа” showed all three new plugin jobs as completed at 100%. This confirms a one-frame NeuralImage-to-CIF path, not full-layer completion. Older partial and waiting nodes remain in the layer graph from earlier runs.
- Follow-up usability items: the native model file picker exposes only its root to Kraken MCP, so a model must currently be chosen through the published-model dialog for unattended MCP control; Hub's live bridge briefly timed out while a job was being created and recovered on retry. The layer manager needed reopening to refresh newly published graph nodes.

## Review fixes and Contour comparison (3 December)

- On the live HTTP project, a managed Contour job produced and returned a CIF for frame 1 at `1/1` (`f16c6f1b-a7d5-4751-935b-0ac300924cb6`). The CIF node issued that specific representation to the reviewer. The reviewer edited the CIF through Contour, restarted Hub, retained the edited file hash, and returned the file without opening or downloading the package again. Preflight showed one changed file. Mark accepted it and the matrix marked frame 1 as checked. The local package was removed after the server accepted the upload.
- The local matrix regression also replaces a previously checked CIF with a new version and verifies that the replacement is unchecked. The Qt bridge rejects a mismatched widget identity at dispatch. Contour reports only valid saved CIFs to Hub; attempted frames are still shown in Contour's processing indicator.
- The comparison used manifest entries 1793–1840 (`1792.jpg` to `1839.jpg`), verified by SHA-256, with the original persisted pipeline, recognition and save options. Seven processes ran the same batch worker with local reads and chunks of four. Only the intersection-filter implementation changed between runs. Time includes pool startup, decoding, recognition and CIF saving. The historical HTTP profile aggregated worker completions and does not list every frame in the group. This comparison uses the corresponding manifest range and does not reproduce HTTP transport or the historical profiler overhead.
- Before/after wall times were **30.920 / 33.783 s** in the first pair and **46.621 / 46.502 s** in the reverse-order pair. All four runs produced 48 CIFs without errors, and all outputs matched byte for byte. There was no repeatable end-to-end speedup for this set. Raw timings are under `.test_runtime/test_big_cycle/compare-contour-48/`.

## Controlled Contour HTTP runs (3 December)

Both jobs were created from the original image node of `test_big / m1` and started in Contour through the live MCP. The new Ctrl-click support made it possible to select frames 1793–1840 in the matrix. Both jobs pinned identical artifacts in the same order, used the saved original recognition and CIF settings, and reported `input_transport=server`. No images were written into either local input directory.

| Metric | Before | After |
| --- | ---: | ---: |
| Wall time for 48 frames | 28.683 s | 21.499 s |
| Mean loading, including HTTP and decoding | 319.0 ms | 114.6 ms |
| Mean recognition | 4,287.1 ms | 3,855.8 ms |
| Mean CIF saving | 23.8 ms | 20.2 ms |
| Successful CIFs | 48 | 48 |

Both output sets match byte for byte. Both results were returned through MCP and appeared as completed at 100% in Hub. Recognition dominated the baseline, taking about 92% of the summed frame time. Inside recognition, the gradient watershed seed builder took 69.72 s cumulative across parallel workers, dropping to 61.53 s. The change reuses the smoothed image, computes exact 8-bit percentile ranks from a histogram, and skips the spatial presence check when the intensity span already proves presence. Full spatial analysis fell from 99 to 63 calls. The measured wall-time reduction was 25.0% in this pair. Recognition improved by 10.1% per frame, while HTTP headers fell from 272.8 to 78.3 ms per frame, so the wall result includes HTTP timing variation.

Evidence: before job `0605f40f-e538-4775-96b7-ca718c415c36` and log `profiling-20261203-083535-263916-p7580.log`, after job `e2a2bd7b-4d9e-493f-903e-c091358dc64d` and log `profiling-20261203-083825-152127-p21544.log`.

## Watershed seed optimization (3 December)

A separate one-process line profile of the same input images attributed 15.18 s to `_local_metal_core_seeds`, including 6.04 s for weak components, 4.15 s for the three local Gaussian scales and contrast accumulation, and 2.32 s for noise estimation. The implementation now skips impossible weak components before statistics or ring work and reuses the float buffers for noise and local contrast. It preserves label competition around components.

In a paired one-process test alternating the execution order for each frame, `build_conductor_seeds` went from 441.78 to 367.00 ms per frame on average (−16.9%). Core and groove masks were identical for all inputs, including the empty result. The test used hash-verified local copies as an isolated algorithm measurement. The full runs below fetched the same pinned inputs over HTTP and were initiated through Kraken MCP.

| Live run | Wall time | Mean recognition per frame | `build_conductor_seeds`, summed | `_local_metal_core_seeds`, summed |
| --- | ---: | ---: | ---: | ---: |
| Before, one Contour window | 20.384 s | 3,457.2 ms | 55.544 s | 30.079 s |
| After, previous window still open | 24.615 s | 3,932.6 ms | 52.339 s | 24.200 s |
| After repeat, previous windows still open | 25.440 s | 3,936.6 ms | 51.309 s | 23.638 s |
| After, one Contour window | 21.322 s | 3,436.2 ms | 46.621 s | 20.556 s |

All four runs had the same ordered 48 HTTP inputs and settings, completed without errors, and produced byte-identical CIFs. With one Contour window, the targeted function took 31.7% less time, the mean recognition phase changed by −0.6%, and elapsed batch time changed by +4.6%. The measurements establish a faster seed stage. They do not establish a faster full batch.

Job IDs in table order: `cb2ecca8-0fa2-491b-bef3-61bd1d988591`, `420b0ca2-68fb-4c53-bc7d-5aefe398a8e0`, `45303cee-47df-4d4d-94c0-7c87233cc069`, `b5bc74d0-2f73-4274-8e0e-0e573f88e453`.
