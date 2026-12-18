# Contour native backend

Contour must preserve existing settings, algorithms, GUI, file bytes and Kraken jobs while moving computational ownership to Rust. No scoring or changes to recognition accuracy. No new detection, recognition, connectivity or netlist features.

## Approaches
Use a PyO3 extension in the existing native package. A separate service would duplicate transport, serialize large images and complicate offline installation. A replacement OpenCV build risks numeric changes. Keep the installed optimized primitives, including GEOS, with the current versions. Build with pinned Cargo dependencies via the existing setuptools wheel. Package native binaries with the UI and agent.

## Boundaries
Python owns PyQt, settings and file dialogs, job manifests, server transport, output publication and progress delivery. Native code owns ring and spatial data, geometry, topology, vectorization, image operations, CIF algorithms and batch scheduling. Preserve Python call signatures at integration points. Geometry should be usable without a scene or a GUI. Keep image buffers local to their processing worker. Respect the existing process memory budget, ordering, cancellation, error reporting and resume semantics. Never substitute another algorithm on error.

## Acceptance
Use the user's replacement dataset test_big/img/m1, all 4900 frames. Freeze the original source, compare matched settings, bytes, timings and sampled RSS. Inspect the live GUI via Inspector and Live MCP, including edits, recognition, export, batch and distributed execution. Validate locked offline builds and packaged startup. Record remaining Python computation explicitly until removed.
