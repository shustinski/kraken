# Contour Rust Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Run Contour through the native backend in all deployments.

**Architecture:** Bind native components through contour._native.backend. Keep the existing plugin and worker entry points.

**Tech Stack:** Rust, PyO3, OpenCV, GEOS, setuptools, PyQt6.

**Spec:** ../specs/2026-12-19-contour-rust-design.md

## Global Constraints
Preserve frame order, settings, algorithms, formats and UI. Do not score recognition. Test against 0e490454. Keep original files read-only.

## Review Focus
Touching rings and holes, coordinate rounding, strided image regions, cancellation mid-chunk, missing packaged binaries.

## Tasks
- [x] Freeze reference and measure structural metal batch on test_big M1 1793–1840 with CIF output. Evidence in .test_runtime/contour-rust.
- [x] Test Rust batch partitioning for empty input, short tail and cancellation. Build locked extension in plugins/contour/rust and bind batch_processor.py and batch_worker.py. Run batch tests.
- [x] Port ring tests and mutable index in domain and graphics through geometry.rs. Exercise editing, offset and touching rings.
- [x] Port CIF IO through cif.rs and serializers_parts. Verify rounding, holes and exact bytes.
- [x] Port vectorization through vector.rs, contour_extractor.py and repair code. Exercise extraction and compare masks.
- [x] Port pipeline_parts, vision and topology through native image and topology modules. Verify strides, parameters and cancellations.
- [x] Include extension in setup.py, offline kits, packaging, release checks. Test clean wheel and frozen launch.
- [x] Run full layer and matched benchmarks. Run regression suite and live Inspector/MCP UI and distributed jobs. Document evidence and gaps.


## Resume record

The branch is based on 0e490454. Preserve unrelated .gitignore and graphify-offline-pkgs changes. Detailed observations are in docs/quality/contour-rust-2026-12-19.md, ignored .test_runtime/contour-rust and .omo/evidence/contour-rust-*. Build with .venv/Scripts/python plugins/contour/scripts/build_rust.py. Rust module registrations are in plugins/contour/rust/src/lib.rs. Do not benchmark while rebuilding the same loaded Windows extension. Snapshot the plugin for long runs. Use -o addopts= to avoid the fast-only default. Exclude recognition-accuracy evaluations as instructed. Recheck all native interfaces and packaging after changes.


## Integration checkpoint

The original reference is frozen in `.test_runtime/contour-rust/reference`.
The delivery source snapshot is `ship` under the same directory. The packaged
application is in `bundle`, installers and the wheel are in `artifacts`.
The `ship-suite.log` and `ship-icons.log` runs jointly exercised the plugin.
The final executable was exercised via Live MCP in `uiShip` and as a leased
worker in `ship-pool-final.log`. Consult the quality report for the scope of
these checks. Do not edit release versions or the unrelated root ignore file.
