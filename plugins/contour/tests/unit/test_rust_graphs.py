import numpy as np

from contour._native import backend


def test_native_graph_agglomeration_and_thinning():
    assert callable(getattr(backend, "graph_agglomerate", None))
    partition, operations, stopped = backend.graph_agglomerate(
        3,
        np.array([1, 2], np.int32),
        np.array([2, 3], np.int32),
        np.array([0.9, 0.8]),
        np.array([0.1, 0.9]),
        "average",
        0.0,
        None,
        10,
        None,
        None,
    )
    np.testing.assert_array_equal(partition, [0, 1, 1, 2])
    assert operations == 1 and not stopped
    assert callable(getattr(backend, "separator_thin", None))
    np.testing.assert_array_equal(backend.separator_thin(np.zeros((3, 4), bool)), np.zeros((3, 4), bool))


def test_native_material_matches_existing_float_outputs():
    from pathlib import Path
    from types import SimpleNamespace

    from contour.vision.metal_recovery.material_classifier import classify_partition_material

    assert callable(getattr(backend, "graph_classify_material", None))
    with np.load(Path(__file__).parents[1] / "fixtures" / "rust_material_contract.npz") as fixture:
        features = SimpleNamespace(
            **{key: fixture[key] for key in ["core_evidence", "substrate_evidence", "local_contrast", "denoised"]}
        )
        for policy in ["background", "metal", "preserve"]:
            result = classify_partition_material(
                fixture["labels"],
                features,
                {
                    "ambiguous_region_policy": policy,
                    "minimum_metal_confidence": 0.63,
                    "minimum_background_confidence": 0.3,
                },
            )
            for name in ["mask", "instance_labels", "confidence_map", "region_confidence"]:
                np.testing.assert_array_equal(getattr(result, name), fixture[policy + "_" + name])


def test_native_graphs_reject_malformed_shapes_and_endpoints():
    import pytest

    with pytest.raises(ValueError, match="endpoint"):
        backend.graph_agglomerate(
            2,
            np.array([1], np.int32),
            np.array([3], np.int32),
            np.array([1.0]),
            np.array([0.0]),
            "average",
            0.0,
            None,
            10,
            None,
            None,
        )
    with pytest.raises(ValueError, match="shapes differ"):
        backend.separator_assign(np.zeros((2, 4), np.int32), np.zeros((4, 2), bool), np.zeros((2, 4), bool))
    with pytest.raises(ValueError, match="shape"):
        backend.bsr_boundary_records(np.zeros((2, 4), np.int32), np.zeros((8, 4, 2), np.float32))
    with pytest.raises(ValueError, match="dimensions"):
        backend.graph_line_kernel(0.0, 1e30)


def test_native_solver_preserves_chunk_cancellation_and_context():
    from threading import Event

    import pytest

    from contour.application.preview_cancellation import PreviewProcessingCancelled, use_preview_cancellation_event

    event = Event()

    class Solver:
        iterations = 0

        def num_iter(self):
            return self.iterations

        def run(self, count):
            self.iterations += count
            event.set()

    solver = Solver()
    with use_preview_cancellation_event(event), pytest.raises(PreviewProcessingCancelled):
        backend.graph_run_solver(solver, 10000)
    assert solver.iterations == 4096

    probability = np.full((40, 48), 0.5, np.float32)
    support = np.full_like(probability, 0.7)
    for workers in [1, 2]:
        with use_preview_cancellation_event(event), pytest.raises(PreviewProcessingCancelled):
            backend.solve_native_tiles(
                probability, support, {"solver_tile_size": 16, "solver_tile_overlap": 2, "solver_workers": workers}
            )


def test_native_graph_empty_partition_boundaries():
    import pytest

    empty_i = np.empty(0, np.int32)
    empty_f = np.empty(0, np.float32)
    partition, operations, limited = backend.graph_agglomerate(
        0, empty_i, empty_i, empty_f, empty_f, "average", 0.0, None, 10, None, empty_i
    )
    np.testing.assert_array_equal(partition, [0])
    assert operations == 0 and not limited
    with pytest.raises(ValueError, match="zero-size"):
        backend.graph_absorb_regions(np.empty((0, 0), np.int32), 3)
    assert backend.graph_absorb_regions(np.empty((0, 0), np.int32), 1).shape == (0, 0)
