from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from contour.kraken_bridge import (
    ContourKrakenSession,
    KrakenBridgeError as ContourBridgeError,
    prepare_contour_launch,
)
from kraken_core.plugin_protocol import (
    PluginFrameInput,
    PluginJobManifest,
    PluginResultManifest,
)
from neuralimage.kraken_bridge import (
    HeadlessOptions,
    KrakenBridgeError as NeuralBridgeError,
    NeuralImageKrakenSession,
    load_session_from_values,
)


kraken_defect = "D18"


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_path(path: str) -> str:
    """Canonical path form for comparison (D18, same idiom as D15.2/D15.3).

    %TEMP% may be an 8.3 short name (``C:\\Users\\SHUSTI~1.A\\...``) on this
    machine while ``ContourKrakenSession`` resolves staging paths to long form;
    ``realpath`` maps both forms to the same long path here and is the identity
    where there is no 8.3 mangling, so the comparison keeps verifying the same
    logical path.
    """
    return os.path.normcase(os.path.realpath(path))


def _manifest(
    *,
    operation: str,
    payload: bytes,
    parameters: dict | None = None,
) -> PluginJobManifest:
    return PluginJobManifest(
        job_id="job-bridge-1",
        operation=operation,
        project_id="project-1",
        layer_id="layer-1",
        actor_id="actor-1",
        target_representation_id="representation-1",
        inputs=(
            PluginFrameInput(
                frame_id="frame-1",
                x=2,
                y=3,
                artifact_version_id="artifact-version-1",
                sha256=_digest(payload),
                media_type="image/png",
                relative_path="inputs/staged-frame.png",
            ),
        ),
        parameters=parameters or {},
    )


def _workspace(root: Path, manifest: PluginJobManifest, payload: bytes) -> tuple[Path, Path]:
    (root / "inputs").mkdir(parents=True)
    (root / "outputs").mkdir()
    (root / "inputs" / "staged-frame.png").write_bytes(payload)
    job_path = root / "job.json"
    job_path.write_text(manifest.to_json(), encoding="utf-8")
    return job_path, root / "result.json"


class ContourBridgeV1Tests(unittest.TestCase):
    def test_streaming_prepare_registers_cif_in_server_source_without_disk(self) -> None:
        # A managed (server-streamed) prepare job must register the CIF label in
        # the authenticated stream source and expose a logical vector path, with
        # nothing downloaded to staging (the whole point of streamed CIF).
        cif_bytes = b"DS 1 1 1;\nL L;\nB 1 1 0 0;\nDF;\nE\n"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = PluginJobManifest(
                job_id="job-stream-1",
                operation="frames.dataset.prepare.v1",
                project_id="project-1",
                layer_id="layer-1",
                actor_id="actor-1",
                target_representation_id="representation-1",
                inputs=(
                    PluginFrameInput(
                        "frame-1", 2, 3, "img-version-1", _digest(b"img"), "image/png", "frames/f1.png"
                    ),
                ),
                parameters={
                    "input_transport": "server",
                    "server_url": "http://localhost",
                    "vector_inputs": [
                        {
                            "frame_id": "frame-1",
                            "artifact_version_id": "cif-version-1",
                            "sha256": _digest(cif_bytes),
                            "relative_path": "frames/f1.cif",
                        }
                    ],
                },
            )
            job_path = root / "job.json"
            job_path.write_text(manifest.to_json(), encoding="utf-8")
            result_path = root / "result.json"
            with mock.patch.dict(os.environ, {"KRAKEN_ASSET_TOKEN": "secret"}):
                session = ContourKrakenSession.load(
                    job_manifest=job_path, result_manifest=result_path, staging_root=root
                )
            self.assertIsNotNone(session.server_source)
            self.assertIn("frames/f1.cif", session.server_source.inputs)
            self.assertEqual("cif-version-1", session.server_source.inputs["frames/f1.cif"].artifact_version_id)
            self.assertTrue(session.vector_paths)
            self.assertEqual("f1.cif", session.vector_paths[0].name)
            self.assertEqual([], list(root.rglob("*.cif")))

    def test_environment_launch_uses_exact_manifest_inputs_and_writes_hashed_cif(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"image-payload"
            manifest = _manifest(operation="frames.vectorize.v1", payload=payload)
            job_path, result_path = _workspace(root, manifest, payload)
            session, argv = prepare_contour_launch(
                ["--language", "en"],
                environ={
                    "KRAKEN_JOB_MANIFEST": str(job_path),
                    "KRAKEN_RESULT_MANIFEST": str(result_path),
                    "KRAKEN_STAGING_ROOT": str(root),
                },
            )
            self.assertIsNotNone(session)
            assert session is not None
            self.assertEqual(
                [_canonical_path(str(root / "inputs" / "staged-frame.png"))],
                [_canonical_path(str(path)) for path in session.input_paths],
            )
            self.assertEqual(_canonical_path(str(root / "inputs" / "staged-frame.png")), _canonical_path(argv[-1]))
            self.assertEqual(_canonical_path(str(root / "outputs")), _canonical_path(argv[-2]))

            cif_payload = b"DS 1 1 1;\n( S 1 1 );\nDF;\nE\n"
            (root / "outputs" / "staged-frame.cif").write_bytes(cif_payload)
            written = session.write_result()
            restored = PluginResultManifest.from_json(result_path.read_text(encoding="utf-8"))
            self.assertEqual("succeeded", written.outcome)
            self.assertEqual(_digest(cif_payload), restored.outputs[0].sha256)
            self.assertEqual("outputs/staged-frame.cif", restored.outputs[0].relative_path)

    def test_dataset_preparation_fills_dataset_path_instead_of_result_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"image-payload"
            manifest = _manifest(operation="frames.dataset.prepare.v1", payload=payload)
            job_path, result_path = _workspace(root, manifest, payload)

            session, argv = prepare_contour_launch(
                [],
                environ={
                    "KRAKEN_JOB_MANIFEST": str(job_path),
                    "KRAKEN_RESULT_MANIFEST": str(result_path),
                    "KRAKEN_STAGING_ROOT": str(root),
                },
            )

            self.assertIsNotNone(session)
            self.assertIn("--dataset-dir", argv)
            self.assertNotIn("--output-dir", argv)
            self.assertEqual(_canonical_path(str(root / "outputs")), _canonical_path(argv[argv.index("--dataset-dir") + 1]))
            self.assertEqual(_canonical_path(str(root / "inputs" / "staged-frame.png")), _canonical_path(argv[-1]))

    def test_managed_mode_rejects_arbitrary_cli_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"image"
            job_path, result_path = _workspace(
                root,
                _manifest(operation="frames.vectorize.v1", payload=payload),
                payload,
            )
            with self.assertRaises(ContourBridgeError):
                prepare_contour_launch(
                    ["outside-project.png"],
                    environ={
                        "KRAKEN_JOB_MANIFEST": str(job_path),
                        "KRAKEN_RESULT_MANIFEST": str(result_path),
                        "KRAKEN_STAGING_ROOT": str(root),
                    },
                )

    def test_checksum_and_protocol_mismatch_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"image"
            manifest = _manifest(operation="frames.vectorize.v1", payload=payload)
            job_path, result_path = _workspace(root, manifest, b"tampered")
            with self.assertRaises(ContourBridgeError):
                ContourKrakenSession.load(
                    job_manifest=job_path,
                    result_manifest=result_path,
                    staging_root=root,
                )

            (root / "inputs" / "staged-frame.png").write_bytes(payload)
            raw = manifest.to_dict()
            raw["protocol_version"] = "2.0"
            job_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ContourBridgeError):
                ContourKrakenSession.load(
                    job_manifest=job_path,
                    result_manifest=result_path,
                    staging_root=root,
                )

            raw["protocol_version"] = "1.0"
            raw["inputs"][0]["relative_path"] = "../outside.png"
            job_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ContourBridgeError):
                ContourKrakenSession.load(
                    job_manifest=job_path,
                    result_manifest=result_path,
                    staging_root=root,
                )


class NeuralImageBridgeV1Tests(unittest.TestCase):
    def test_protocol_mismatch_is_rejected_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"image"
            manifest = _manifest(operation="frames.binary-segment.v1", payload=payload)
            job_path, result_path = _workspace(root, manifest, payload)
            raw = manifest.to_dict()
            raw["protocol_version"] = "99.0"
            job_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(NeuralBridgeError):
                NeuralImageKrakenSession.load(
                    job_manifest=job_path,
                    result_manifest=result_path,
                    staging_root=root,
                )

    def test_missing_model_returns_failed_manifest_without_fake_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"image"
            job_path, result_path = _workspace(
                root,
                _manifest(operation="frames.binary-segment.v1", payload=payload),
                payload,
            )
            session = NeuralImageKrakenSession.load(
                job_manifest=job_path,
                result_manifest=result_path,
                staging_root=root,
            )
            result = session.run_headless()
            self.assertEqual("failed", result.outcome)
            self.assertEqual((), result.outputs)
            self.assertIn("model_relative_path", result.errors[0])
            self.assertTrue(result_path.is_file())

    def test_model_and_inputs_are_hash_pinned_inside_staging(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"image"
            model_payload = b"model"
            parameters = {
                "model_relative_path": "models/model.ckpt",
                "model_sha256": _digest(model_payload),
                "model_version": "test-model-1",
                "patch_size": [128, 256],
                "batch_size": 2,
                "overlap": 16,
                "threshold": 0.6,
                "use_auto_threshold": False,
                "tta": True,
            }
            job_path, result_path = _workspace(
                root,
                _manifest(
                    operation="frames.binary-segment.v1",
                    payload=payload,
                    parameters=parameters,
                ),
                payload,
            )
            (root / "models").mkdir()
            (root / "models" / "model.ckpt").write_bytes(model_payload)
            session = NeuralImageKrakenSession.load(
                job_manifest=job_path,
                result_manifest=result_path,
                staging_root=root,
            )
            options = HeadlessOptions.from_session(session)
            self.assertEqual((128, 256), options.patch_size)
            self.assertEqual("test-model-1", options.model_version)
            self.assertTrue(options.tta)

            parameters["model_sha256"] = "0" * 64
            result_path.unlink(missing_ok=True)
            job_path.write_text(
                _manifest(
                    operation="frames.binary-segment.v1",
                    payload=payload,
                    parameters=parameters,
                ).to_json(),
                encoding="utf-8",
            )
            bad_session = NeuralImageKrakenSession.load(
                job_manifest=job_path,
                result_manifest=result_path,
                staging_root=root,
            )
            with self.assertRaises(NeuralBridgeError):
                HeadlessOptions.from_session(bad_session)

    def test_cli_environment_is_optional_for_standalone_and_rejects_partial_values(self) -> None:
        self.assertIsNone(
            load_session_from_values(
                job_manifest=None,
                result_manifest=None,
                staging_root=None,
                environ={},
            )
        )
        with self.assertRaises(NeuralBridgeError):
            load_session_from_values(
                job_manifest="job.json",
                result_manifest=None,
                staging_root=None,
                environ={},
            )


if __name__ == "__main__":
    unittest.main()
