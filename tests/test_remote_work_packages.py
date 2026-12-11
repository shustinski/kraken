"""Remote work packaging keeps version IDs and signed review lifecycle intact."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import pytest

from kraken_hub.infrastructure.remote.parts.issue_work import IssueWorkMixin
from kraken_hub.application.remote_error import RemoteServerError
from kraken_hub.infrastructure.remote.parts.create_review_batch import CreateReviewBatchMixin
from kraken_hub.infrastructure.remote.parts.export_review_batch import ExportReviewBatchMixin
from kraken_manager.domain.work_orders import WorkOrder
from kraken_manager.domain.work_reference import WorkReference
from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model
from tests.test_work_orders import _project_with_frames, _service


@pytest.fixture
def remote(tmp_path):
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / 'source')
    client = IssueWorkMixin()
    client.data_dir = tmp_path / "client"
    client.base_url = "http://server.test"
    client.auth = SimpleNamespace(principal=owner.principal)
    client.get_project = lambda _id: service.get_project(project.id)
    client.get_layer = lambda _project, identifier: service.get_layer(project.id, identifier)
    client.get_performer = service.get_performer
    client.active_artifact_version = lambda _project, series: service._projection(project.id).get_active_artifact_version(series)
    client.artifact_version = lambda _project, version: service._projection(project.id).get_artifact_version(version)
    requested = []

    def read(_project, version_id):
        requested.append(version_id)
        version = service._projection(project.id).get_artifact_version(version_id)
        assert version is not None, 'Remote blob API expects a version UUID, not its SHA-256'
        return service.read_project_blob(project.id, version.sha256)

    client.read_project_blob = read
    client.create_review_batch = service.create_review_batch
    client.export_review_batch = service.export_review_batch
    client.cancel_review_batch = service.cancel_review_batch
    client._work_order_by_id = lambda _project_id, _order_id: None
    client._call = lambda _method, _path, *, payload, **_kwargs: payload['record']
    parent = tmp_path / 'usb'
    parent.mkdir()
    arguments = dict(principal=owner.principal, project_id=project.id, layer_id=layer.id,
                     placement='external', assignee_id=performer.id, coordinates=((1, 1),),
                     image_representation_id=str(images.id), vector_representation_id=str(vectors.id),
                     destination_parent=parent, idempotency_key=str(uuid4()))
    return client, service, project, arguments, requested


def test_external_remote_stitch_downloads_by_version_uuid(remote):
    client, _service, _project, arguments, requested = remote
    order = client.issue_work(kind='stitch', **arguments)
    assert isinstance(order, WorkOrder)
    assert len(requested) == 1 and len(requested[0]) == 36
    assert (Path(order.destination) / 'sources/1_1.png').read_bytes() == b'image-a'


def test_external_remote_review_is_signed_and_links_issued_review_batch(remote):
    client, service, project, arguments, requested = remote
    progress = []
    order = client.issue_work(kind='vector_review', progress=lambda *row: progress.append(row), **arguments)
    assert [row[:2] for row in progress if row[2].startswith("Запись пакета")] == [(1, 2), (2, 2)]
    assert order.related_batch_id
    batch = service._projection(project.id).get_review_batch(order.related_batch_id)
    assert batch is not None and batch.state.value == 'issued'
    assert batch.selection == order.selection and len(batch.items) == order.frame_count
    assert (Path(order.destination) / 'kraken-review.sig').is_file()
    vectors = list((Path(order.destination) / 'vectors').glob('*.cif'))
    assert len(vectors) == 1
    assert hashlib.sha256(vectors[0].read_bytes()).hexdigest() == batch.items[0].vector_sha256
    assert requested == []
    package = Path(order.destination)
    manifest = json.loads((package / 'kraken-review.json').read_text(encoding='utf-8'))
    expected = {item['relative_path'] for item in manifest['files']}
    actual = {path.relative_to(package).as_posix() for path in package.rglob('*') if path.is_file()}
    assert actual == expected | {'kraken-review.json', 'kraken-review.sig'}


def test_review_return_upload_omits_source_images(remote):
    client, service, project, arguments, _requested = remote
    order = client.issue_work(kind='vector_review', **arguments)
    batch = service._projection(project.id).get_review_batch(order.related_batch_id)

    def inspect_upload(_path, *, source, **_kwargs):
        with ZipFile(source) as archive:
            names = set(archive.namelist())
        assert {'kraken-review.json', 'kraken-review.sig'} <= names
        assert len([name for name in names if name.startswith('vectors/')]) == 1
        assert not any(name.startswith('images/') for name in names)
        return {}

    sender = ExportReviewBatchMixin()
    sender.auth = SimpleNamespace(access_token='test')
    sender._http = SimpleNamespace(upload=inspect_upload)
    sender._upload_review_return(order.destination, batch, operation='commit', idempotency_key='return')


def test_external_review_registration_failure_cancels_batch(remote):
    client, service, project, arguments, _requested = remote
    created = []
    original = client.create_review_batch

    def record_batch(**kwargs):
        batch = original(**kwargs)
        created.append(batch.id)
        return batch

    client.create_review_batch = record_batch
    client._call = lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError('HTTP 422'))
    with pytest.raises(ValueError, match='HTTP 422'):
        client.issue_work(kind='vector_review', **arguments)
    batch = service._projection(project.id).get_review_batch(created[0])
    assert batch is not None and batch.state.value == 'cancelled'


def test_external_review_response_loss_preserves_recorded_order(remote):
    client, service, project, arguments, _requested = remote
    created = []
    original = client.create_review_batch

    def record_batch(**kwargs):
        batch = original(**kwargs)
        created.append(batch.id)
        return batch

    client.create_review_batch = record_batch
    client._call = lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError('response lost'))
    client._work_order_by_id = lambda _project_id, order_id: SimpleNamespace(id=order_id) if order_id == created[0] else None
    client.cancel_review_batch = lambda **_kwargs: pytest.fail('A recorded order must not be cancelled')
    recovered = client.issue_work(kind='vector_review', **arguments)
    assert recovered.id == created[0]
    batch = service._projection(project.id).get_review_batch(created[0])
    assert batch is not None and batch.state.value == 'issued'


def test_planned_external_review_retries_export_and_recovers_registered_order(remote, tmp_path):
    client, service, project, arguments, _ = remote
    ref = WorkReference(str(project.id), str(uuid4()), str(uuid4()))
    prefix = f"/api/v1/projects/{ref.project_id}/planned-work/{ref.plan_id}/{ref.item_id}"
    arguments.update(kind="vector_review", work_reference=ref)
    client.create_review_batch = CreateReviewBatchMixin.create_review_batch.__get__(client)
    client.export_review_batch = ExportReviewBatchMixin.export_review_batch.__get__(client)
    client.auth.access_token = "test"
    client.cancel_review_batch = lambda **kw: pytest.fail("Reusable batch cancelled")
    batch = None
    record = None
    export_keys = []
    register_attempts = []

    def call(method, path, *, payload=None, idempotency_key=None, **kwargs):
        nonlocal batch, record
        if method == "GET" and path == f"/api/v1/projects/{project.id}/reviews":
            return {"items": [encode_model(batch)]}
        assert method == "POST"
        if path == prefix + "/preflight":
            assert idempotency_key == arguments["idempotency_key"]
            assert payload["coordinates"] == [[1, 1]]
            return {"order": record}
        if path == prefix + "/review-batches":
            if batch is None:
                batch = service.create_review_batch(
                    principal=arguments["principal"], project_id=project.id, **payload, idempotency_key=idempotency_key,
                )
            return encode_model(batch)
        assert path == prefix + "/issue"
        assert payload["coordinates"] == [[1, 1]] and payload["record"]["id"] == batch.id
        register_attempts.append(idempotency_key)
        record = payload["record"]
        raise TimeoutError("Lost registration response")

    def download(path, *, destination, method, headers, **kwargs):
        nonlocal batch
        assert method == "POST" and path == f"{prefix}/package/{batch.id}"
        export_keys.append(headers["Idempotency-Key"])
        folder = tmp_path / f"export-{len(export_keys)}"
        batch = service.export_review_batch(
            principal=arguments["principal"], batch=batch, destination=folder, idempotency_key=export_keys[-1],
        )
        if len(export_keys) == 1:
            raise TimeoutError("Lost archive response")
        with ZipFile(destination, "x") as archive:
            for file in folder.rglob("*"):
                if file.is_file():
                    archive.write(file, file.relative_to(folder).as_posix())

    client._call = call
    client._http = SimpleNamespace(download=download)
    with pytest.raises(TimeoutError, match="archive response"):
        client.issue_work(**arguments)
    order = client.issue_work(**arguments)
    assert client.issue_work(**arguments) == order
    assert register_attempts == [arguments["idempotency_key"]]
    assert len(set(export_keys)) == 2
    assert order.related_batch_id == batch.id
    assert (Path(order.destination) / "kraken-review.sig").is_file()


@pytest.mark.parametrize("placement, operation", [("external", "preflight"), ("server", "issue")])
def test_planned_issue_unknown_route_fails_before_export_without_fallback(remote, placement, operation):
    client, _service, project, arguments, _ = remote
    ref = WorkReference(str(project.id), str(uuid4()), str(uuid4()))
    arguments.update(kind="vector_review", placement=placement, work_reference=ref)
    paths = []

    def unsupported(method, path, **kwargs):
        paths.append(path)
        raise ValueError("HTTP 404")

    client._call = unsupported
    with pytest.raises(ValueError, match="HTTP 404"):
        client.issue_work(**arguments)
    assert paths == [f"/api/v1/projects/{ref.project_id}/planned-work/{ref.plan_id}/{ref.item_id}/{operation}"]
    assert not list(arguments["destination_parent"].iterdir())


@pytest.mark.parametrize("mismatch", ["project", "principal"])
def test_planned_issue_checks_reference_and_session_before_remote_request(remote, mismatch):
    client, _service, project, arguments, _ = remote
    project_id = str(uuid4()) if mismatch == "project" else str(project.id)
    ref = WorkReference(project_id, str(uuid4()), str(uuid4()))
    if mismatch == "principal":
        arguments["principal"] = SimpleNamespace(id=str(uuid4()))
    client._call = lambda *args, **kwargs: pytest.fail("Unexpected request")
    with pytest.raises(ValueError, match="другому проекту|текущую учётную запись"):
        client.issue_work(kind="vector_review", work_reference=ref, **arguments)


def test_planned_stitch_reuses_prepared_package_and_preserves_edited_companion(remote):
    client, _service, project, args, downloads = remote
    ref = WorkReference(str(project.id), str(uuid4()), str(uuid4()))
    args.update(kind="stitch", work_reference=ref, companion_representations=(("Extra", args["image_representation_id"]),))
    records = []

    def post(method, path, *, payload, **kwargs):
        if path.endswith("/preflight"):
            return {"order": None}
        assert method == "POST" and path.endswith("/issue")
        records.append(payload["record"])
        if len(records) == 1:
            raise OSError("Registration unavailable")
        return records[-1]

    client._call = post
    with pytest.raises(OSError, match="Registration unavailable"):
        client.issue_work(**args)
    (companion,) = args["destination_parent"].glob("*/**/Extra/images/1_1.png")
    original = companion.read_bytes()
    companion.write_bytes(b"user edits")
    with pytest.raises(ValueError, match="пакет изменён"):
        client.issue_work(**args)
    assert len(records) == 1 and companion.read_bytes() == b"user edits"
    companion.write_bytes(original)
    order = client.issue_work(**args)
    assert records[0] == records[1] and len(downloads) == 2
    assert list(args["destination_parent"].iterdir()) == [Path(order.destination)]
    assert (Path(order.destination) / "слои/Extra/images/1_1.png").read_bytes() == original


@pytest.mark.parametrize("other_actor", [False, True])
def test_other_registered_package_wins_without_publishing_losing_copy(remote, other_actor):
    client, _service, project, args, _ = remote
    winner = args["destination_parent"] / "winner"
    winner.mkdir()
    (winner / "kraken-work.json").write_bytes(b"other package")
    registered = None

    def post(method, path, *, payload, **kwargs):
        nonlocal registered
        if path.endswith("/preflight"):
            if registered is not None and other_actor:
                raise RemoteServerError("Already issued", status=409)
            return {"order": None}
        assert method == "POST" and path.endswith("/issue")
        registered = payload["record"] | {"id": str(uuid4()), "destination": str(winner)}
        if other_actor:
            registered["created_by"] = str(uuid4())
            raise RemoteServerError("Already issued", status=409)
        return registered

    client._call = post
    ref = WorkReference(str(project.id), str(uuid4()), str(uuid4()))
    if other_actor:
        client.get_work_plan = lambda pid, plan: SimpleNamespace(
            item=lambda item: SimpleNamespace(work_order_ids=(registered["id"],)),
        )
        client._work_order_by_id = lambda pid, oid: decode_model(WorkOrder, registered)
        with pytest.raises(ValueError, match="уже выдана другим запросом"):
            client.issue_work(kind="stitch", work_reference=ref, **args)
    else:
        assert Path(client.issue_work(kind="stitch", work_reference=ref, **args).destination) == winner
    assert not client.pending_frame_issue(ref)
    assert list(args["destination_parent"].iterdir()) == [winner]
    assert (winner / "kraken-work.json").read_bytes() == b"other package"


def test_resume_registered_package_after_usb_publish_interruption(remote, monkeypatch):
    client, _service, project, args, downloads = remote
    ref = WorkReference(str(project.id), str(uuid4()), str(uuid4()))
    record = None
    registrations = 0

    def post(method, path, *, payload, **kwargs):
        nonlocal record, registrations
        if path.endswith("/preflight"):
            return {"order": record}
        assert method == "POST" and path.endswith("/issue")
        registrations += 1
        record = payload["record"]
        return record

    client._call = post
    original = Path.rename

    def disconnect(path, destination):
        if Path(destination).parent == args["destination_parent"]:
            raise OSError("USB disconnected after registration")
        return original(path, destination)

    assert not client.pending_frame_issue(ref)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", disconnect)
        with pytest.raises(OSError, match="USB disconnected"):
            client.issue_work(kind="stitch", work_reference=ref, **args)
    assert client.pending_frame_issue(ref)
    actor = client.auth.principal
    with monkeypatch.context() as patch:
        patch.setattr(client.auth, "principal", SimpleNamespace(id=str(uuid4())))
        assert not client.pending_frame_issue(ref)
        with pytest.raises(FileNotFoundError):
            client.resume_frame_issue(ref)
    order = client.resume_frame_issue(ref)
    assert not client.pending_frame_issue(ref) and registrations == 1 and len(downloads) == 1
    assert order.id == record["id"] and order.created_by == actor.id
    assert list(args["destination_parent"].iterdir()) == [Path(order.destination)]
    assert (Path(order.destination) / "sources" / "1_1.png").read_bytes() == b"image-a"


@pytest.mark.parametrize("part", ["stage", "folder", "destination"])
def test_resume_refuses_paths_outside_its_own_staging_area(remote, part):
    client, _service, project, args, _ = remote
    ref = WorkReference(str(project.id), str(uuid4()), str(uuid4()))

    def post(_method, path, **kwargs):
        if path.endswith("/preflight"):
            return {"order": None}
        raise OSError("Server not ready")

    client._call = post
    with pytest.raises(OSError, match="Server not ready"):
        client.issue_work(kind="stitch", work_reference=ref, **args)
    journal = client._frame_issue_receipt(ref)
    receipt = json.loads(journal.read_text("utf-8"))
    if part == "destination":
        receipt["order"][part] = str(args["destination_parent"].parent / "unrelated")
    else:
        receipt[part] = "../unrelated"
    journal.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="каталог|накопителю"):
        client.resume_frame_issue(ref)
    (source,) = args["destination_parent"].glob("*/**/sources/1_1.png")
    assert source.read_bytes() == b"image-a"
