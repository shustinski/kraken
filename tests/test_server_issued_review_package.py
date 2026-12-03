import asyncio
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from fastapi import Depends, FastAPI, Header, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from kraken_server.interface.http.routes.work_orders import register
from kraken_server.interface.session import SessionPrincipal
from kraken_server.services import ForbiddenError


def test_assigned_reviewer_downloads_server_package_without_path_access(tmp_path):
    package = tmp_path / "server-only" / "work-orders" / "batch"
    (package / "images").mkdir(parents=True)
    (package / "vectors").mkdir()
    (package / "images" / "1_1.jpg").write_bytes(b"image")
    (package / "vectors" / "1_1.cif").write_bytes(b"vector")

    class Backend:
        def get_work_order(self, project_id, order_id):
            assert order_id == "order"
            return dict(id="order", project_id=project_id, placement="server", kind="vector_review",
                         assignee_id="performer", related_batch_id="batch", destination=str(package))

        def get_performer(self, performer_id):
            assert performer_id == "performer"
            return dict(id="performer", principal_id="reviewer")

        def _server_work_directory(self, project_id, batch_id):
            assert (project_id, batch_id) == ("project", "batch")
            return package

    app = FastAPI()
    actor = {"id": "reviewer"}

    def project_reader():
        return SessionPrincipal(actor["id"], "local", "token")

    register(SimpleNamespace(
        app=app, backend=Backend(), heavy_operations=asyncio.Semaphore(1),
        Depends=Depends, Header=Header, Query=Query, StreamingResponse=StreamingResponse,
        run_in_threadpool=run_in_threadpool, shared_mutation_actor=project_reader,
        project_reader=project_reader, command_context=lambda *_args, **_kwargs: None,
    ))
    client = TestClient(app)
    response = client.get("/api/v1/projects/project/work-orders/order/package")
    assert response.status_code == 200
    with ZipFile(BytesIO(response.content)) as archive:
        assert archive.read("images/1_1.jpg") == b"image"
        assert archive.read("vectors/1_1.cif") == b"vector"

    actor["id"] = "other"
    with pytest.raises(ForbiddenError):
        client.get("/api/v1/projects/project/work-orders/order/package")
