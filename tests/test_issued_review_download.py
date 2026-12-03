from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_STORED, ZipFile

import pytest

from kraken_hub.infrastructure.remote.parts.export_review_batch import ExportReviewBatchMixin


def test_issued_server_review_is_downloaded_to_client_cache(tmp_path):
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_STORED) as output:
        output.writestr("images/1_1.jpg", b"image")
        output.writestr("vectors/1_1.cif", b"vector")
        output.writestr("kraken-review.json", b"{}")

    calls = []

    class Http:
        def download(self, path, *, token, destination, progress):
            calls.append((path, token))
            destination.write_bytes(archive.getvalue())
            progress(len(archive.getvalue()), len(archive.getvalue()))

    class Service(ExportReviewBatchMixin):
        auth = SimpleNamespace(access_token="token")
        _http = Http()

    progress = []
    order = SimpleNamespace(project_id="project", id="order", destination="Z:/server/package")
    package = Service().download_issued_review_package(
        order, tmp_path / "cache", progress=lambda done, total: progress.append((done, total)),
    )
    assert package == Path(tmp_path / "cache")
    assert (package / "images" / "1_1.jpg").read_bytes() == b"image"
    assert (package / "vectors" / "1_1.cif").read_bytes() == b"vector"
    assert calls == [("/api/v1/projects/project/work-orders/order/package", "token")]
    assert progress[-1] == (0, None)
    assert not list(tmp_path.glob("*.zip"))


def test_cancelled_review_extraction_removes_partial_cache(tmp_path):
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_STORED) as output:
        output.writestr("images/large.jpg", b"x" * (2 * 1024 * 1024))

    class Http:
        def download(self, _path, *, token, destination, progress):
            destination.write_bytes(archive.getvalue())

    class Service(ExportReviewBatchMixin):
        auth = SimpleNamespace(access_token="token")
        _http = Http()

    checks = 0

    def cancel_during_extraction(_done, total):
        nonlocal checks
        if total is None:
            checks += 1
            if checks == 3:
                raise RuntimeError("cancelled")

    target = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="cancelled"):
        Service().download_issued_review_package(
            SimpleNamespace(project_id="project", id="order"), target,
            progress=cancel_during_extraction,
        )
    assert not target.exists()
    assert not list(tmp_path.glob("*.zip"))
