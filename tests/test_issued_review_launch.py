from types import SimpleNamespace

from kraken_hub.presentation.qt.parts.send_selection_review import SendSelectionReviewMixin


def test_review_package_opens_images_and_vectors_in_contour(tmp_path):
    package = tmp_path / "review"
    (package / "images").mkdir(parents=True)
    (package / "vectors").mkdir()

    class Controller(SendSelectionReviewMixin):
        def _launch_managed_plugin(self, plugin, *, arguments):
            self.launch = (plugin, arguments)

    controller = Controller()
    controller.service = SimpleNamespace(get_project=lambda _pid: SimpleNamespace(width=4))
    controller.open_issued_work(
        SimpleNamespace(
            destination=str(package),
            project_id="project",
            launch_mode="review-package",
            transport="files",
            placement=SimpleNamespace(value="external"),
            kind=SimpleNamespace(value="vector_review"),
        )
    )
    assert controller.launch == (
        "contour",
        (
            "--input-dir",
            str(package / "images"),
            "--cif-dir",
            str(package / "vectors"),
            "--output-dir",
            str(package / "vectors"),
            "--kraken-review-manifest",
            str(package / "kraken-review.json"),
            "--frames-per-row",
            "4",
        ),
    )


def test_server_review_uses_http_package_cache_without_server_path():
    class Controller(SendSelectionReviewMixin):
        def _open_server_review_package(self, order):
            self.opened = order.id

    controller = Controller()
    controller.open_issued_work(SimpleNamespace(
        id="review-order",
        destination="Z:/server-only/path",
        launch_mode="review-package",
        placement=SimpleNamespace(value="server"),
    ))
    assert controller.opened == "review-order"


def test_server_review_return_uses_local_cache(tmp_path):
    class Controller(SendSelectionReviewMixin):
        service = SimpleNamespace(data_dir=tmp_path)

        def load_review_return(self, source, *, discard_after_commit):
            self.returned_source = source, discard_after_commit

    order = SimpleNamespace(id="review-order", project_id="project", assignee_id="reviewer")
    package = Controller()._review_package_path(order)
    package.mkdir(parents=True)
    (package / "edited.cif").write_text("edited")
    reopened = Controller()
    reopened.return_issued_work(order)
    assert reopened.returned_source == (str(package), True)
    assert (package / "edited.cif").read_text() == "edited"


def test_review_launch_reports_project_read_failure(tmp_path):
    from kraken_hub.application.remote_error import RemoteServerError

    package = tmp_path / "review"
    (package / "images").mkdir(parents=True)
    (package / "vectors").mkdir()
    controller = SendSelectionReviewMixin()
    errors = []
    controller._error = errors.append

    def unavailable(_project_id):
        raise RemoteServerError("offline")

    controller.service = SimpleNamespace(get_project=unavailable)
    controller._launch_review_package(package, project_id="project")
    assert errors == ["offline"]
