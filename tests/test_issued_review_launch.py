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
    controller.open_issued_work(
        SimpleNamespace(
            destination=str(package),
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
    package = tmp_path / "package"
    package.mkdir()

    class Controller(SendSelectionReviewMixin):
        def load_review_return(self, source):
            self.returned_source = source

    controller = Controller()
    controller._review_package_caches = {"review-order": SimpleNamespace(name=str(tmp_path))}
    controller.return_issued_work(SimpleNamespace(id="review-order"))
    assert controller.returned_source == str(package)
