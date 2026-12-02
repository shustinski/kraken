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
