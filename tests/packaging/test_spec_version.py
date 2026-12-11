from __future__ import annotations

from pathlib import Path

SPEC_DIR = Path(__file__).resolve().parents[2] / "packaging" / "plugins"

VERSION_SOURCES = {
    "Contour.spec": "plugins/contour/src/contour/__version__.py",
    "CSliser.spec": "plugins/csliser/src/csliser/__init__.py",
    "Krona.spec": "plugins/krona/src/krona/version.py",
    "Karakal.spec": "plugins/karakal/src/karakal/version.py",
    "KateGB.spec": "plugins/kategb/src/kategb/__init__.py",
    "Cartograph.spec": "plugins/cartograph/pyproject.toml",
    "NeuralImage.spec": "plugins/neuralimage/src/neuralimage/lib/version.py",
    "NeuralImageClient.spec": "plugins/neuralimage/src/neuralimage/lib/version.py",
    "ValidationGradientWidgetLite.spec": "plugins/neuralimage/src/neuralimage/lib/version.py",
    "KrakenAdmin.spec": "pyproject.toml",
}


def test_specs_read_version_from_the_source_file() -> None:
    for filename, relative_path in VERSION_SOURCES.items():
        source = (SPEC_DIR / filename).read_text(encoding="utf-8")
        assert "APP_VERSION" in source
        assert "BUILD_NAME" in source
        assert relative_path.replace("/", " / ") in source or relative_path.split("/")[-1] in source
        assert "spec_version" not in source


def test_only_full_neuralimage_spec_keeps_torch() -> None:
    full = (SPEC_DIR / "NeuralImage.spec").read_text(encoding="utf-8")
    assert 'excludes=[]' in full
    for filename in VERSION_SOURCES:
        if filename == "NeuralImage.spec":
            continue
        source = (SPEC_DIR / filename).read_text(encoding="utf-8")
        assert '"torch"' in source
