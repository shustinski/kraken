"""The provenance footer drawn on the bottom of every pipeline node.

A single muted line shows the creation date (``D.M.YYYY``) and the creator,
separated by ``·``. The author is dropped when unknown; the whole line is
omitted when neither is present. The line height is added to the node box.
"""
from __future__ import annotations

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QGraphicsSimpleTextItem

from kraken_manager.presentation.qt.layer_management_parts.format_scalar import (
    LayerPipelineSnapshot,
    PipelineLane,
    PipelineNode,
)
from kraken_manager.presentation.qt.layer_management_parts.pipeline_graph_view import PipelineGraphView

FOOTER_LINE_HEIGHT = 16


def _view(qtbot, tmp_path, nodes):
    settings = QSettings(str(tmp_path / "graph.ini"), QSettings.Format.IniFormat)
    settings.setValue("layer-manager/project/layer/expanded-lane", "lane")
    view = PipelineGraphView(settings)
    qtbot.addWidget(view)
    view.resize(850, 400)
    view.set_snapshot(LayerPipelineSnapshot("project", "layer", (
        PipelineLane("lane", "Lane", tuple(nodes), ()),
    )))
    view.show()
    return view


def _footer_texts(item):
    return {
        child.text()
        for child in item.childItems()
        if isinstance(child, QGraphicsSimpleTextItem)
    }


def test_footer_shows_date_and_author(qtbot, tmp_path):
    node = PipelineNode("cif", "CIF", "vector", representation_id="cif", details={
        "создан": "2026-12-09T15:04:05+00:00",
        "автор": "mark",
    })
    item = _view(qtbot, tmp_path, [node])._items["cif"]
    assert "09.12.2026 · mark" in _footer_texts(item)


def test_footer_omits_author_when_unknown(qtbot, tmp_path):
    node = PipelineNode("cif", "CIF", "vector", representation_id="cif", details={
        "создан": "2026-12-09T15:04:05+00:00",
    })
    item = _view(qtbot, tmp_path, [node])._items["cif"]
    texts = _footer_texts(item)
    assert "09.12.2026" in texts
    assert not any("·" in text for text in texts)


def test_footer_absent_without_creation_or_author(qtbot, tmp_path):
    node = PipelineNode("cif", "CIF", "vector", representation_id="cif", details={"note": "x"})
    item = _view(qtbot, tmp_path, [node])._items["cif"]
    assert not any("09.12.2026" in text for text in _footer_texts(item))


def test_footer_grows_node_height(qtbot, tmp_path):
    with_provenance = PipelineNode("cif", "CIF", "vector", representation_id="cif", details={
        "создан": "2026-12-09T15:04:05+00:00", "автор": "mark",
    })
    without = PipelineNode("cif", "CIF", "vector", representation_id="cif", details={})
    tall = _view(qtbot, tmp_path, [with_provenance])._items["cif"].rect().height()
    short = _view(qtbot, tmp_path, [without])._items["cif"].rect().height()
    assert tall - short == FOOTER_LINE_HEIGHT


def test_footer_uses_creation_time_fallback_for_job_nodes(qtbot, tmp_path):
    node = PipelineNode("job", "Step", "job", details={"время": "2026-12-09T15:04:05+00:00", "автор": "ann"})
    item = _view(qtbot, tmp_path, [node])._items["job"]
    assert "09.12.2026 · ann" in _footer_texts(item)
