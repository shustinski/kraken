"""BDT import mapping mode: planner rules and directory preflight on both backends."""

from pathlib import Path

import pytest

from kraken_manager.application.imports import (
    ImportMappingMode,
    ImportPlanner,
    ImportSource,
)
from kraken_manager.domain.project import GridOrientation, RepresentationKind

from test_server_workspace_inputs_parts.server_layer import _server_layer


def _sources(*names: str) -> tuple[ImportSource, ...]:
    return tuple(ImportSource(f"mem://{name}", name, 8) for name in names)


def _issue_codes(plan, code: str):
    return [issue for issue in plan.issues if issue.code == code]


def test_bdt_mode_maps_by_casefolded_stem() -> None:
    plan = ImportPlanner().plan(
        width=3, height=2,
        sources=_sources("Top_A.jpg", "BOTTOM.BMP"),
        mode=ImportMappingMode.BDT,
        bdt={"top_a": (2, 1), "bottom": (3, 2)},
    )
    assert plan.ready
    assert {(item.source.display_name, item.x, item.y) for item in plan.items} == {
        ("Top_A.jpg", 2, 1),
        ("BOTTOM.BMP", 3, 2),
    }


def test_bdt_mode_reports_unmapped_and_outside_grid_sources() -> None:
    plan = ImportPlanner().plan(
        width=3, height=2,
        sources=_sources("known.jpg", "unknown.jpg", "far.jpg"),
        mode=ImportMappingMode.BDT,
        bdt={"known": (1, 1), "far": (9, 1)},
    )
    assert not plan.ready
    assert [issue.source_keys for issue in _issue_codes(plan, "unmapped_source")] == [("mem://unknown.jpg",)]
    assert [issue.source_keys for issue in _issue_codes(plan, "outside_grid")] == [("mem://far.jpg",)]


def test_bdt_grid_mismatch_blocks_before_any_placement() -> None:
    plan = ImportPlanner().plan(
        width=66, height=65,
        sources=_sources("a.jpg"),
        mode=ImportMappingMode.BDT,
        bdt={"a": (66, 67)},
    )
    mismatch = _issue_codes(plan, "bdt_grid_mismatch")
    assert len(mismatch) == 1 and mismatch[0].blocking


def test_bdt_mode_requires_a_mapping() -> None:
    with pytest.raises(ValueError, match="bdt"):
        ImportPlanner().plan(width=2, height=2, sources=_sources("a.jpg"), mode=ImportMappingMode.BDT)


def _write_layout(root: Path, records: list[tuple[str, int, int]]) -> Path:
    lines = ["SizeFX=  2000 SizeFY=  2000 LMa=   66 NameBDF=TEST"]
    for name, i, j in records:
        lines.append(f"Type=  4(bmp256) NameFile=X:\\data\\{name}")
        lines.append("X=      0 Y=      0 *Scale=   1.000 Calculate=  4 Capt Level=   1.000")
        lines.append(f"J,I={j:6d}{i:6d}")
    path = root / "layer.bdt"
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("latin-1"))
    return path


def _local_project(tmp_path: Path):
    from kraken_hub.composition import EmbeddedProjectService

    local = EmbeddedProjectService(tmp_path / "data")
    session = local.create_initial_account("owner", "Owner", "")
    project = local.create_project(
        principal=session.principal, name="BDT import", width=3, height=2,
        orientation=GridOrientation.Y_DOWN, idempotency_key="project",
    )
    return local, session, project


def test_local_plan_import_directory_uses_bdt_coordinates(tmp_path: Path) -> None:
    local, session, project = _local_project(tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    (images / "shot_a.jpg").write_bytes(b"aaaa")
    (images / "shot_b.jpg").write_bytes(b"bbbb")
    layout = _write_layout(tmp_path, [("shot_a.jpg", 3, 2), ("shot_b.jpg", 1, 1)])
    plan = local.plan_import_directory(
        project=project, directory=images, mode=ImportMappingMode.BDT, bdt_path=layout,
        kind=RepresentationKind.IMAGE,
    )
    assert plan.ready
    assert {(item.source.display_name, item.x, item.y) for item in plan.items} == {
        ("shot_a.jpg", 3, 2),
        ("shot_b.jpg", 1, 1),
    }


def test_local_plan_import_directory_blocks_on_broken_bdt(tmp_path: Path) -> None:
    local, session, project = _local_project(tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    (images / "shot_a.jpg").write_bytes(b"aaaa")
    broken = tmp_path / "broken.bdt"
    broken.write_bytes(b"SizeFX= 2000 SizeFY= 2000 LMa= 66 NameBDF=X\r\nType=garbage\r\n")
    plan = local.plan_import_directory(
        project=project, directory=images, mode=ImportMappingMode.BDT, bdt_path=broken,
    )
    assert not plan.ready
    assert any(issue.code == "bdt_parse" and issue.blocking for issue in plan.issues)


def test_server_plan_import_directory_bdt_mode_resolves_server_paths(tmp_path: Path) -> None:
    from kraken_server.services import CommandContext

    server, local, session, project, _layer, _binding, _representation, context = _server_layer(tmp_path)
    server.profiles, server.identities = local.profiles, local.identities
    root = tmp_path / "server-input"
    root.mkdir()
    (root / "shot_a.jpg").write_bytes(b"image-a")
    (root / "shot_b.jpg").write_bytes(b"image-b")
    layout = _write_layout(tmp_path, [("shot_a.jpg", 2, 2), ("shot_b.jpg", 1, 1)])
    plan = server.plan_import_directory(
        str(project.id),
        {"directory": str(root), "mode": "bdt", "bdt_path": str(layout)},
        CommandContext(str(session.principal.id), "plan", None),
    )
    assert not any(issue["blocking"] and issue["code"] != "sparse_coverage" for issue in plan["issues"])
    placements = {
        (item["source"]["display_name"], item["x"], item["y"])
        for item in plan["items"]
    }
    assert placements == {("shot_a.jpg", 2, 2), ("shot_b.jpg", 1, 1)}


def test_server_plan_import_directory_bdt_parse_returns_blocking_issue(tmp_path: Path) -> None:
    from kraken_server.services import CommandContext

    server, local, session, project, _layer, _binding, _representation, _context = _server_layer(tmp_path)
    server.profiles, server.identities = local.profiles, local.identities
    root = tmp_path / "server-input"
    root.mkdir()
    (root / "shot_a.jpg").write_bytes(b"image-a")
    broken = tmp_path / "broken.bdt"
    broken.write_bytes(b"not a bdt file\r\n")
    plan = server.plan_import_directory(
        str(project.id),
        {"directory": str(root), "mode": "bdt", "bdt_path": str(broken)},
        CommandContext(str(session.principal.id, ), "plan", None),
    )
    assert any(issue["code"] == "bdt_parse" and issue["blocking"] for issue in plan["issues"])
    assert plan["items"] == []
