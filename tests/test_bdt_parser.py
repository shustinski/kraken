"""The BDT stitch-layout parser against synthetic and real AtMEGA files."""

from pathlib import Path

import pytest

from kraken_manager.domain.bdt import parse_bdt

REAL_BDT = Path("D:/kraken/Atmega/Сшивка/AtMEGA_M1/AtMEGA_M1.bdt")


def _text(*records: tuple[str, int, int], header: str | None = None) -> str:
    lines = [header or "SizeFX=  2000 SizeFY=  2000 LMa=   66 NameBDF=TEST"]
    for name, i, j in records:
        lines.append(f"Type=  4(bmp256) NameFile=X:\\AtMEGA\\jpg\\{name}")
        lines.append("X=  1851 Y=     0 *Scale=   1.000 Calculate=  4 Capt Level=   1.000")
        lines.append(f"J,I={j:6d}{i:6d}")
    return "\r\n".join(lines) + "\r\n"


def test_parser_reads_header_and_records_with_x_is_i_and_y_is_j() -> None:
    document = parse_bdt(
        _text(("AtMEGA_M1_0000.jpg", 1, 1), ("AtMEGA_M1_0001.jpg", 2, 1), ("AtMEGA_M1_0067.jpg", 1, 67))
    )
    assert document.valid
    assert (document.size_fx, document.size_fy, document.lma) == (2000, 2000, 66)
    assert document.name_bdf == "TEST"
    assert [(record.stem, record.x, record.y) for record in document.records] == [
        ("AtMEGA_M1_0000", 1, 1),
        ("AtMEGA_M1_0001", 2, 1),
        ("AtMEGA_M1_0067", 1, 67),
    ]
    assert document.records[0].px_x == 1851 and document.records[0].px_y == 0
    mapping = document.mapping()
    assert mapping["atmega_m1_0067"] == (1, 67)


def test_parser_accepts_bytes_str_and_trailing_blank_lines() -> None:
    text = _text(("a.bmp", 3, 4))
    assert parse_bdt(text.encode("latin-1")).valid
    assert parse_bdt(text + "\r\n\r\n").valid
    single = parse_bdt(text.replace("\r\n", "\n"))
    assert single.records[0].x == 3 and single.records[0].y == 4


def test_parser_rejects_a_broken_header() -> None:
    document = parse_bdt(_text(("a.bmp", 1, 1), header="Размер= 2000"))
    assert not document.valid
    assert document.errors[0].line == 1


def test_parser_fails_closed_on_misaligned_records() -> None:
    document = parse_bdt(_text(("a.bmp", 1, 1)) + "J,I=    1    1\r\n")
    assert not document.valid
    assert any("три строки" in error.message for error in document.errors)


def test_parser_rejects_malformed_record_lines() -> None:
    broken_type = _text(("a.bmp", 1, 1)).replace("NameFile=", "NameFile")
    broken_position = _text(("a.bmp", 1, 1)).replace("X=  1851", "W=  1851")
    broken_cell = _text(("a.bmp", 1, 1)).replace("J,I=", "I,J=")
    for payload in (broken_type, broken_position, broken_cell):
        document = parse_bdt(payload)
        assert not document.valid, payload
    # Other records still parse; errors point at the broken line only.
    mixed = _text(("a.bmp", 1, 1)).replace("X=  1851", "W=  1851") + _text(("b.bmp", 2, 1)).split("\r\n", 1)[1]
    document = parse_bdt(mixed)
    assert not document.valid
    assert len(document.records) == 1


def test_parser_rejects_duplicate_stems_and_coordinates() -> None:
    duplicate_stem = parse_bdt(_text(("a.bmp", 1, 1), ("a.jpg", 2, 1)))
    assert not duplicate_stem.valid
    assert any("дважды" in error.message for error in duplicate_stem.errors)
    # The duplicate record is dropped, so the mapping never carries two owners for one stem.
    assert [record.key for record in duplicate_stem.records] == ["a"]
    duplicate_coordinate = parse_bdt(_text(("a.bmp", 1, 1), ("b.bmp", 1, 1)))
    assert not duplicate_coordinate.valid
    assert any("занята" in error.message for error in duplicate_coordinate.errors)


def test_parser_rejects_non_positive_coordinates() -> None:
    document = parse_bdt(_text(("a.bmp", 0, 1)))
    assert not document.valid
    assert any("некорректной координатой" in error.message for error in document.errors)


@pytest.mark.skipif(not REAL_BDT.drive or not REAL_BDT.exists(), reason="AtMEGA reference drive is not mounted")
def test_real_mega_m1_layout_has_the_expected_grid_and_no_duplicates() -> None:
    document = parse_bdt(REAL_BDT.read_bytes())
    assert document.valid, document.errors[:3]
    assert len(document.records) == 4422
    columns = {record.x for record in document.records}
    rows = {record.y for record in document.records}
    assert min(columns) == 1 and max(columns) == 66
    assert min(rows) == 1 and max(rows) == 67
    keys = [record.key for record in document.records]
    assert len(keys) == len(set(keys))
    coordinates = {(record.x, record.y) for record in document.records}
    assert len(coordinates) == len(document.records)
