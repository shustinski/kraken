"""Strict Contour CIF exchange profile for physically registered stitching.

Reuse Contour primitive conversion and authored keyhole decoding. Unknown CIF
commands, scaling, calls, multiple layers and malformed polygons fail closed;
the interactive reader's permissive skipping is inappropriate for stitching.
"""

import hashlib


class CifStitchError(ValueError):
    def __init__(self, code, detail, *, polygon_id=None, command_index=None):
        self.code, self.polygon_id, self.command_index = code, polygon_id, command_index
        location = (f" polygon {polygon_id}" if polygon_id is not None else "") + (
            f" command {command_index}" if command_index is not None else ""
        )
        super().__init__(f"CIF [{code}]{location}: {detail}")


def load_stitch_cif(path, *, expected_sha256, image_size, max_bytes=16 * 1024**2, max_vertices=1000000):
    from kraken_core.safe_files import open_regular_read

    from contour.serializers_parts.cif_box_primitive_polygon import _cif_primitives_to_polygons
    from contour.serializers_parts.split_linked_polygon_rings import _split_linked_polygon_rings

    with open_regular_read(path) as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("CIF exceeds its input budget or its pinned SHA-256 differs")
    text = data.decode("utf-8-sig")
    from contour._native import backend

    primitives, body_commands = backend.cif_parse_stitch(text, image_size, max_vertices)
    _, decoded_size, polygons = _cif_primitives_to_polygons(path, primitives)
    if len(polygons) != len(body_commands):
        raise CifStitchError("incomplete_decode", "A CIF primitive was omitted by the decoder")
    if decoded_size != tuple(image_size):
        raise ValueError("Decoded CIF dimensions differ from the image calibration")
    return backend.stitch_geometries(polygons, body_commands, _split_linked_polygon_rings)
