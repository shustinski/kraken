"""Crop the original, version-verified images at a site on the stitched layer."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kraken_manager.domain.stitch_plan import LayerStitchRevision
from kraken_manager.infrastructure.stitching import VerifiedTileSources, pixel_transform


def original_patches(plan_data, export_source, site, cancelled):
    plan = LayerStitchRevision.from_dict(plan_data)
    reference = next(tile for tile in plan.tiles if tile.frame_id == plan.reference_frame_id)
    patches = []
    with TemporaryDirectory(prefix="kraken-originals-") as directory:
        for tile in plan.tiles:
            if cancelled():
                break
            x, y, _ = np.linalg.solve(pixel_transform(tile, reference), (*site, 1))
            if not (-0.5 <= x < tile.width - 0.5 and -0.5 <= y < tile.height - 0.5):
                continue
            version = tile.calibration.artifact.version_id
            path = Path(directory) / "source"
            export_source(version, path)
            image = VerifiedTileSources({version: path}, cancelled=cancelled)(tile)
            left, top = max(0, round(x) - 48), max(0, round(y) - 48)
            crop = image[top : round(y) + 49, left : round(x) + 49].copy()
            label = f"{tile.catalog_xy or tile.frame_id} · {version} · ({x:.1f}, {y:.1f})"
            patches.append((label, crop, (x - left, y - top)))
            path.unlink()
    return patches
