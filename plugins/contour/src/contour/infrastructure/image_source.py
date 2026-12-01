"""Adapt an explicit asset stream to Contour's existing image-loader port."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
from kraken_core.asset_source import AssetDownloadProfile, AssetSource, ServerAssetSource

from contour.utils import load_image_color


@dataclass(frozen=True)
class AssetImageLoader:
    source: AssetSource
    logical_root: Path
    profile_callback: Callable[[AssetDownloadProfile], None] | None = field(default=None, repr=False, compare=False)

    def __call__(self, path: str) -> np.ndarray:
        relative = Path(path).relative_to(self.logical_root).as_posix()
        if self.profile_callback is not None and isinstance(self.source, ServerAssetSource):
            profile = AssetDownloadProfile()
            try:
                with self.source.open(relative, profile=profile) as stream:
                    started = perf_counter()
                    image = load_image_color(stream)
                    profile.decode_ms = (perf_counter() - started) * 1000.0
                    return image
            except Exception as exc:
                profile.error = type(exc).__name__
                raise
            finally:
                self.profile_callback(profile)
        with self.source.open(relative) as stream:
            return load_image_color(stream)
