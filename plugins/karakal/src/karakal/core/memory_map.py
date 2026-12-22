"""Legacy stubs for old projects that pickled a memory map.

The memory-map feature (assembly, export, UI) is removed. Lattice site reading and seam
matching used by sparse-cell marking live in ``frame_lattice``. These dataclasses keep the
same qualified names so ``pickle.load`` of an old ``results.pkl`` still succeeds; project
load then ignores ``memory_map*`` fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .frame_lattice import (  # noqa: F401 — re-export for any stray imports
    CONFLICT,
    DEFECT,
    EMPTY,
    MODE_ONES,
    MODE_PAIR,
    MODE_ZEROS,
    ONE,
    OUTSIDE,
    PARTIAL,
    PAINTED,
    PLACED_ALONE,
    PLACED_BITS,
    PLACED_ESTIMATED,
    SEAM_AMBIGUOUS,
    SEAM_BITS,
    SEAM_EMPTY,
    SEAM_FAILED,
    SEAM_INCONSISTENT,
    STATE_NAMES,
    ZERO,
    FrameSites,
    MemoryMapConfig,
    Pitch,
    Seam,
    _read_mask,
    estimate_pitch,
    match_frames,
    read_frame_sites,
)


@dataclass(frozen=True, slots=True)
class FramePlacement:
    frame_id: str
    x: float
    y: float
    method: str
    width: int = 0
    height: int = 0
    island: int = -1
    sites: int = 0


@dataclass(frozen=True, slots=True)
class MapBlock:
    index: int
    row: int
    col: int
    rows: int
    cols: int
    sites: int
    offset: tuple[float, float] = (0.0, 0.0)
    service: bool = False
    island: int = -1


@dataclass(frozen=True, slots=True)
class MapIsland:
    index: int
    frames: int
    by_bits: int
    blocks: tuple[int, ...] = ()
    placement: str = "reference"
    uncertainty: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class BlockGrid:
    period: int
    gaps: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MemoryMap:
    mode: str
    pitch: Pitch
    field: np.ndarray
    source: np.ndarray
    blocks: tuple[MapBlock, ...]
    frames: tuple[FramePlacement, ...]
    seams: tuple[Seam, ...]
    origin: tuple[float, float] = (0.0, 0.0)
    disagreements: int = 0
    collisions: int = 0
    block_index: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int32))
    orig_rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int32))
    orig_cols: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int32))
    per_row: int = 0
    islands: tuple[MapIsland, ...] = ()
    column_grid: BlockGrid | None = None
    row_grid: BlockGrid | None = None
    gap_cols: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    gap_rows: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    misaligned: tuple[int, ...] = ()
    gaps_removed: tuple[int, int, int] = (0, 0, 0)
    turned: bool = False


@dataclass(frozen=True, slots=True)
class MapFrame:
    frame_id: str
    ones_path: str = ""
    zeros_path: str = ""
    defect_boxes: tuple[tuple[int, int, int, int], ...] = ()


MEMORY_MAP_VERSION = "memory_map.v4-removed"
