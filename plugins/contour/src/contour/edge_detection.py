"""Modern edge / gradient elevation algorithms.

This module gathers a collection of gradient and edge detection operators that
can be used interchangeably by the contour/via/polygon extractor, pipeline
steps and debug visualizations. Every public function returns a ``uint8``
elevation map (0..255) so the results can be fed into templates, watershed,
percentile thresholding and overlay rendering without additional
normalization.

Supported methods (``build_gradient_elevation`` dispatcher):

* ``sobel`` — classic Sobel/L2 gradient magnitude (baseline).
* ``scharr`` — Scharr operator, numerically optimal 3x3 filter; sharper than
  Sobel on fine edges.
* ``laplacian`` — |Laplacian| (second order derivative).
* ``log`` — Laplacian of Gaussian (multi-scale blob / edge response).
* ``auto_canny`` — Canny with automatic hysteresis thresholds from the
  median (Rosebrock style).
* ``structured`` — Structured Random Forest edge detection (requires
  ``cv2.ximgproc`` + a trained model). Falls back to Scharr + non-maximum
  thinning when the backend or model is unavailable.
* ``ridge`` — Hessian-ridge response that highlights crest lines and tubular
  structures (uses ``cv2.ximgproc.RidgeDetectionFilter`` when available,
  otherwise a NumPy Hessian eigenvalue fallback).
* ``phase_congruency`` — multi-scale / multi-orientation phase congruency, a
  contrast-invariant edge feature used by recent SOTA pipelines. Pure
  NumPy/OpenCV implementation that requires no external models.
* ``combined`` — element-wise maximum of several methods (robust ensemble).

These algorithms are intentionally implemented without a hard dependency on
``opencv-contrib`` / PyTorch: the heavy-weight methods degrade gracefully so
the widget keeps working inside the ``opencv-python`` only environment.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from contour._native.backend import edge_map as _rust_edge_map

from .utils import ensure_uint8

# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

EDGE_METHOD_SOBEL = "sobel"
EDGE_METHOD_SCHARR = "scharr"
EDGE_METHOD_LAPLACIAN = "laplacian"
EDGE_METHOD_LOG = "log"
EDGE_METHOD_AUTO_CANNY = "auto_canny"
EDGE_METHOD_STRUCTURED = "structured"
EDGE_METHOD_RIDGE = "ridge"
EDGE_METHOD_PHASE_CONGRUENCY = "phase_congruency"
EDGE_METHOD_COMBINED = "combined"


EDGE_METHOD_CHOICES: tuple[str, ...] = (
    EDGE_METHOD_SOBEL,
    EDGE_METHOD_SCHARR,
    EDGE_METHOD_LAPLACIAN,
    EDGE_METHOD_LOG,
    EDGE_METHOD_AUTO_CANNY,
    EDGE_METHOD_STRUCTURED,
    EDGE_METHOD_RIDGE,
    EDGE_METHOD_PHASE_CONGRUENCY,
    EDGE_METHOD_COMBINED,
)


def normalize_edge_method(name: str | None) -> str:
    text = str(name or "").strip().lower()
    if not text:
        return EDGE_METHOD_SOBEL
    aliases = {
        "sobel_l2": EDGE_METHOD_SOBEL,
        "sobel3": EDGE_METHOD_SOBEL,
        "canny": EDGE_METHOD_AUTO_CANNY,
        "canny_auto": EDGE_METHOD_AUTO_CANNY,
        "phase": EDGE_METHOD_PHASE_CONGRUENCY,
        "phasecongruency": EDGE_METHOD_PHASE_CONGRUENCY,
        "pc": EDGE_METHOD_PHASE_CONGRUENCY,
        "hed": EDGE_METHOD_STRUCTURED,
        "ml": EDGE_METHOD_STRUCTURED,
    }
    if text in aliases:
        return aliases[text]
    if text in EDGE_METHOD_CHOICES:
        return text
    return EDGE_METHOD_SOBEL


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Return a single-channel uint8 copy of ``image``."""
    return _rust_edge_map(image, "gray", {})


def _to_bgr(image: np.ndarray) -> np.ndarray:
    data = ensure_uint8(image)
    if data.ndim == 2:
        return cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)
    if data.ndim == 3 and data.shape[2] == 4:
        return cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)
    return data


def _normalize_float_map(magnitude: np.ndarray) -> np.ndarray:
    """Normalize an arbitrary float response into ``uint8`` [0..255]."""
    return _rust_edge_map(magnitude, "normalize", {})


def _smooth_for_derivatives(gray: np.ndarray, smooth: bool) -> np.ndarray:
    if not smooth or gray.size == 0:
        return gray
    return cv2.GaussianBlur(gray, (3, 3), 0)


def _empty_like_gray(image: np.ndarray) -> np.ndarray:
    """Return an empty uint8 map that matches the 2D shape of ``image``."""

    if image is None:
        return np.zeros((0, 0), dtype=np.uint8)
    shape = image.shape[:2] if hasattr(image, "shape") else (0, 0)
    return np.zeros(shape, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Basic derivative operators
# ---------------------------------------------------------------------------


def sobel_magnitude(image: np.ndarray, ksize: int = 3, *, smooth: bool = True) -> np.ndarray:
    """Classical Sobel-based L2 gradient magnitude (uint8)."""
    return _rust_edge_map(image, "sobel", {"ksize": int(ksize), "smooth": bool(smooth)})


def scharr_magnitude(image: np.ndarray, *, smooth: bool = True) -> np.ndarray:
    """Scharr gradient magnitude — the numerically optimal 3x3 derivative.

    Produces sharper fine-detail response than a classic Sobel filter.
    """
    return _rust_edge_map(image, "scharr", {"smooth": bool(smooth)})


def laplacian_magnitude(image: np.ndarray, ksize: int = 3, *, smooth: bool = True) -> np.ndarray:
    return _rust_edge_map(image, "laplacian", {"ksize": int(ksize), "smooth": bool(smooth)})


def laplacian_of_gaussian(
    image: np.ndarray,
    sigmas: Iterable[float] = (1.0, 2.0, 3.5),
) -> np.ndarray:
    """Multi-scale Laplacian of Gaussian response (uint8).

    Combines several characteristic scales and returns the per-pixel
    maximum absolute response. Useful for blob-like features (vias).
    """
    return _rust_edge_map(image, "log", {"sigmas": list(sigmas)})


# ---------------------------------------------------------------------------
# Canny with automatic thresholds
# ---------------------------------------------------------------------------


def auto_canny(
    image: np.ndarray,
    sigma: float = 0.33,
    *,
    aperture_size: int = 3,
    l2gradient: bool = True,
) -> np.ndarray:
    """Canny edge detector with median-based automatic thresholds.

    The thresholds follow the widely used ``(1 ± sigma) * median`` rule and
    provide a robust, parameter-free edge mask that adapts to image
    illumination.
    """
    return _rust_edge_map(
        image,
        "auto_canny",
        {"sigma": float(sigma), "aperture_size": int(aperture_size), "l2gradient": bool(l2gradient)},
    )


# ---------------------------------------------------------------------------
# Structured edge detection (opencv-contrib) with graceful fallback
# ---------------------------------------------------------------------------


_STRUCTURED_EDGE_MODEL_SEARCH_PATHS: tuple[str, ...] = (
    "model.yml.gz",
    "model.yml",
    "resources/models/structured_edges_model.yml.gz",
    "resources/models/structured_edges_model.yml",
)


def _structured_edge_model_path() -> Path | None:
    package_root = Path(__file__).resolve().parent
    for suffix in _STRUCTURED_EDGE_MODEL_SEARCH_PATHS:
        candidate = package_root / suffix
        if candidate.exists():
            return candidate
    for suffix in _STRUCTURED_EDGE_MODEL_SEARCH_PATHS:
        candidate = package_root.parent / suffix
        if candidate.exists():
            return candidate
    return None


def structured_edges(image: np.ndarray) -> np.ndarray:
    """Structured Random Forest edge detection (Dollar & Zitnick).

    Uses ``cv2.ximgproc.createStructuredEdgeDetection`` when available and a
    trained model ships with the project (``resources/models/`` or the
    ``contour`` package root). When the runtime does not provide
    ``opencv-contrib`` we transparently fall back to a strong classic
    operator (Scharr magnitude with non-maximum thinning) so the pipeline
    keeps working.
    """
    return _rust_edge_map(image, "structured", {})


def _scharr_nonmax_thinned(image: np.ndarray) -> np.ndarray:
    """Scharr magnitude with non-maximum suppression along the gradient."""
    return _rust_edge_map(image, "thin", {})


# ---------------------------------------------------------------------------
# Ridge detection (Hessian-based)
# ---------------------------------------------------------------------------


def ridge_response(image: np.ndarray, *, sigma: float = 1.5) -> np.ndarray:
    """Highlight ridge / crest structures using Hessian eigenvalues.

    Tries to use ``cv2.ximgproc.RidgeDetectionFilter`` first and falls back
    to an explicit Hessian eigenvalue computation implemented with NumPy.
    """
    return _rust_edge_map(image, "ridge", {"sigma": float(sigma)})


# ---------------------------------------------------------------------------
# Phase congruency (contrast-invariant edge feature)
# ---------------------------------------------------------------------------


def phase_congruency(
    image: np.ndarray,
    *,
    num_scales: int = 4,
    num_orientations: int = 6,
    min_wavelength: float = 3.0,
    scale_factor: float = 2.1,
) -> np.ndarray:
    """Peter Kovesi style phase congruency edge feature.

    Phase congruency is a dimensionless edge measure that is invariant to
    image contrast and illumination changes. It is routinely used in
    SOTA pipelines (including learnt edge detectors as supervision targets).

    Implementation notes: pure NumPy/OpenCV, using log-Gabor filters in the
    frequency domain. Designed to work on reasonably sized images (we
    internally downscale huge inputs to keep the FFT cheap).
    """
    return _rust_edge_map(
        image,
        "phase_congruency",
        {
            "num_scales": int(num_scales),
            "num_orientations": int(num_orientations),
            "min_wavelength": float(min_wavelength),
            "scale_factor": float(scale_factor),
        },
    )


# ---------------------------------------------------------------------------
# Combined / ensemble
# ---------------------------------------------------------------------------


_DEFAULT_COMBINED_METHODS: tuple[str, ...] = (
    EDGE_METHOD_SCHARR,
    EDGE_METHOD_LOG,
    EDGE_METHOD_PHASE_CONGRUENCY,
)


def combined_elevation(image: np.ndarray, methods: Iterable[str] | None = None) -> np.ndarray:
    """Pixel-wise maximum of several elevation maps.

    This ensemble consistently outperforms individual operators in the
    presence of low contrast / illumination gradients and is a cheap,
    training-free stand-in for learnt edge detectors.
    """
    return _rust_edge_map(image, "combined", {"methods": None if methods is None else list(methods)})


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def build_gradient_elevation(image: np.ndarray, method: str = EDGE_METHOD_SOBEL) -> np.ndarray:
    """Return a uint8 elevation map for ``image`` using ``method``.

    Unknown methods gracefully fall back to ``sobel``.
    """
    return _rust_edge_map(image, normalize_edge_method(method), {})


def gradient_color_map(
    image: np.ndarray,
    method: str = EDGE_METHOD_SOBEL,
    *,
    colormap: int = cv2.COLORMAP_TURBO,
) -> np.ndarray:
    """Return a coloured heatmap of ``image`` produced by ``method``.

    Handy for debug overlays in the UI.
    """

    elevation = build_gradient_elevation(image, method)
    return cv2.applyColorMap(elevation, colormap)
