"""E2-D: matte edge refinement with the EXISTING model output (no new model).

SAM 2.1 produces a low-resolution mask (256 px logits) that the runner upsamples: edges are smooth blobs that do not
follow the image (and give a hard cut once thresholded). Refinement: an edge-aware GUIDED FILTER (He et al.) of the SAM
probability matte with the plate's luma as the guide, applied only in a band around the matte boundary (interior and
exterior keep SAM's values). The matte then follows real image edges, and blurred image edges (motion-blurred hands)
give a correspondingly soft matte edge. Measurements: edge alignment (plate gradient at the 0.5 contour, share of
contour within 1 px of a Canny edge), edge transition width, flow-compensated boundary jitter, holes/islands.
"""
from __future__ import annotations

import cv2
import numpy as np

RADIUS = 6          # px (full resolution)
EPS = 4e-4          # on [0,1] intensities
BAND = 12           # px either side of the 0.5 boundary
CONTRAST = 0.06     # local luma std at which refinement is fully applied; below it SAM's own edge is kept
# (E2-D visual check: without this the filter bled the dark crowd into the walker's jeans/hand edges - a fringe that
#  the edge metrics rated as an improvement)


def guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    k = (2 * r + 1, 2 * r + 1); f = lambda x: cv2.boxFilter(x, cv2.CV_32F, k, normalize=True, borderType=cv2.BORDER_REFLECT)
    mI, mp = f(I), f(p); a = (f(I * p) - mI * mp) / (f(I * I) - mI * mI + eps); b = mp - a * mI
    return f(a) * I + f(b)


def refine(gray: np.ndarray, prob: np.ndarray, r: int = RADIUS, eps: float = EPS, band: int = BAND,
           contrast: float = CONTRAST) -> np.ndarray:
    """gray, prob: uint8 HxW. Returns refined probability uint8. Applied only near the boundary AND where the guide
    has local contrast to follow."""
    I = gray.astype(np.float32) / 255.0; p = prob.astype(np.float32) / 255.0
    q = np.clip(guided_filter(I, p, r, eps), 0, 1)
    edge = cv2.morphologyEx((p > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    w = cv2.GaussianBlur(cv2.dilate(edge, np.ones((2 * band + 1, 2 * band + 1), np.uint8)).astype(np.float32), (0, 0), band / 3)
    w = np.clip(w / max(w.max(), 1e-6), 0, 1)
    k = (2 * r + 1, 2 * r + 1)
    sd = np.sqrt(np.maximum(cv2.boxFilter(I * I, cv2.CV_32F, k) - cv2.boxFilter(I, cv2.CV_32F, k) ** 2, 0))
    w = w * np.clip(sd / contrast, 0, 1)
    return (np.clip(w * q + (1 - w) * p, 0, 1) * 255).astype(np.uint8)


def edge_metrics(gray: np.ndarray, prob: np.ndarray) -> dict:
    m = prob > 127
    cont = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    g = cv2.magnitude(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    can = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8)) > 0
    trans = ((prob > 25) & (prob < 230)).sum() / max(cont.sum(), 1)
    return {"contour_gradient_mean": float(g[cont].mean()) if cont.any() else 0.0,
            "contour_on_canny_edge_frac": float(can[cont].mean()) if cont.any() else 0.0,
            "transition_width_px": float(trans)}
