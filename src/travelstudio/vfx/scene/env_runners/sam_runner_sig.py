"""Alignment signature shared by the SAM runner (isolated env) and the host check (numpy only)."""
import numpy as np


def align_sig(rgb, block=8):
    """alignment signature: 8x8-block means of luma (tolerant to scaler rounding, sensitive to a 1-frame shift)"""
    y = rgb.astype(np.float32) @ np.float32([0.299, 0.587, 0.114])
    h, w = (y.shape[0] // block) * block, (y.shape[1] // block) * block
    return y[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
