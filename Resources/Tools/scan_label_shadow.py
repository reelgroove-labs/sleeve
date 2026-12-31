"""Lift broad directional shading on pale vinyl immediately outside the paper."""
import cv2 as cv
import numpy as np


def lift_shadow(crop, paper, cx, cy, radius, edge, px_mm):
    count = len(edge)
    angles = np.arange(count) * (2 * np.pi / count)
    safe_edge = np.maximum(edge, radius - .10 * px_mm)
    distances = np.array([.56, .74, .94, 1.12, 2.15, 2.35, 2.55, 2.75])
    samples = safe_edge[:, None] + distances * px_mm
    x = np.float32(cx + np.cos(angles[:, None]) * samples)
    y = np.float32(cy + np.sin(angles[:, None]) * samples)
    valid = cv.remap(paper, x, y, cv.INTER_LINEAR).max(axis=1) < 8
    colours = cv.remap(cv.blur(crop[:, :, :3], (5, 5)), x, y, cv.INTER_LINEAR).astype(np.float32)
    reference = np.median(colours[:, 4:], axis=1)
    near = np.median(colours[:, :4], axis=1)
    valid &= (reference.min(axis=1) > 160) & (np.ptp(reference, axis=1) < 25)
    if valid.mean() < .70:
        return 0
    deficit = np.min(reference - near, axis=1)
    if np.percentile(deficit[valid], 85) < 12 or np.percentile(deficit[valid], 25) > 8:
        return 0
    lift = np.where(valid, np.clip((deficit - 5) * .55, 0, 20), 0).astype(np.float32)
    window = max(3, (count//75)*2+1)
    padded = np.pad(lift, window, mode='wrap')
    lift = cv.GaussianBlur(padded[None, :], (window, 1), window/5)[0, window:-window]
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    angle = np.arctan2(yy-cy, xx-cx) % (2 * np.pi)
    index = np.floor(angle * count / (2 * np.pi)).astype(np.int32) % count
    depth = (np.hypot(xx-cx, yy-cy) - safe_edge[index])/px_mm
    weight = np.clip((depth-.30)/.26, 0, 1) * np.clip((1.65-depth)/.55, 0, 1)
    amount = np.rint(lift[index] * weight).astype(np.uint8)
    protected = cv.dilate(paper, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    amount[(protected > 0) | (crop[:, :, 3] != 255)] = 0
    top = int(amount.max())
    if top:
        crop[:, :, :3] = cv.add(crop[:, :, :3], np.repeat(amount[:, :, None], 3, axis=2))
    return top
