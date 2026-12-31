"""Turning on enlargement must not move any centre pixels, even on fallback export."""
from pathlib import Path
import sys
import numpy as np
root = Path(__file__).resolve().parents[1] / 'Resources'
sys.path[:0] = [str(root), str(root / 'Tools')]
import studio_bridge as bridge
from scan_facts_route import expand_label_rim, restore_label_rim

for dpi in (300, 600):
    pm = dpi / 25.4
    radius = 49 * pm
    n = 2 * round(radius + 3 * pm)
    c = n / 2 - .5
    y, x = np.ogrid[:n, :n]
    d = np.hypot(x - c, y - c)
    paper = np.clip((radius + .5 - d) * 255, 0, 255).astype('uint8')
    data = np.random.default_rng(42).integers(20, 90, (n, n, 4), dtype=np.uint8)
    data[:, :, 3] = (d >= pm * 3.7) * 255
    data[d >= radius, :3] = 220
    data[d < radius - 1.5 * pm, :3] = 42
    aligned = data[..., :3].copy()
    aligned[d < radius - 1.5 * pm] = 157
    # Deliberately different texture around the spindle.
    data[d < 8 * pm, :3] = np.random.default_rng(7).integers(
        0, 256, (int((d < 8 * pm).sum()), 3), dtype=np.uint8)
    out = data.copy()
    cover = np.ones_like(d, bool)
    assert expand_label_rim(out, aligned, cover, paper, (c, c), radius, pm, np.ones(3))
    assert np.array_equal(out[..., 3], data[..., 3])
    safe = (d <= radius - 1.5 * pm) | (d > radius + pm + 2)
    assert np.array_equal(out[safe], data[safe])
    assert np.max(out[(d > radius) & (d < radius + pm - 2), 0]) < 120
    restored = restore_label_rim(out, radius, pm)
    trim = round(pm)
    mid = slice(trim, -trim)
    inner = d[mid, mid] < radius - 1.5 * pm
    assert np.array_equal(restored[inner], data[mid, mid][inner])
    empty = data.copy()
    assert not expand_label_rim(empty, aligned, cover, paper * 0, (c,c), radius, pm, np.ones(3))
    assert np.array_equal(empty, data)
    print(dpi, 'centre, alpha, outer vinyl, rim extension and fallback export OK')
new = {'applied': 'user retouch: paper label rim enlarged 1 mm radially'}
old = {'applied': 'paper label and printing enlarged 1 mm'}
assert bridge.label_grown(new) == bridge.label_grown(old) == 1
assert bridge.rim_only(new) and not bridge.rim_only(old)
assert not bridge.rim_only(None) and bridge.label_grown(None) == 0

# A shadow only in the label scan must not turn into a black printed rim.
from scan_facts_route import _rim_shadow_inset
for dpi in (300, 600):
    pm = dpi / 25.4
    radius = 30 * pm
    n = 2 * round(radius + 3 * pm)
    c = n / 2 - .5
    y, x = np.ogrid[:n, :n]
    d = np.hypot(x - c, y - c)
    paper = np.clip((radius + .5 - d) * 255, 0, 255).astype('uint8')
    data = np.full((n, n, 4), 255, np.uint8)
    data[:, :, :3] = np.where(d < radius, 60, 200)[:, :, None]
    aligned = data[..., :3].copy()
    arc = (x < c) & (y > c)
    shade = (d > radius - .22 * pm) & (d < radius + .5 * pm) & arc
    aligned[shade] = 28
    args = (aligned, paper, (c, c), radius, pm, np.ones(3))
    inset = _rim_shadow_inset(data, *args)
    assert np.min(inset[440:635]) > .2 * pm
    assert np.max(inset[800:]) == 0
    out = data.copy()
    assert expand_label_rim(out, aligned, np.ones_like(d, bool), paper, (c,c), radius, pm, np.ones(3))
    region = (x < c - pm*4) & (y > c + pm*4) & (d > radius) & (d < radius + pm - 1)
    assert np.min(out[region, 0]) >= 56
    printed = data.copy()
    printed[shade] = [28, 28, 28, 255]
    assert not _rim_shadow_inset(printed, *args).any()
    aligned[:] = data[:, :, :3]
    assert not _rim_shadow_inset(data, *args).any()
    print(dpi, 'label-only shadow corrected, confirmed print and clean edge protected')
