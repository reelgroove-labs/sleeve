"""Read-only evidence for a finished, straight cardboard panel on coloured backing."""
import cv2 as cv
import numpy as np

from scan_paper_border import SIDES
from scan_paper_face import aligned_edge


def panel_boundary(strip, zero, ppm):
    """Distinguish a fold from a diffuse shadow. Return positions in the TIFF."""
    px = lambda mm: max(1, round(mm * ppm))
    width = strip.shape[1]
    cols = np.arange(px(2), width-px(2), px(1.5))
    if len(cols) < 40 or zero < px(2) or len(strip)-zero < px(1):
        return None
    samples = cols[:, None] + np.arange(-px(.7), px(.7))
    gray = cv.cvtColor(strip, cv.COLOR_BGR2GRAY).astype(np.float32)
    light = np.median(gray[:, samples], axis=2).T
    lab = cv.cvtColor(strip, cv.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.median(lab[:, samples, 1:], axis=2).transpose(1, 0, 2)
    backing = np.median(chroma[:, zero-px(1.95):zero-px(1.6)], axis=1)
    if (np.quantile(np.linalg.norm(backing-128, axis=1), .08) < 11
            or np.quantile(np.linalg.norm(backing-np.median(backing, axis=0), axis=1), .95) > 8):
        return None
    face = np.median(chroma[:, zero+1:zero+px(.33)], axis=1)
    # Even a short strip of retained backing must veto a global match.
    exterior = np.median(lab[zero-px(1.95):zero-px(1.6)], axis=0)
    cut = np.median(lab[zero:zero+px(.16)], axis=0)
    same = np.linalg.norm(cut-exterior, axis=1) < 6
    if np.lib.stride_tricks.sliding_window_view(same, px(.55)).all(1).any():
        return None
    direction = face-backing
    energy = np.sum(direction**2, axis=1)
    projection = np.sum((chroma-backing[:, None])*direction[:, None], axis=2)/np.maximum(1, energy[:, None])
    offsets = np.arange(-px(.85), px(.35))

    def sustained(test):
        run = np.lib.stride_tricks.sliding_window_view(test, px(.12), axis=1).all(2)
        return np.where(run.any(1), offsets[run.argmax(1)], np.nan)

    def spans(mask, fraction):
        return mask.mean() >= fraction and all(part.mean() >= .35 for part in np.array_split(mask, 8))

    outer = light[:, zero-px(2):zero-px(1.5)].mean(1)
    shade = light[:, zero-px(1.20):zero-px(.27)].min(1)
    inside = np.median(light[:, zero:zero+px(.26)], axis=1)
    if np.quantile(outer-shade, .10) < 36:
        return None
    # A deep trough followed by a sustained rise on the same straight line.
    # Dark printed patches can have almost no rise, but must be distinct from
    # the backing and continue the dark area inside the panel.
    rise = sustained(light[:, zero+offsets] >= (shade+.70*(inside-shade))[:, None])
    bright = (inside-shade >= 35) & np.isfinite(rise)
    close = bright & (rise >= -.28*ppm) & (rise <= .045*ppm)
    distinct = (energy >= 11**2) & (projection[:, zero] > .60)
    if ((shade < 50).mean() >= .70 and close.mean() >= .68 and distinct.mean() >= .90
            and np.quantile(abs(rise[bright]), .95) <= .29*ppm
            and np.ptp(cols[close]) > .64*width):
        dark = (inside < 75) & distinct & (np.median(light[:, zero:zero+px(.5)], axis=1) < 90)
        if spans(close | dark, .90):
            return 'shadow and panel transition', rise[close], cols[close]

    # On a softly lit edge, locate the first sustained print dots relative
    # to the local detail inside the design, independently of colour.
    residual = abs(gray-cv.GaussianBlur(gray, (7, 1), 1.4))
    detail = cv.GaussianBlur(residual[:, samples].mean(2).T, (5, 1), 1)
    noise = np.median(detail[:, zero-px(1.65):zero-px(1.25)], axis=1)
    reference = np.median(detail[:, zero+px(.2):zero+px(.65)], axis=1)
    textured = (reference > 2.2) & (reference > noise*2.5) & (noise < 1.6)
    hits = detail > np.maximum(1.65, noise+.32*(reference-noise))[:, None]
    runs = np.lib.stride_tricks.sliding_window_view(hits, px(.18), axis=1).all(2)
    raster = runs.argmax(1)-zero
    supported = textured & runs.any(1)
    if supported.mean() < .62 or np.ptp(cols[supported]) < .75*width:
        return None
    colour = sustained(projection[:, zero+offsets] >= .82)
    colour_ok = (energy >= 11**2) & (colour >= -.36*ppm) & (colour <= .14*ppm)
    # A dark design may start in the penumbra. Accept the offset only
    # with a second, distributed colour measurement and a quiet exterior.
    limit = .49 if spans(colour_ok, .88) and np.median(inside) < 90 else .22
    good = supported & (raster >= -limit*ppm) & (raster <= .10*ppm)
    if (good.sum() < .93*supported.sum() or (good | colour_ok).mean() < .86
            or np.quantile(noise, .95) > 1.6):
        return None
    if not spans(good | colour_ok, .86):
        return None
    return 'printed raster at scanner shadow', raster[good], cols[good]


def ink_clearance(image, source, edges, mark, ppm):
    """Compare actual ink near an OCR mismatch on pale stock."""
    if (mark.get('kind') != 'tight_margin' or mark.get('side') not in SIDES
            or min(mark.get('source_glyph_gap_mm', 0), mark.get('gap_mm', 0)) < .16
            or abs(mark['gap_mm']-mark['source_glyph_gap_mm']) > .08):
        return None
    turn = SIDES.index(mark['side'])
    raw, covered, pad = source
    view = np.rot90(image, turn)
    lo, hi = mark['span_px']
    if turn >= 2:
        lo, hi = view.shape[1]-hi, view.shape[1]-lo
    xs = slice(lo-round(.6*ppm), hi+round(.6*ppm))
    if xs.start < 0 or xs.stop > view.shape[1] or np.max(edges[turn].depth[xs]) > .5:
        return None
    h, outside = round(1.2*ppm), round(.28*ppm)
    area = np.s_[pad-outside:pad+h, pad+xs.start:pad+xs.stop]
    if not np.rot90(covered, turn)[area].all() or np.min(view[0, xs, 3]) < 128 or np.min(view[1:h, xs, 3]) < 250:
        return None
    scan = cv.cvtColor(np.rot90(raw, turn)[area], cv.COLOR_BGR2GRAY)
    saved = cv.cvtColor(view[:h, xs, :3], cv.COLOR_BGR2GRAY)
    if np.min(scan[:outside]) < 155:
        return None
    a, b = scan[outside:] < 150, saved < 150
    if (a.sum() < .06*ppm**2 or (a & b).sum() < .85*(a | b).sum()
            or np.min(saved[:round(.14*ppm)]) < 155):
        return None
    gap = min(a.any(1).argmax(), b.any(1).argmax())
    if gap >= .16*ppm and abs(gap-mark['gap_mm']*ppm) <= .08*ppm:
        return int(gap)


def confirm_saved_card(path, scans, dpi, review, margin, excluded):
    """Only explain outstanding doubts. Never write a file or change crop decisions."""
    from scan_paper_border_review import observations

    ppm = float(dpi or 0.)/25.4
    issues = [*review.get('findings', ()), *review.get('unmeasured', ())]
    marks = margin.get('findings', ())
    if (len(scans) != 1 or not 12 <= ppm <= 78 or review.get('reason') or margin.get('reason')
            or margin.get('unread_rotations') or not review.get('saved_png_recheck')
            or not margin or margin.get('status') not in ('checked', 'doubt')):
        return review, margin
    if issues:
        if (marks or review.get('status') not in ('unmeasured', 'conflict')
                or any(item.get('kind', 'missing_paper') != 'missing_paper' for item in issues)
                or len({item['side'] for item in issues}) != 1
                or issues[0]['side'] in excluded):
            return review, margin
    elif review.get('status') != 'verified' or not marks:
        return review, margin
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if (image is None or image.ndim != 3 or image.shape[2] not in (3, 4)
            or image.dtype != np.uint8 or not all(112 <= n/ppm <= 132 for n in image.shape[:2])):
        return review, margin
    if image.shape[2] == 3:
        image = cv.cvtColor(image, cv.COLOR_BGR2BGRA)
    cv.setRNGSeed(1)
    edges, source = observations(image, scans, ppm, revision=True, border_mm=4.2)
    if source is None:
        return review, margin
    if not issues:
        gaps = [ink_clearance(image, source, edges, mark, ppm) for mark in marks]
        if all(gaps):
            margin = dict(margin, findings=[dict(mark, verified_ink_clearance_px=gap)
                                            for mark, gap in zip(marks, gaps)])
        return review, margin

    side = issues[0]['side']
    turn = SIDES.index(side)
    strip = aligned_edge(source, edges[turn], turn, ppm, max_drift_mm=.8)
    if strip is None:
        return review, margin
    band, zero, line = strip
    interior = slice(round(1.5*ppm), -round(1.5*ppm))
    if np.max(abs(edges[turn].depth[interior]-line[interior])) > 1.15:
        return review, margin
    result = panel_boundary(band, zero, ppm)
    if result is None:
        return review, margin
    basis, positions, cols = result
    for issue in issues:
        lo, hi = issue['span_px']
        if turn >= 2:
            lo, hi = len(line)-hi, len(line)-lo
        if not np.any((cols >= lo-2*ppm) & (cols <= hi+2*ppm)):
            return review, margin
    proof = dict(side=side, basis=basis, sample_count=len(cols),
                 median_px=float(np.median(positions)), original_findings=issues)
    return dict(review, status='verified', findings=[], unmeasured=[],
                confirmed_sections=[*review.get('confirmed_sections', ()), proof]), margin
