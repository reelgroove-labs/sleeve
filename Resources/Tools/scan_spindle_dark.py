"""Verify the round spindle wall in strongly backlit openings on dark labels."""
import cv2 as cv
import numpy as np


def confirmed_dark_bore(tiles, dpi):
    if len(tiles) < 4:
        return None
    pm = dpi / 25.4
    cy, cx = (np.array(tiles[0].shape[:2]) - 1) / 2
    yy, xx = np.ogrid[:tiles[0].shape[0], :tiles[0].shape[1]]
    depth = np.hypot(xx-cx, yy-cy) / pm
    fields = []
    half_window = max(1, round(.085*pm))
    window = 2*half_window + 1
    for tile in tiles:
        gray = cv.GaussianBlur(tile[:, :, 0], (window,window), max(.8, .05*pm))
        inside = float(np.median(gray[depth < 1.6]))
        outside = float(np.median(gray[(depth > 4.5) & (depth < 5.)]))
        if outside > 100 or inside - outside < 70:
            continue
        fields.append(tile[:, :, 0])
    if len(fields) < 4:
        return None
    angles = np.deg2rad(np.arange(360))
    offset = np.arange(-.50, .51, .02)
    evidence = [cv.GaussianBlur(field.astype(np.float32), (0,0), max(.8,.05*pm)) for field in fields]

    def corroborate(circle):
        x,y,r = circle
        map_x = np.float32(x + np.cos(angles[:, None]) * (r + offset*pm))
        map_y = np.float32(y + np.sin(angles[:, None]) * (r + offset*pm))
        strengths, exposed = [], []
        for field in evidence:
            samples = cv.remap(field, map_x, map_y, cv.INTER_LINEAR)
            step = samples[:,8:] - samples[:,:-8]
            strengths.append(np.any((np.abs(step) > 11) & (np.abs(offset[4:-4]) <= .16), axis=1))
            inner, outer = samples[:,:-12], samples[:,12:]
            transition = (inner >= 145) & (outer <= 120) & (inner-outer > 30)
            exposed.append(np.any(transition & (np.abs(offset[6:-6]) <= .12),axis=1))
        count = np.count_nonzero(strengths, axis=0)
        repeated = count >= 2
        visible = np.count_nonzero(exposed, axis=0) >= 2
        if (repeated.mean() < .90 or min(chunk.mean() for chunk in np.array_split(repeated,8)) < .70
                or np.mean(count >= 3) < .68 or visible.mean() < .37
                or sum(chunk.mean() > .40 for chunk in np.array_split(visible,8)) < 3):
            return None
        return float(visible.mean()), float(repeated.mean())

    confirmed = []
    for level in (.034,.042,.049,.051,.056,.060):
        candidates = []
        for field in fields:
            gray = cv.GaussianBlur(field, (window,window), max(.65,level*pm))
            circles = cv.HoughCircles(gray, cv.HOUGH_GRADIENT, 1, round(.67*pm), param1=55, param2=15,
                                      minRadius=round(3.2*pm), maxRadius=round(4.2*pm))
            if circles is not None:
                for candidate in circles[0]:
                    if np.linalg.norm(candidate[:2]-[cx,cy]) <= .9*pm:
                        candidates.append(candidate)
                        break
        if len(candidates) < 3:
            continue
        candidates = np.stack(candidates).astype(float)
        midpoint = np.median(candidates, axis=0)
        same = ((np.linalg.norm(candidates[:, :2]-midpoint[:2], axis=1) <= .20*pm)
                & (np.abs(candidates[:, 2]-midpoint[2]) <= .08*pm))
        if same.sum() < 3:
            continue
        circle = np.median(candidates[same], axis=0)
        metrics = corroborate(circle)
        if metrics:
            confirmed.append((metrics[0], circle))
    if len(confirmed) < 2:
        return None
    score, best = max(confirmed, key=lambda row: row[0])
    agreed = []
    for visibility, circle in confirmed:
        if np.linalg.norm(circle[:2]-best[:2]) <= .20*pm and abs(circle[2]-best[2]) <= .105*pm:
            agreed.append(circle)
        elif visibility >= score-.06:
            return None
    if len(agreed) < 2:
        return None
    circle = np.median(agreed, axis=0)
    metrics = corroborate(circle)
    if metrics is None:
        return None
    x,y,r = circle
    return (x-cx)/pm, (y-cy)/pm, r/pm, metrics[1]
