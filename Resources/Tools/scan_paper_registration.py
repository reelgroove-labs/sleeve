"""Register an exported paper image and refine the match at native resolution."""
import cv2 as cv
import numpy as np


def register_paper(source, output, mask, *, vinyl_tile=False, faint_print=False, exact_matches=False):
    """Return a raw-to-output transform with distributed, subpixel print matches."""
    scale = min(.40, 2900/max(*source.shape, *output.shape))
    thin = cv.resize(source, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    print_view = cv.resize(output, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    opaque = cv.resize(mask.astype(np.uint8)*255, print_view.shape[::-1], interpolation=cv.INTER_AREA)
    ink = cv.erode(np.uint8(opaque > 240)*255, np.ones((13,13), np.uint8))
    detector = (cv.SIFT_create(nfeatures=9500, contrastThreshold=.006) if faint_print
                else cv.SIFT_create(nfeatures=6500, contrastThreshold=.015))
    a, left = detector.detectAndCompute(thin, None)
    b, right = detector.detectAndCompute(print_view, ink)
    if left is None or right is None or len(right) < 2:
        return None
    # Subpixel reconstruction of a disc rim must not depend on the
    # randomized search tree built for a previous item in the batch.
    matcher = (cv.BFMatcher(cv.NORM_L2) if exact_matches else
               cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48)))
    pairs = [m for pair in matcher.knnMatch(left, right, k=2) if len(pair)==2
             for m,n in (pair,) if m.distance < .72*n.distance]
    if len(pairs) < 24:
        return None
    points = (np.float32([a[m.queryIdx].pt for m in pairs])+.5)/scale-.5
    target = (np.float32([b[m.trainIdx].pt for m in pairs])+.5)/scale-.5
    transform, good = cv.findHomography(points,target,cv.RANSAC,.72/scale)
    # RANSAC can return a matrix with an empty inlier mask. OpenCV
    # returns None when projecting an empty point array.
    if transform is None or good is None or not np.any(good):
        return None
    good = good.ravel().astype(bool)
    points,target = points[good],target[good]
    _, representative = np.unique(np.floor(target/124).astype(int),axis=0,return_index=True)
    points = points[representative]
    h,w = output.shape
    warped = cv.warpPerspective(source,transform,(w,h),flags=cv.INTER_CUBIC)
    projected = cv.perspectiveTransform(points[None],transform)[0]
    raw_points, print_points = [], []
    for point,(x,y) in zip(points,np.rint(projected).astype(int)):
        if not (32 <= x < w-32 and 32 <= y < h-32):
            continue
        match = warped[y-13:y+14,x-13:x+14]
        if match.std() < (3 if faint_print else 7) or not mask[y-19:y+20,x-19:x+20].all():
            continue
        scores = cv.matchTemplate(output[y-18:y+19,x-18:x+19],match,cv.TM_CCOEFF_NORMED)
        _, score, _, (i,j) = cv.minMaxLoc(scores)
        if score < .90 or not (1 <= i <= 9 and 1 <= j <= 9):
            continue
        dx = subpixel(scores[j,i-1:i+2])
        dy = subpixel(scores[j-1:j+2,i])
        raw_points.append(point)
        print_points.append((x+i-5+dx,y+j-5+dy))
    if len(raw_points) < 20:
        return None
    transform, good = cv.findHomography(np.float32(raw_points),np.float32(print_points),cv.RANSAC,1.)
    if transform is None or good.sum() < 20:
        return None
    good = good.ravel().astype(bool)
    points, pixels = np.float32(raw_points)[good], np.float32(print_points)[good]
    error = np.linalg.norm(cv.perspectiveTransform(points[None],transform)[0]-pixels,axis=1)
    coverage = cv.contourArea(cv.convexHull(pixels)) / (w*h)
    residual = float(np.quantile(error,.90))
    if faint_print:
        # Many independent native matches across a broad area are required
        # when the features themselves have little contrast.
        return transform if len(pixels) >= 60 and coverage >= .14 and residual <= .95 else None
    distributed = coverage >= .14 and residual <= 1.15
    # A partial vinyl tile can show less of the assembled print. It must
    # support more native matches with lower residual on the visible part.
    partial = vinyl_tile and len(pixels) >= 36 and coverage >= .09 and residual <= .95
    return transform if distributed or partial else None


def subpixel(span):
    left, top, right = map(float,span)
    width = 2*top-left-right
    return 0. if width <= 1e-7 else (right-left)/(2*width)
