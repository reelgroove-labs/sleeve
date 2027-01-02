"""Snijd gecentreerde cd-scans op een lichtpaarse of witte achtergrond uit met OpenCV."""

import argparse
import re
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np


def fit_label_circle(points, seed, radius):
    """Fit the printed edge, with broad angular support and outlier rejection."""
    rng = np.random.default_rng(42)
    trials = points[rng.integers(len(points), size=(2048, 3))]
    origin = trials[:, 0]
    u = trials[:, 1]-origin
    v = trials[:, 2]-origin
    twice_area = 2*(u[:,0]*v[:,1]-u[:,1]*v[:,0])
    keep = abs(twice_area) > .25*radius**2
    origin, u, v, twice_area = origin[keep], u[keep], v[keep], twice_area[keep]
    uu = np.einsum("ij,ij->i", u, u)
    vv = np.einsum("ij,ij->i", v, v)
    centers = origin+np.column_stack((uu*v[:,1]-vv*u[:,1], vv*u[:,0]-uu*v[:,0]))/twice_area[:,None]
    sizes = np.linalg.norm(centers-origin,axis=1)
    keep = (np.linalg.norm(centers-seed,axis=1) < .045*radius) & (abs(sizes-radius) < .06*radius)
    centers, sizes = centers[keep], sizes[keep]
    if not len(sizes):
        raise ValueError("Geen betrouwbare cirkel rond de bedrukking gevonden")
    residual = np.linalg.norm(points[None,:,:]-centers[:,None,:],axis=2)-sizes[:,None]
    # Reject large positive deviations, especially the outer plastic rim.
    tolerance = .004*radius
    votes = (residual >= -tolerance) & (residual <= tolerance)
    sectors = (np.arctan2(points[:,1]-seed[1],points[:,0]-seed[0])+np.pi)*12/np.pi
    sectors = sectors.astype(int)%24
    support = np.column_stack([votes[:,sectors==i].sum(axis=1) for i in range(24)])
    scores = support.clip(0, 20).sum(axis=1)
    best = np.argmax(scores)
    circle = np.r_[centers[best],sizes[best]]
    for _ in range(5):
        vectors = points-circle[:2]
        norms = np.linalg.norm(vectors,axis=1)
        error = norms-circle[2]
        inliers = (error > -tolerance) & (error < .85*tolerance)
        if inliers.sum() < .38*len(points) or len(np.unique(sectors[inliers])) < 12:
            raise ValueError("Onvoldoende steun rond de bedrukte cirkel")
        jacobian = np.column_stack((-vectors/norms[:,None], -np.ones(len(norms))))
        circle += np.linalg.lstsq(jacobian[inliers], -error[inliers], rcond=None)[0]
    return circle


def align_to_printed_text(scan, circle, observed, scale):
    """Use a well-supported arc of dark rim text when one is present."""
    center = circle[:2]/scale
    radius = circle[2]/scale
    angles = np.arange(4320)*(2*np.pi/4320)
    directions = np.column_stack((np.cos(angles),np.sin(angles)))
    depths = np.arange(round(.012*radius),round(.066*radius))
    radii = radius-depths
    x = (center[0]+radii[:,None]*directions[:,0]).astype(np.float32)
    y = (center[1]+radii[:,None]*directions[:,1]).astype(np.float32)
    gray = cv.cvtColor(scan,cv.COLOR_BGR2GRAY)
    samples = cv.remap(gray,x,y,cv.INTER_LINEAR).astype(np.float32)*(255/np.iinfo(scan.dtype).max)
    ink = (samples < 112) & (np.percentile(samples,75,axis=0)>200)
    trace = np.where(ink.any(axis=0),depths[ink.argmax(axis=0)],0)
    measurements = []
    for index, sector in enumerate(np.array_split(trace,48)):
        sector = sector[sector > 0]
        if len(sector) >= 18:
            depth = np.percentile(sector,13)
            if depths[0]+2 < depth < depths[-1]-5:
                measurements.append(((index+.5)*2*np.pi/48,depth))
    if len(measurements) < 20:
        return circle
    angles, gap = np.asarray(measurements).T
    design = np.column_stack((np.cos(angles), np.sin(angles), np.ones(len(gap))))
    if np.linalg.cond(design)>5:
        return circle
    fit = np.linalg.lstsq(design,gap,rcond=None)[0]
    supported = abs(gap-design@fit) < .0025*radius
    if supported.sum() < max(20,.8*len(gap)):
        return circle
    fit = np.linalg.lstsq(design[supported],gap[supported],rcond=None)[0]
    shift = -fit[:2]*scale
    if np.linalg.norm(shift) > .010*circle[2]:
        return circle
    measured = abs(np.linalg.norm(observed-circle[:2],axis=1)-circle[2]) < .004*circle[2]
    centered = circle[:2]+shift
    # Keep a concentric crop inside the reliable points of the label edge.
    inside = min(circle[2], np.quantile(np.linalg.norm(observed[measured]-centered,axis=1),.08))
    if circle[2]-inside > .012*circle[2] or (fit[2]*scale)-(circle[2]-inside) < .008*circle[2]:
        return circle
    return np.r_[centered,inside]


def trim_reflective_ring(scan, circle, scale):
    """Measure a remaining pale rim and keep the outside cut circular."""
    center = circle[:2]/scale
    radius = circle[2]/scale
    angles = np.arange(1440)*(2*np.pi/1440)
    width = max(4, round(radius*.006))
    distances = radius-np.arange(1,3*width+1)
    x = (center[0]+distances[:,None]*np.cos(angles)).astype(np.float32)
    y = (center[1]+distances[:,None]*np.sin(angles)).astype(np.float32)
    gray = cv.cvtColor(scan,cv.COLOR_BGR2GRAY)
    samples = cv.remap(gray,x,y,cv.INTER_LINEAR).astype(np.float32)*(255/np.iinfo(scan.dtype).max)
    profiles = np.median(samples.reshape(len(distances),24,-1),axis=2)
    inner = np.median(profiles[2*width:],axis=0)
    difference = profiles-inner
    bands = difference[:width] > 7
    depth = np.where(bands,np.arange(1,width+1)[:,None],0).max(axis=0)
    depth[depth == width] = 0  # broad tonal changes are not a rim
    adjacent = (depth > 0) & ((np.roll(depth,1)>0) | (np.roll(depth,-1)>0))
    reflective_peak = difference[:width].max(axis=0)-difference[0] > 5
    if adjacent.sum() < 3 or (reflective_peak & adjacent).sum() < 2:
        return 0
    return (np.max(depth[adjacent])+1)*scale


def offset_printed_circle(profiles, depths, coarse, ppm, rows, paper, trough, fade, peaks):
    """Recover a uniform printed field when the existing cut crosses its edge."""
    inner = profiles[depths < -.9 * ppm]
    baseline = np.quantile(inner, .85)
    contrast = paper - trough
    if baseline < 205:
        # A uniformly dark printed field has the opposite transition into
        # bare metal. Multicoloured artwork cannot supply a common baseline.
        baseline = np.median(inner)
        if baseline > 55 or np.ptp(np.quantile(np.median(inner, axis=0), [.1, .9])) > 14:
            return None
        contrast = -contrast
        fade = -fade
        peaks = fade >= cv.dilate(fade, np.ones((3, 1), np.uint8)) - .002
    positions = depths[rows, None]
    candidates = (peaks & (abs(positions) < 2 * ppm) & (abs(paper-baseline) < 10) &
                  (contrast > 18) & (fade > 3))
    rays = np.arange(profiles.shape[1])
    # Each profile is the median of ten angular samples.
    angles = 2 * np.pi * (rays + .45) / len(rays)
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    indices = np.argmin(np.where(candidates, abs(positions), np.inf), axis=0)
    supported = candidates[indices, rays]
    if supported.mean() < .90:
        return None
    points = coarse[:2] + (coarse[2] + positions[indices]) * unit
    try:
        fitted = fit_label_circle(points[supported], coarse[:2], coarse[2])
    except ValueError:
        return None
    # Rim letters can create a second edge. Select again against the circle
    # and require the print-to-metal transition in every octant.
    shift = fitted[:2] - coarse[:2]
    along = unit @ shift
    expected = along + np.sqrt(fitted[2]**2 - shift @ shift + along**2) - coarse[2]
    inward, outward = np.quantile(expected, [.10, .90])
    if inward > -.15 * ppm or outward < .25 * ppm or not 57.4 * ppm <= fitted[2] <= 59.4 * ppm:
        return None
    distance = abs(positions - expected)
    indices = np.argmin(np.where(candidates, distance, np.inf), axis=0)
    supported = candidates[indices, rays] & (distance[indices, rays] <= .25 * ppm)
    if min(sector.mean() for sector in np.array_split(supported, 8)) < .80:
        return None
    # The unprinted rim has a bright reflection beyond the first band. A
    # solid printed border can have the same first transition alone.
    step = depths[1] - depths[0]
    offsets = np.rint(np.linspace(.35, 2.1, 16) * ppm / step).astype(int)
    outer_rows = np.minimum(rows[indices] + offsets[:, None], len(depths) - 1)
    bright = np.quantile(profiles[outer_rows, rays], .85, axis=0)
    if np.mean(supported & (bright - trough[indices, rays] >= 16)) < .60:
        return None
    points = coarse[:2] + (coarse[2] + positions[indices]) * unit
    vectors = points[supported] - fitted[:2]
    lengths = np.linalg.norm(vectors, axis=1)
    design = np.column_stack((vectors / lengths[:, None], np.ones(len(lengths))))
    fitted += np.linalg.lstsq(design, lengths - fitted[2], rcond=None)[0]
    residual = np.linalg.norm(points[supported] - fitted[:2], axis=1) - fitted[2]
    # The printed field can deviate slightly from a perfect circle. Keep the
    # antialiased boundary on the printed side, even along the inward arcs.
    fitted[2] -= .09 * ppm + max(0, -np.quantile(residual, .005))
    return fitted


def rim_lettering_radius(scan, circle, dpi):
    """Check for repeated dark strokes straddling a cut on a light label."""
    ppm = dpi/25.4
    offsets = np.arange(-.85, 1.51, .05)
    angles = np.arange(5760)*(2*np.pi/5760)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    points = circle[:2] + (circle[2]+offsets[:, None, None]*ppm)*directions
    if np.any(points < 0) or np.any(points >= np.array(scan.shape[1::-1])-1):
        return None
    samples = cv.remap(scan, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32),
                       cv.INTER_LINEAR)
    tones = cv.cvtColor(samples, cv.COLOR_BGR2GRAY).astype(np.float32)*(255/np.iinfo(scan.dtype).max)
    local = cv.GaussianBlur(tones, (101, 1), 0, borderType=cv.BORDER_REFLECT)
    ink = (local-tones > 25) & (local > 100)
    sectors = ink.reshape(len(offsets), 8, -1).mean(axis=2)
    around_cut = np.abs(offsets) < .07
    if np.count_nonzero(np.median(sectors[around_cut], axis=0) >= .09) < 6:
        return None
    strong = (ink.mean(axis=1) >= .035) & (np.count_nonzero(sectors >= .025, axis=1) >= 4)
    outside = np.flatnonzero((offsets > .15) & strong)
    if not len(outside):
        return None
    last = outside[-1]
    # Require the strokes to end before the scan backing begins. A continuous
    # ring, reflection or uncertain outer boundary gives no basis to enlarge.
    if offsets[last] > .95 or strong[last+1:].any():
        return None
    # Leave room for weaker antialiased letter tips that fall below the ink threshold.
    margin = offsets[last]+.42
    safe = (offsets > offsets[last]) & (offsets <= margin+.05)
    if np.any(np.mean(tones[safe] > 232, axis=1) > .08):
        return None
    return circle[2] + margin*ppm


def printed_rim_circle(scan, coarse, dpi):
    """Measure the edge of a light printed field followed by a reflective rim."""
    ppm = dpi / 25.4
    step = max(1, round(ppm / 24))
    depths = np.arange(-round(3.3 * ppm), round(3 * ppm), step)
    angles = np.arange(3600) * (2 * np.pi / 3600)
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    gray = cv.cvtColor(scan, cv.COLOR_BGR2GRAY)
    radii = coarse[2] + depths[:, None]
    samples = cv.remap(gray, (coarse[0] + radii * unit[:, 0]).astype(np.float32),
                       (coarse[1] + radii * unit[:, 1]).astype(np.float32), cv.INTER_LINEAR)
    profiles = np.median(samples.reshape(len(depths), 360, 10), axis=2)
    profiles *= 255 / np.iinfo(scan.dtype).max
    profiles = np.median([np.roll(profiles, i, axis=1) for i in (-1, 0, 1)], axis=0)
    profiles = cv.GaussianBlur(profiles, (1, 0), sigmaX=max(.65, .045 * ppm / step))
    px = lambda mm: max(1, round(mm * ppm / step))
    rows = np.arange(px(.55), len(depths) - px(1.25))
    if not len(rows):
        return None

    paper = np.stack([np.median(profiles[row-px(.46):row-px(.13)], axis=0) for row in rows])
    trough = np.stack([np.median(profiles[row+px(.08):row+px(.30)], axis=0) for row in rows])
    reflection = np.stack([np.quantile(profiles[row+px(.38):row+px(1.2)], .75, axis=0) for row in rows])
    fade = -np.gradient(profiles, axis=0)[rows]
    peaks = fade >= cv.dilate(fade, np.ones((3, 1), np.uint8)) - .002
    positions = depths[rows, None]
    offset = offset_printed_circle(profiles, depths, coarse, ppm, rows, paper, trough, fade, peaks)
    if offset is not None:
        return offset
    possible = peaks & (positions >= -2.75 * ppm) & (positions <= .65 * ppm)
    strong = possible & (paper > 184) & (paper - trough >= 36) & (reflection - trough >= 17) & (fade >= 4)
    spokes = unit[::10]
    rays = np.arange(len(spokes))
    first = np.argmax(np.where(strong, fade, -1), axis=0)
    supported = strong[first, rays]
    if supported.sum() < .55 * len(rays):
        return None
    points = coarse[:2] + (coarse[2] + positions[first]) * spokes
    try:
        fitted = fit_label_circle(points[supported], coarse[:2], coarse[2])
    except ValueError:
        return None

    # Follow the same transition through weaker reflections. A stronger
    # edge at another radius can be the physical edge of the disc.
    confirmed = possible & (paper >= 175) & (paper - trough >= 18) & (reflection - trough >= 12) & (fade >= 3)
    for _ in range(4):
        shift = fitted[:2] - coarse[:2]
        along = spokes @ shift
        expected = along + np.sqrt(fitted[2]**2 - shift @ shift + along**2) - coarse[2]
        distance = abs(positions - expected)
        near = confirmed & (distance <= .30 * ppm)
        index = np.argmax(np.where(near, fade - 1.6 * distance / step, -np.inf), axis=0)
        vectors = coarse[:2] + (coarse[2] + positions[index]) * spokes - fitted[:2]
        lengths = np.linalg.norm(vectors, axis=1)
        error = lengths - fitted[2]
        supported = near[index, rays] & (abs(error) <= .18 * ppm)
        if supported.sum() < .63 * len(rays):
            return None
        design = np.column_stack((vectors[supported] / lengths[supported, None], np.ones(supported.sum())))
        fitted += np.linalg.lstsq(design, error[supported], rcond=None)[0]

    if min(sector.sum() for sector in np.array_split(supported, 8)) < 10:
        return None
    gap = coarse[2] - fitted[2]
    displacement = np.linalg.norm(coarse[:2] - fitted[:2])
    # Retain smaller corrections handled by the established thin-rim path.
    # The measured circle must not add anything farther out than the old cut.
    if not .73 * ppm <= gap <= 1.55 * ppm or displacement > gap + .15 * ppm:
        return None
    if not 57.4 * ppm <= fitted[2] <= 59.4 * ppm:
        return None
    fitted[2] -= max(.13 * ppm, -np.quantile(error[supported], .08), displacement - gap)

    # A shallow arc can still meet the circle if the printed edge isn't
    # perfectly round. Require the reflection along a continuous arc
    # before moving the cut past it.
    shift = fitted[:2] - coarse[:2]
    along = spokes @ shift
    cut_depth = along + np.sqrt(fitted[2]**2 - shift @ shift + along**2) - coarse[2]
    from_cut = positions - cut_depth
    remaining = (confirmed & (paper - trough >= 26) & (reflection - trough >= 14) &
                 (fade >= 4) & (from_cut >= -.50 * ppm) & (from_cut <= .08 * ppm))
    strongest = np.argmax(np.where(remaining, fade, -1), axis=0)
    remaining_arc = remaining[strongest, rays]
    neighbors = sum(np.roll(remaining_arc, i).astype(int) for i in range(-7, 8))
    continuous = remaining_arc & (neighbors >= 12)
    if continuous.any():
        extra = .10 * ppm - np.quantile(from_cut[strongest, rays][continuous], .03)
        fitted[2] -= np.clip(extra, 0, .42 * ppm)
    return fitted


def read_dpi(path):
    try:
        info = subprocess.run(["sips", "-g", "dpiWidth", "-g", "dpiHeight", str(path.resolve())],
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Scanresolutie onbekend; geef --dpi op") from error
    values = re.findall(r"dpi(?:Width|Height):\s*([0-9.]+)", info)
    if len(values) != 2:
        raise ValueError("Scanresolutie onbekend; geef --dpi op")
    x, y = map(float, values)
    if min(x,y) <= 0 or abs(x-y) > .5:
        raise ValueError("Verwacht dezelfde positieve dpi voor beide scanassen")
    return (x+y)/2


def fit_center_hole(gray, seed, label_radius, dpi_at_preview, directions):
    """Fit the inner plastic lip independently of the printed label circle."""
    minimum = 14.4*dpi_at_preview/50.8
    maximum = 15.5*dpi_at_preview/50.8
    extent = round(label_radius*.28)
    left, top = np.rint(seed).astype(int)-extent
    window = gray[top:top+2*extent,left:left+2*extent]
    candidates = cv.HoughCircles(
        cv.GaussianBlur(window,(5,5),1), cv.HOUGH_GRADIENT,
        1, 6, param1=42, param2=9,
        minRadius=max(1,int(np.floor(minimum))),
        maxRadius=int(np.ceil(maximum)),
    )
    if candidates is None:
        raise ValueError("Geen duidelijk middengat binnen 15,5 mm gevonden")
    seeds = candidates[0]
    seeds = seeds[np.linalg.norm(seeds[:, :2] - extent, axis=1) <= label_radius * .065]
    if not len(seeds):
        raise ValueError("Middengat ligt te ver uit het centrum")
    probe = directions[::15]
    centers = seeds[:, :2] + (left, top)
    # Compare opposite sectors as well as local contrast. A reflection can
    # produce a strong arc on one side of the hub without enclosing the hole.
    coords = centers[:, None, None, :] + (
        seeds[:, 2, None, None, None] + np.arange(-3, 4)[None, :, None, None]
    ) * probe[None, None, :, :]
    tones = cv.remap(gray, coords[..., 0].reshape(-1, len(probe)).astype(np.float32),
                     coords[..., 1].reshape(-1, len(probe)).astype(np.float32),
                     cv.INTER_LINEAR).reshape(len(seeds), 7, len(probe)).astype(np.float32)
    contrast = tones[:, :2].mean(axis=1) - tones[:, 2:6].min(axis=1)
    sector_strength = np.median(contrast.reshape(len(seeds), 8, -1), axis=2)
    strength = np.quantile(sector_strength, .25, axis=1)
    center = centers[strength.argmax()]
    offsets = np.arange(-4,4.1,.5)
    dcx, dcy = np.meshgrid(offsets,offsets)
    centers = center + np.column_stack((dcx.ravel(),dcy.ravel()))
    sizes = np.linspace(minimum,maximum,13)
    probe = directions[::15]
    trials = centers[:,None,None,:]+sizes[None,:,None,None]*probe[None,None,:,:]
    coords = trials.reshape(-1,len(probe),2)
    blurred = cv.GaussianBlur(gray,(3,3),.65)
    pixels = cv.remap(blurred,coords[:,:,0].astype(np.float32),coords[:,:,1].astype(np.float32),
                      cv.INTER_LINEAR).reshape(len(centers),len(sizes),len(probe)).astype(np.float32)
    # The paper-facing lip is a narrow dark trough. Use the same
    # radial evidence around the entire hole to correct the rough seed.
    interior = centers[:,None,:]+probe[None,:,:]*(minimum*.77)
    baseline = cv.remap(blurred,interior[:,:,0].astype(np.float32),interior[:,:,1].astype(np.float32),
                        cv.INTER_LINEAR).astype(np.float32)
    evidence = np.mean(np.clip(baseline[:,None,:]-pixels,-12,60),axis=2)
    evidence -= .45*np.linalg.norm(centers-center,axis=1)[:,None]
    i,j = np.unravel_index(evidence.argmax(),evidence.shape)
    center, radius = centers[i], sizes[j]
    radii = np.linspace(radius-1.6,radius+1.6,80)
    samples = center + directions[None,:,:]*radii[:,None,None]
    levels = cv.remap(gray,samples[:,:,0].astype(np.float32),samples[:,:,1].astype(np.float32),
                      cv.INTER_LINEAR).astype(np.float32)
    levels = cv.GaussianBlur(levels,(9,5),1.25,borderType=cv.BORDER_REFLECT_101)
    minima = np.argmin(levels+2*np.abs(radii[:,None]-radius),axis=0)
    points = center+directions*radii[minima,None]
    circle = np.r_[center,np.clip(radius,minimum,maximum)]
    for _ in range(6):
        vectors = points-circle[:2]
        length = np.linalg.norm(vectors,axis=1)
        error = length-circle[2]
        inliers = (abs(error) < max(.6,maximum*.048)) & (minima > 1) & (minima < len(radii)-2)
        if inliers.sum() < .24*len(points):
            raise ValueError("Binnenrand van het middengat onvoldoende zichtbaar")
        jacobian = np.column_stack((-vectors/length[:,None],-np.ones(len(length))))
        circle += np.linalg.lstsq(jacobian[inliers],-error[inliers],rcond=None)[0]
        circle[2] = np.clip(circle[2],minimum,maximum)
    return circle


def refine_bright_spindle_wall(gray, circle, ppm):
    """Fit the inner wall at native resolution when the opening is bright."""
    x, y = np.rint(circle[:2]).astype(int)
    patch = gray[y-round(ppm):y+round(ppm), x-round(ppm):x+round(ppm)]
    if not patch.size or np.median(patch) < 225:
        return circle
    directions = np.column_stack((np.cos(np.arange(360)*np.pi/180),
                                  np.sin(np.arange(360)*np.pi/180)))
    offsets = np.arange(-.50*ppm, .51*ppm + .5, .5)
    points = circle[:2] + (circle[2]+offsets[:, None, None])*directions
    smooth = cv.GaussianBlur(gray, (0, 0), max(.65, .04*ppm))
    profiles = cv.remap(smooth, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32),
                        cv.INTER_LINEAR).astype(np.float32)
    fall = -np.gradient(profiles, axis=0)
    peaks = np.argmax(fall[2:-2], axis=0)+2
    rays = np.arange(len(directions))
    sharp = fall[peaks, rays] >= 2.2
    if min(sector.mean() for sector in np.array_split(sharp, 8)) < .55:
        return circle
    edge = points[peaks, rays]
    try:
        fitted = fit_label_circle(edge[sharp], circle[:2], circle[2])
        error = np.abs(np.linalg.norm(edge-fitted[:2], axis=1)-fitted[2])
        reliable = sharp & (error < max(1.25, .085*ppm))
        if min(sector.mean() for sector in np.array_split(reliable, 8)) < .55:
            return circle
        fitted = fit_label_circle(edge[reliable], fitted[:2], fitted[2])
    except ValueError:
        return circle
    shift = np.linalg.norm(fitted[:2]-circle[:2])/ppm
    if not 7.2 <= fitted[2]/ppm <= 7.75 or not .10 <= shift <= .32:
        return circle
    return fitted


def native_hole_wall(scan, hole, dpi):
    """Measure a strongly supported spindle wall near the supplied centre."""
    ppm = dpi / 25.4
    x, y = np.rint(hole[:2]).astype(int)
    extent = round(11 * ppm)
    if min(x, y, scan.shape[1] - x, scan.shape[0] - y) < extent:
        return None
    window = scan[y-extent:y+extent, x-extent:x+extent]
    gray = cv.cvtColor(window, cv.COLOR_BGR2GRAY)
    gray = np.rint(gray.astype(np.float32) * (255 / np.iinfo(scan.dtype).max)).astype(np.uint8)
    sigma = max(1., .085 * ppm)
    circles = cv.HoughCircles(
        cv.GaussianBlur(gray, (0, 0), sigma), cv.HOUGH_GRADIENT,
        1, max(2, round(.30 * ppm)), param1=55, param2=max(24, round(1.95 * ppm)),
        minRadius=round(7.2 * ppm), maxRadius=round(7.75 * ppm),
    )
    if circles is not None:
        candidate = circles[0, 0]
        offset = np.array((x-extent, y-extent, 0))
        if np.linalg.norm((candidate+offset)[:2] - hole[:2]) <= .9 * ppm:
            return refine_bright_spindle_wall(gray, candidate, ppm)+offset
    return None


def spindle_wall_sectors(scan, circle, dpi):
    """Count sectors with a dark spindle wall followed by clear plastic."""
    ppm = dpi / 25.4
    angles = np.arange(288) * (2 * np.pi / 288)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    distances = circle[2] + np.linspace(-.75, .75, 47) * ppm
    points = circle[:2] + distances[:, None, None] * directions
    samples = cv.remap(scan, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32),
                       cv.INTER_LINEAR)
    tones = samples.mean(axis=2) * (255 / np.iinfo(scan.dtype).max)
    wall = np.min(tones[16:31], axis=0)
    following = np.mean(tones[-10:], axis=0)
    sectors = np.median((following - wall).reshape(8, -1), axis=1)
    return int(np.count_nonzero(sectors >= 18))


def recover_spindle_wall(scan, hole, disc_center, dpi):
    """Re-measure from the disc centre when the existing hole fit disagrees."""
    ppm = dpi / 25.4
    if np.linalg.norm(hole[:2] - disc_center) <= .9 * ppm:
        return hole, None
    candidate = native_hole_wall(scan, np.r_[disc_center, 7.5 * ppm], dpi)
    if candidate is None:
        return hole, None
    delta = np.linalg.norm(candidate[:2] - hole[:2]) / ppm
    if delta < .65:
        return hole, None
    old_support = spindle_wall_sectors(scan, hole, dpi)
    new_support = spindle_wall_sectors(scan, candidate, dpi)
    repaired = new_support >= 7 and new_support >= old_support + 2
    return (candidate if repaired else hole), {
        'status': 'repaired' if repaired else 'conflict',
        'shift_mm': round(float(delta), 2),
        'original_sectors': old_support,
        'candidate_sectors': new_support,
    }


def clean_thin_rim(result, alpha, center, radius, dpi):
    """Remove scan spill at affected angles without changing the outer mask."""
    maximum = np.iinfo(result.dtype).max
    strip = max(2,round(.18*dpi/25.4))
    angles = np.arange(3600)*2*np.pi/3600
    directions = np.column_stack((np.cos(angles),np.sin(angles)))
    distances = radius-np.linspace(0,2.5*strip,2*strip+1)
    path = center+distances[:,None,None]*directions
    gray = cv.cvtColor(result,cv.COLOR_BGRA2GRAY)
    sampled = cv.remap(gray,path[:,:,0].astype(np.float32),path[:,:,1].astype(np.float32),
                       cv.INTER_LINEAR).astype(np.float32)*(255/maximum)
    profiles = np.median(sampled.reshape(len(distances),72,-1),axis=2)
    inner = np.median(profiles[-3:],axis=0)
    outer = profiles[:2].mean(axis=0)-inner
    signs = np.where(abs(outer)>5,np.sign(outer),0)
    # A thin optical line repeats across angles, unlike a printed detail.
    run_length = 14
    starts = signs != 0
    for step in range(1,run_length):
        starts &= signs == np.roll(signs,-step)
    if not starts.any():
        return
    active = np.logical_or.reduce([np.roll(starts,step) for step in range(run_length)])
    ring = alpha.copy()
    cv.circle(ring,tuple(np.rint(center*16).astype(int)),round((radius-strip)*16),0,-1,shift=4)
    locations = cv.findNonZero(ring)
    if locations is None:
        return
    xy = locations.reshape(-1,2)
    vectors = xy-center
    radii = np.linalg.norm(vectors,axis=1)
    sectors = (np.arctan2(vectors[:,1],vectors[:,0])*(72/(2*np.pi))).astype(float)
    indexes = np.floor(sectors).astype(int)%72
    selected = active[indexes]
    if not selected.any():
        return
    xy, vectors, radii, indexes = xy[selected], vectors[selected], radii[selected], indexes[selected]
    target = center+vectors*((radii-1.6*strip)/radii)[:,None]
    batches = np.array_split(target, (len(target)+15999)//16000)
    sampled = np.vstack([
        cv.remap(result,chunk[:,0,None].astype(np.float32),chunk[:,1,None].astype(np.float32),
                 cv.INTER_LINEAR).reshape(-1,4)
        for chunk in batches
    ])
    x,y = xy.T
    new_gray = cv.cvtColor(sampled[:,None,:],cv.COLOR_BGRA2GRAY)[:,0].astype(np.float32)
    difference = (gray[y,x].astype(np.float32)-new_gray)*(255/maximum)
    change = difference*signs[indexes] > 4
    result[y[change],x[change],:3] = sampled[change,:3]


def reflective_rim_inset(tone, opacity, ppm):
    """Measure a dark metallic trough between a bright rim and a recovered silver field."""
    px = lambda mm: max(1, round(mm * ppm))
    outer_start, start, stop, recovered_end, field_end = map(px, (.04, .13, .38, .51, .78))
    if not outer_start < start < stop < recovered_end <= field_end <= len(tone):
        return 0
    trough = tone[start:stop].min(axis=0)
    outer = tone[outer_start:start].mean(axis=0)
    recovered = tone[stop:recovered_end].mean(axis=0)
    field = np.median(tone[px(.46):field_end], axis=0)
    hits = ((field >= 125) & (field < 170) & (field-trough > 18)
            & (outer-trough > 15) & (recovered-trough > 12)
            & (opacity[px(.08):stop].min(axis=0) > 235))
    # Require at least 60 degrees of the same feature. Isolated strokes in the print do not qualify.
    arc = np.logical_and.reduce([np.roll(hits, i) for i in range(12)])
    if not arc.any():
        return 0
    band = np.logical_or.reduce([np.roll(arc, -i) for i in range(12)])
    dark = tone[:stop, band] <= field[band] - 12
    deeper = np.flatnonzero(dark.mean(axis=1) >= .25)
    return int(deeper[-1])+1 if len(deeper) else 0


def output_disc_circle(image, dpi):
    """Fit the outer circle of an already cut native-size disc."""
    if image.ndim != 3 or image.shape[2] != 4:
        return None
    maximum = np.iinfo(image.dtype).max
    alpha = image[:, :, 3]
    contours, _ = cv.findContours((alpha >= maximum / 2).astype(np.uint8),
                                  cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        return None
    x, y = max(contours, key=cv.contourArea)[:, 0].astype(float).T
    if len(x) < 3:
        return None
    cx, cy, c = np.linalg.lstsq(np.column_stack((2*x, 2*y, np.ones(len(x)))), x*x+y*y, rcond=None)[0]
    radius = np.sqrt(c+cx*cx+cy*cy)
    ppm = dpi / 25.4
    if not 54*ppm <= radius <= 62*ppm or np.std(np.hypot(x-cx, y-cy)) > .08*ppm:
        return None
    return cx, cy, radius


def refine_visible_plastic_arc(alpha, distance, circle, points, source, final, zero, ppm, sectors):
    """Verify the last visible rim against the source at the current cut, per arc."""
    cx, cy, radius = circle
    px = lambda mm: max(1, round(mm*ppm))
    width = points.shape[1]//sectors
    half = width//2
    count = 2*sectors

    def blocks(values):
        return values.reshape(len(values), sectors, width)[:, :, :2*half].reshape(len(values), count, half)

    maximum = np.iinfo(alpha.dtype).max
    opacity = cv.remap(alpha, points[:, :, 0], points[:, :, 1], cv.INTER_LINEAR)
    coverage = np.median(blocks(opacity), axis=2)/maximum
    raw = np.median(blocks(source), axis=2)
    rendered = np.median(blocks(final), axis=2)
    inner = slice(zero+px(.60), zero+px(1.02))
    raw_ink = np.median(raw[inner], axis=0)
    rendered_ink = np.median(rendered[inner], axis=0)
    dark = (raw_ink <= 39) & (rendered_ink <= 39) & (abs(raw_ink-rendered_ink) <= 9)
    backing = np.median(raw[:zero-px(2.4)+1], axis=0) >= 202

    # Anchor the measurement on the existing alpha edge of each arc. Its
    # radius can already differ from the fitted circle by several pixels.
    edge = (coverage >= .20).argmax(axis=0)
    nearby = abs(edge-zero) <= px(.55)
    edge = np.where(nearby, edge, zero)
    columns = np.arange(count)
    rows = edge[None, :] + np.arange(px(.24))[:, None]
    glow = ((rendered[rows, columns]-rendered_ink)*coverage[rows, columns]).max(axis=0)
    outer = edge[None, :] + np.arange(-px(.48), 0)[:, None]
    connected = (raw[outer, columns]-raw_ink).min(axis=0) >= 25

    offsets = np.arange(-px(.20), px(.30)+1)
    check = edge[None, None, :] + offsets[:, None, None] + np.arange(px(.26))[None, :, None]
    raw_dark = (abs(raw[check, columns]-raw_ink) <= 10).all(axis=1)
    rendered_dark = (abs(rendered[check, columns]-rendered_ink) <= 9).all(axis=1)
    raw_contact = offsets[raw_dark.argmax(axis=0)]
    contact = offsets[rendered_dark.argmax(axis=0)]

    # Leave an uninterrupted collar of dark ink behind the correction.
    # The upper quantile rejects nearby bright characters even in dark sectors.
    collar = np.quantile(blocks(final)[zero+px(.27):zero+px(.55)], .92, axis=2).max(axis=0)
    clear = np.logical_and.reduce([np.roll(collar <= 68, shift) for shift in range(-2, 3)])
    safe = nearby & dark & backing & connected & clear & raw_dark.any(axis=0) & rendered_dark.any(axis=0)
    safe &= (abs(raw_contact-contact) <= 2) & (contact > 0)
    bright = safe & (glow >= 12)
    run = np.logical_and.reduce([np.roll(bright, shift) for shift in range(4)])
    confirmed = np.logical_or.reduce([np.roll(run, -shift) for shift in range(4)])
    if not confirmed.any():
        return 0

    # Taper within the measured region. Only the coverage changes, so the
    # print colours and the untouched part of the contour are preserved.
    strength = confirmed.astype(np.float32)
    strength = (np.roll(strength, 1)+2*strength+np.roll(strength, -1))*.25
    strength *= safe & (glow >= 7)
    inset = edge+contact-zero-.10
    limit = px(.85)+2
    yy, xx = np.nonzero(abs(distance-radius) <= limit)
    angle = np.arctan2(cy-yy, xx-cx)*count/(2*np.pi)-.5
    weight = np.interp(angle, columns, strength, period=count)
    keep = weight > 0
    yy, xx, angle, weight = yy[keep], xx[keep], angle[keep], weight[keep]
    # Interpolate the supported contact, never a rejected sector's estimate.
    local = np.interp(angle, columns, strength*inset, period=count)/weight
    before = alpha[yy, xx].astype(np.float32)/maximum
    coverage = np.clip(radius-local+.5-distance[yy, xx], 0, 1)
    after = before-weight*np.maximum(before-coverage, 0)
    alpha[yy, xx] = np.rint(maximum*after).astype(alpha.dtype)
    return int(np.ceil((contact[confirmed]-.10).max()))


def trim_neutral_rim_on_dark_print(image, source, dpi):
    """Follow a thin plastic arc where the raw scan shows it outside the ink."""
    circle = output_disc_circle(image, dpi)
    if circle is None or dpi < 300:
        return 0
    ppm = dpi/25.4
    px = lambda mm: max(1, round(mm*ppm))
    cx, cy, radius = circle
    sectors = 144
    width = max(12, round(2*np.pi*radius/sectors))
    theta = np.arange(sectors*width) * (2*np.pi/(sectors*width))
    depths = np.arange(-px(2.85), px(1.4)+1)
    radial = radius - depths[:, None]
    points = np.float32(np.dstack((cx + radial*np.cos(theta), cy - radial*np.sin(theta))))
    gray = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY)
    gain = 255/np.iinfo(image.dtype).max
    final = cv.remap(gray, points[:, :, 0], points[:, :, 1], cv.INTER_LINEAR)*gain
    field = np.median(final[(depths >= px(.60)) & (depths <= px(1.02))], axis=0)
    if np.quantile(field, .80) > 47:
        return 0

    from PIL import Image
    from scan_review_tiles import features, registration

    detector = cv.SIFT_create(nfeatures=6500, contrastThreshold=.015)
    rgb = cv.cvtColor(cv.convertScaleAbs(image, alpha=gain), cv.COLOR_BGRA2RGBA)
    with Image.open(source) as scan:
        artwork = features(Image.fromarray(rgb), detector)
        original = features(scan, detector)
        located = registration(artwork, original)
        if located is None:
            return 0
        affine, hull = located
        if cv.contourArea(hull) < .02*np.prod(np.array(image.shape[1::-1])/artwork[2]):
            return 0
        to_preview = lambda scale: np.float64([[1/scale[0], 0, (.5/scale[0])-.5],
                                                [0, 1/scale[1], (.5/scale[1])-.5], [0, 0, 1]])
        matrix = np.linalg.inv(to_preview(original[2])) @ np.vstack((affine, [0, 0, 1])) @ to_preview(artwork[2])
        if not .985 <= np.linalg.norm(matrix[:2, 0]) <= 1.015:
            return 0
        xy = cv.perspectiveTransform(points.reshape(1, -1, 2), matrix).reshape(points.shape)
        pixels = np.asarray(scan.convert('RGB'))
    raw = cv.remap(pixels, xy[:, :, 0], xy[:, :, 1], cv.INTER_LINEAR)
    light = cv.cvtColor(raw, cv.COLOR_RGB2GRAY).astype(np.float32)
    block_median = lambda values: np.median(values.reshape(len(values), sectors, width), axis=2)
    profiles = block_median(light)
    original_field = np.median(profiles[(depths >= px(.60)) & (depths <= px(1.02))], axis=0)
    final_field = np.median(block_median(final)[(depths >= px(.60)) & (depths <= px(1.02))], axis=0)
    matches = np.abs(original_field-final_field) <= 16
    backing = np.median(profiles[depths <= -px(2.4)], axis=0) >= 205
    if matches.mean() < .90 or backing.mean() < .80:
        return 0
    if np.quantile(np.abs(block_median(final)[depths == px(.15)]
                          -profiles[depths == px(.15)]), .90) > 22:
        return 0
    zero = int(np.flatnonzero(depths == 0)[0])
    start = np.arange(zero, zero+px(.37))
    recovery = (abs(profiles[start[:, None]+np.arange(px(.24))] - original_field) <= 13).all(axis=1)
    depth = recovery.argmax(axis=0)
    rim = np.median(profiles[zero-px(.16):zero+px(.05)+1], axis=0)
    mid = (rim >= 32) & (rim <= 180) & (abs(rim-original_field) >= 26)
    hits = mid & matches & backing & recovery.any(axis=0) & (depth >= 1)
    hits &= (original_field <= 46) | (original_field >= 200)
    # The highlight belongs to the margin only when a run of neighbouring
    # spokes sees the same transition in both the raw scan and the PNG.
    final_contact = block_median(final)[zero+depth, np.arange(sectors)]
    hits &= abs(final_contact-original_field) <= 18
    confirmed = hits & (depth >= px(.065))
    adjacent = np.roll(confirmed, 1) | np.roll(confirmed, -1)
    continuous = hits & adjacent
    alpha = image[:, :, 3]
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    distance = np.hypot(xx-cx, yy-cy)
    coarse = 0
    if continuous.sum() >= 5:
        inset = np.where(continuous, depth+.65, 0).astype(np.float32)
        padded = np.pad(inset, 2, mode='wrap')
        smooth = cv.GaussianBlur(padded[None, :], (5, 1), .67)[0, 2:-2]
        # An isolated neighbouring stroke cannot move the cut inwards.
        smooth = np.minimum(smooth, inset)
        ys, xs = np.nonzero(np.abs(distance-radius) < inset.max()+2)
        angle = np.arctan2(cy-ys, xs-cx) % (2*np.pi)
        local = np.interp(angle*sectors/(2*np.pi)-.5, np.arange(sectors), smooth, period=sectors)
        selected = local > .05
        ys, xs, local = ys[selected], xs[selected], local[selected]
        maximum = np.iinfo(alpha.dtype).max
        coverage = np.rint(np.clip(radius-local+.5-distance[ys, xs], 0, 1)*maximum).astype(alpha.dtype)
        alpha[ys, xs] = np.minimum(alpha[ys, xs], coverage)
        coarse = int(np.ceil(local.max())) if local.size else 0
    rim_refinement = refine_visible_plastic_arc(alpha, distance, circle, points, light, final, zero, ppm, sectors)
    return max(coarse, rim_refinement)


def apply_outer_inset(alpha, circle, trim):
    cx, cy, radius = circle
    yy, xx = np.ogrid[:alpha.shape[0], :alpha.shape[1]]
    distance = np.hypot(xx-cx, yy-cy)
    maximum = np.iinfo(alpha.dtype).max
    coverage = np.rint(np.clip(radius-trim+.5-distance, 0, 1)*maximum).astype(alpha.dtype)
    np.minimum(alpha, coverage, out=alpha)


def light_rim_on_black_inset(colour, ppm):
    """Find a narrow pale arc and confirm a separate, safely inset band of lettering."""
    px = lambda mm: max(1, round(mm * ppm))
    field = np.median(colour[px(.76):px(1.05)], axis=0)
    if np.quantile(field.max(axis=1), .95) > 55:
        return 0
    count = colour.shape[1]
    arc = max(1, round(4 * count / 360))
    radius = px(.64)
    lift = np.linalg.norm(np.maximum(colour[:px(.72)] - field, 0), axis=2)
    extended = np.pad(lift, ((0, 0), (radius + arc, radius + arc)), mode='wrap')
    arc_mean = cv.blur(extended, (2 * radius + 1, 1))
    jointly_bright = cv.erode((arc_mean > 6.5).astype(np.uint8),
                              np.ones((1, arc), np.uint8))
    active = np.flatnonzero(jointly_bright[:, radius + arc:radius + arc + count].any(axis=1))
    if not len(active) or active[0] > px(.10) or active[-1] >= len(lift) - 1:
        return 0
    trim = int(active[-1]) + max(2, px(.16))

    # Unwrapped letters form repeated tangential gradients with radial height.
    # A flat ring produces a radial gradient instead. Ignore isolated dust by
    # requiring several adjacent angular sectors at the same depth.
    gray = cv.cvtColor(colour, cv.COLOR_BGR2GRAY)
    soft = cv.GaussianBlur(gray, (0, 0), max(.65, .034 * ppm))
    tangential = np.abs(cv.Sobel(soft, cv.CV_32F, 1, 0, ksize=3, scale=.125))
    vertical = cv.blur(np.clip(tangential - 1.6, 0, 5), (1, px(.21)))
    groups = 72
    width = count // groups
    density = (vertical[:, :groups * width].reshape(len(vertical), groups, width) > .75).mean(axis=2)
    word_width = np.ones((1, 5), np.uint8)
    word_height = px(.40)
    # First confirm there is a readable pattern in a deeper arc. Then check
    # whether another such pattern reaches the new edge or its safety margin.
    words = cv.erode(np.pad((density > .09).astype(np.uint8), ((0, 0), (2, 2)), mode='wrap'),
                     word_width)[:, 2:-2]
    band = cv.erode(words, np.ones((word_height, 1), np.uint8))
    deep = trim + px(.65) + word_height // 2
    if not band[deep:].any() or band[:deep].any():
        return 0
    # Short sections of sharp print can sit closer than the main text arc.
    short_height = px(.30)
    width = max(3, count // 108)
    padded = np.pad((vertical > .75).astype(np.float32), ((0, 0), (width, width)), mode='wrap')
    local_density = cv.blur(padded, (width, 1))[:, width:-width]
    short_words = cv.erode(local_density, np.ones((short_height, 1), np.uint8))
    first = trim + short_height // 2 - px(.12)
    last = trim + short_height // 2 + px(.40)
    if (short_words[first:last] >= .26).any():
        return 0
    return trim


def trim_light_outer_line(image, dpi):
    """Tighten a circular cut when the light rim and the print are separable."""
    if dpi < 300:
        return 0
    circle = output_disc_circle(image, dpi)
    if circle is None:
        return 0
    cx, cy, radius = circle
    ppm = dpi / 25.4
    count = round(2 * np.pi * radius)
    angles = np.arange(count) * (2 * np.pi / count)
    depths = np.arange(round(4.5 * ppm))
    r = radius - depths[:, None]
    sampled = cv.remap(image, (cx + r * np.cos(angles)).astype(np.float32),
                       (cy - r * np.sin(angles)).astype(np.float32), cv.INTER_LINEAR)
    colour = sampled[:, :, :3].astype(np.float32) * (255 / np.iinfo(image.dtype).max)
    trim = (light_rim_on_black_inset(colour, ppm)
            or neutral_label_rim_inset(colour, ppm)
            or narrow_specular_arc_inset(colour, ppm))
    profile = None
    if not trim:
        trim, profile = residual_reflective_arc_inset(colour, ppm)
    if profile is not None:
        yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
        distance = np.hypot(xx-cx, yy-cy)
        ys,xs = np.nonzero(np.abs(distance-radius) < trim+2)
        theta = np.arctan2(cy-ys, xs-cx) % (2*np.pi)
        inset = np.interp(theta*len(profile)/(2*np.pi)-.5,
                          np.arange(len(profile)), profile, period=len(profile))
        selected = inset > .01
        ys, xs, inset = ys[selected], xs[selected], inset[selected]
        alpha = image[:,:,3]
        maximum = np.iinfo(alpha.dtype).max
        coverage = np.rint(np.clip(radius-inset+.5-distance[ys,xs],0,1)*maximum).astype(alpha.dtype)
        alpha[ys,xs] = np.minimum(alpha[ys,xs],coverage)
    elif trim:
        apply_outer_inset(image[:, :, 3], circle, trim)
    return trim



def trim_pale_arc_on_colour(image, dpi):
    """Remove a shallow highlight only where a separate saturated print field is measured."""
    circle = output_disc_circle(image, dpi)
    if circle is None or dpi < 300:
        return 0
    cx, cy, radius = circle
    ppm = dpi/25.4
    px = lambda mm: max(1, round(mm*ppm))
    sectors, width = 144, max(8, round(2*np.pi*radius/144))
    count = sectors*width
    theta = np.arange(count)*(2*np.pi/count)
    r = radius-np.arange(px(1.7))[:,None]
    sampled = cv.remap(image[:,:,:3], (cx+r*np.cos(theta)).astype(np.float32),
                       (cy-r*np.sin(theta)).astype(np.float32), cv.INTER_LINEAR)
    lab = cv.cvtColor(cv.convertScaleAbs(sampled, alpha=255/np.iinfo(image.dtype).max),
                      cv.COLOR_BGR2LAB).astype(np.float32)
    light = lab[:,:,0]
    chroma = np.linalg.norm(lab[:,:,1:]-128, axis=2)
    profile = lambda p: np.median(p.reshape(len(p),sectors,width), axis=2)
    L,C = profile(light),profile(chroma)
    lit, ink = [np.median(p[px(.48):px(.90)], axis=0) for p in (L,C)]
    y = np.arange(len(L))[:,None]
    glare = (L-lit >= 18) & (ink-C >= 11) & (ink >= 27)
    last = np.max(np.where(glare & (y >= 1) & (y <= px(.32)), y,-1), axis=0)
    # Both the pale strip and its return to the print colour must appear in
    # several neighbouring sectors. A halftone dot is not an optical rim.
    recovery = (C >= ink-7) & (L <= lit+15)
    after = np.flatnonzero([last[i] >= 1 and np.any(recovery[last[i]+1:px(.42)+1,i])
                            for i in range(sectors)])
    hits = np.zeros(sectors, bool)
    hits[after] = True
    pairs = hits & np.roll(hits,1) & np.roll(hits,2) & np.roll(hits,3) & np.roll(hits,4)
    if not pairs.any():
        return 0
    arc = np.logical_or.reduce([np.roll(pairs,-j) for j in range(5)])
    depth = np.where(arc,last+px(.11),0).astype(np.float32)
    padded = np.pad(depth,4,mode='wrap')
    depth = cv.GaussianBlur(cv.dilate(padded[None,:],np.ones((3,1),np.uint8)),
                            (7,1),1.05)[0,4:-4]
    # Protect the printed rim text. Use tangential contrast and check
    # within each sector where the proposed cut, including its taper, lands.
    tangential = np.abs(cv.Sobel(cv.GaussianBlur(light,(0,0),.7),cv.CV_32F,1,0,ksize=3,scale=.125))
    darker = cv.GaussianBlur(light, (max(23,width|1),1),0)-light
    stroke = cv.blur(np.float32((tangential>7)&(darker>15)), (max(8,width//2),px(.16)))
    protected = (y >= px(.10)) & (y <= np.repeat(depth+px(.21),width))
    if np.any((stroke>.28) & protected & np.repeat(depth>.1,width)):
        return 0
    yy,xx=np.ogrid[:image.shape[0],:image.shape[1]]
    distance=np.hypot(xx-cx,yy-cy)
    ys,xs=np.nonzero(np.abs(distance-radius)<depth.max()+2)
    theta=np.arctan2(cy-ys,xs-cx) % (2*np.pi)
    inset=np.interp(theta*sectors/(2*np.pi)-.5,np.arange(sectors),depth,period=sectors)
    selected=inset>.01
    ys,xs,inset=ys[selected],xs[selected],inset[selected]
    alpha=image[:,:,3]
    maximum=np.iinfo(alpha.dtype).max
    coverage=np.rint(np.clip(radius-inset+.5-distance[ys,xs],0,1)*maximum).astype(alpha.dtype)
    alpha[ys,xs]=np.minimum(alpha[ys,xs],coverage)
    return int(np.ceil(depth.max()))


def narrow_specular_arc_inset(samples, ppm):
    """Measure a shallow continuous reflection against a darker label."""
    px = lambda mm: max(1, round(mm*ppm))
    sectors = 72
    columns = samples.shape[1]//sectors*sectors
    gray = cv.cvtColor(samples[:, :columns], cv.COLOR_BGR2GRAY)
    profile = np.median(gray.reshape(len(gray), sectors, -1), axis=2)
    field = np.median(profile[px(.50):px(.93)], axis=0)
    bright = ((profile > 170) & (profile-field >= 33) & (field >= 50) & (field <= 150))
    depths = np.arange(len(profile))[:, None]
    first = np.min(np.where(bright, depths, len(profile)), axis=0)
    last = np.max(np.where(bright, depths, -1), axis=0)
    hits = (first <= px(.30)) & (last >= px(.13)) & (last <= px(.60))
    sustained = np.logical_and.reduce([np.roll(hits, shift) for shift in range(8)])
    if not sustained.any():
        return 0
    arc = np.logical_or.reduce([np.roll(sustained, -shift) for shift in range(8)])
    inset = last[arc].max()+px(.09)
    # A circular inset also touches sectors without glare. Check there for
    # repeated dark strokes close to the proposed cut before moving the mask.
    length = max(31, gray.shape[1]//64 | 1)
    local = cv.GaussianBlur(gray, (length, 1), 0)
    ink = np.float32((local-gray > 22) | ((local < 50) & (gray-local > 13)))
    run = cv.blur(ink, (max(12, gray.shape[1]//144), px(.18)))
    limit = min(len(run), inset+px(.16))
    unlit = np.repeat(~arc, gray.shape[1]//len(arc))
    if np.any(run[px(.11):limit, unlit] > .53):
        return 0
    return int(inset)


def residual_reflective_arc_inset(samples, ppm):
    """Measure coloured glare on black ink or a dark groove on a grey label."""
    px = lambda mm: max(1, round(mm*ppm))
    sectors = 72
    samples = samples[:, :samples.shape[1]//sectors*sectors]
    gray = cv.cvtColor(samples, cv.COLOR_BGR2GRAY)
    profiles = np.median(gray.reshape(len(gray),sectors,-1),axis=2)
    warm = np.median((samples[:,:,2]-samples[:,:,0]).reshape(len(gray),sectors,-1),axis=2)
    field = np.median(profiles[px(.76):px(1.05)],axis=0)
    warm_field = np.median(warm[px(.50):px(.90)],axis=0)
    depth = np.arange(len(gray))[:,None]
    black = np.quantile(field,.85) < 52
    if black:
        ring = (profiles < 70) & (warm-warm_field > 8)
        maximum = px(.46)
        begins = px(.15)
    elif 145 <= np.median(field) <= 194 and np.ptp(np.quantile(field,(.1,.9))) < 14:
        # The grey field has uniform tone. The irregular groove may have a
        # pale highlight on its inside, so track both sides of the contrast.
        ring = abs(profiles-field) >= 7
        maximum = px(.80)
        begins = px(.30)
    else:
        return 0, None
    first = np.min(np.where(ring,depth,len(gray)),axis=0)
    last = np.max(np.where(ring,depth,-1),axis=0)
    hits = (first <= begins) & (last >= px(.15)) & (last <= maximum)
    sustained = np.logical_and.reduce([np.roll(hits,j) for j in range(8)])
    if not sustained.any():
        return 0, None
    arc = np.logical_or.reduce([np.roll(sustained,-j) for j in range(8)])
    inset = int(last[arc].max())+px(.08)
    if not black and np.count_nonzero(arc & (last >= px(.55))) < 8:
        return 0, None
    # Reject nearby letter-shaped detail outside the glare arc.
    local = cv.GaussianBlur(gray,(max(31,gray.shape[1]//65 | 1),1),0)
    ink = np.float32((local-gray > 24) | ((local < 50) & (gray-local > 15)))
    strokes = cv.blur(ink,(max(12,gray.shape[1]//150),px(.16)))
    protected = strokes[px(.12):inset+px(.12)] > .52
    arc_columns = np.repeat(arc, gray.shape[1]//sectors)
    if np.any(protected[:, arc_columns]):
        return 0, None
    if np.any(protected[:, ~arc_columns]):
        if not black:
            return 0, None
        # The opposite edge has print close to the cut. Follow only the
        # confirmed arc, with a smooth transition into the existing circle.
        inset_by_sector = np.where(arc, inset, 0).astype(np.float32)
        padded = np.pad(inset_by_sector, 3, mode='wrap')
        return inset, cv.GaussianBlur(padded[None,:],(7,1),1.25)[0,3:-3]
    return inset, None


def neutral_label_rim_inset(samples, ppm):
    """Separate an optical rim from a continuous mid-grey printed field."""
    px = lambda mm: max(1, round(mm*ppm))
    gray = cv.cvtColor(samples, cv.COLOR_BGR2GRAY)
    field = np.median(samples[px(1.05):px(1.50)], axis=0)
    center = np.median(field, axis=0)
    if (not 75 <= center.mean() <= 185 or np.ptp(center) > 11 or
            np.quantile(np.linalg.norm(field-center, axis=1), .9) > 9):
        return 0
    delta = np.linalg.norm(samples-field, axis=2)
    positions = np.arange(len(delta))
    windows = np.lib.stride_tricks.sliding_window_view(delta <= 10, px(.24), axis=0)
    enters = (windows.mean(axis=2) >= .9)
    depths = np.argmax(enters, axis=0)
    support = enters.any(axis=0) & (depths >= px(.17)) & (depths <= px(1.02))
    if min(sector.mean() for sector in np.array_split(support, 8)) < .55:
        return 0
    inset = int(np.ceil(np.quantile(depths[support], .97))) + px(.08)
    if inset > px(1.08):
        return 0
    # Ink introduces tangential detail rather than a smooth radial stripe.
    # An interrupted or patterned band cannot move the cut inwards.
    softened = cv.GaussianBlur(gray, (0, 0), max(.65, .025*ppm))
    tangent = np.abs(cv.Sobel(softened, cv.CV_32F, 1, 0, scale=.125))
    angular = cv.blur(np.float32(tangent > 6), (max(12, samples.shape[1]//120), 1))
    if np.quantile(angular[(positions >= px(.13)) & (positions <= inset+px(.2))], .98) > .4:
        return 0
    return inset


def trim_dark_outer_line(image, dpi):
    """Inset a circular mask when a dark line survives in nearly opaque pixels."""
    circle = output_disc_circle(image, dpi)
    if circle is None:
        return 0
    cx, cy, radius = circle
    maximum = np.iinfo(image.dtype).max
    ppm = dpi / 25.4
    angles = np.arange(3600)*np.pi/1800
    depths = np.arange(max(12, round(.84*ppm)))
    r = radius-depths[:, None]
    sampled = cv.remap(image, (cx+r*np.cos(angles)).astype(np.float32),
                       (cy-r*np.sin(angles)).astype(np.float32), cv.INTER_LINEAR)
    values = np.median(sampled.reshape(len(depths), 72, 50, 4), axis=2) * (255/maximum)
    tone = np.median(values[:, :, :3], axis=2)
    inner = np.median(tone[round(.30*ppm):round(.55*ppm)], axis=0)
    limit = max(1, round(.085*ppm))
    near = min(len(depths), limit+2)
    dark = (values[:near, :, 3] > 235) & (inner >= 170) & (inner-tone[:near] > 10)
    continuing = np.logical_and.reduce([np.roll(dark, i, axis=1) for i in range(5)])
    depths_with_line = np.flatnonzero(continuing.any(axis=1))
    if len(depths_with_line) and depths_with_line[-1] < limit:
        trim = int(depths_with_line[-1])+1
    else:
        trim = reflective_rim_inset(tone, values[:, :, 3], ppm)
        if trim:
            # The metallic band may recover in luminance before the warm fringe ends.
            # Only follow it when it continues around the same circular rim.
            stop = min(len(values), trim + round(.28 * ppm))
            warm = values[:, :, 2] - values[:, :, 0]
            field = np.median(warm[round(.72 * ppm):], axis=0)
            fringe = (warm[trim:stop] - field > 10) & (values[trim:stop, :, 3] > 235)
            continuous = np.logical_and.reduce([np.roll(fringe, i, axis=1) for i in range(10)])
            remains = np.flatnonzero(continuous.any(axis=1))
            if remains.size and remains[0] == 0 and remains[-1] < stop-trim-1:
                trim += int(remains[-1])+1
    if trim:
        apply_outer_inset(image[:, :, 3], circle, trim)
    return trim


def dark_print_on_light_backing(scan, dpi, *, hole_audit=None):
    """Cut where a dark printed face meets the rim on a light backing."""
    ppm = dpi / 25.4
    height, width = scan.shape[:2]
    if not 121 <= min(height, width)/ppm <= max(height, width)/ppm <= 145:
        return None
    scale = 700 / max(height, width)
    gray = cv.cvtColor(scan, cv.COLOR_BGR2GRAY)
    gain = 255 / np.iinfo(scan.dtype).max
    small = np.rint(cv.resize(gray, None, fx=scale, fy=scale,
                              interpolation=cv.INTER_AREA)*gain).astype(np.uint8)
    candidates = cv.HoughCircles(cv.GaussianBlur(small, (7, 7), 1.5),
                                cv.HOUGH_GRADIENT, 1, 80, param1=75, param2=35,
                                minRadius=round(58.5*ppm*scale), maxRadius=round(61.5*ppm*scale))
    if candidates is None:
        return None
    hint = candidates[0, 0]/scale
    hole = native_hole_wall(scan, np.r_[hint[:2], 7.5*ppm], dpi)
    if hole is None:
        return None
    angles = np.arange(1440) * (2*np.pi/1440)
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    step = max(1, round(ppm/24))
    radius = np.arange(round(55*ppm), round(63*ppm), step)
    probe = hole[:2] + radius[:, None, None]*unit
    values = cv.remap(gray, probe[...,0].astype(np.float32), probe[...,1].astype(np.float32),
                      cv.INTER_LINEAR).astype(np.float32)*gain
    profiles = np.median(values.reshape(len(radius), 360, 4), axis=2)
    spokes = unit[::4]
    px = lambda mm: max(1, round(mm*ppm/step))
    backing = profiles[(radius >= 60.8*ppm), :]
    light = (backing > 209).mean(axis=0) >= .64
    if sum(s.mean() >= .65 for s in np.array_split(light, 8)) < 7:
        return None
    indices = np.flatnonzero((radius >= 56.8*ppm) & (radius <= 59.3*ppm))
    blur = cv.GaussianBlur(profiles, (1, 0), .9)
    gradient = np.gradient(blur, axis=0)[indices]
    inside = np.stack([np.median(profiles[i-px(.52):i-px(.24)],axis=0) for i in indices])
    after = np.stack([np.median(profiles[i+px(.15):i+px(.45)],axis=0) for i in indices])
    rising = (inside < 62) & (after - inside >= 33) & (gradient >= 5)
    peak = np.argmax(np.where(rising, gradient, -1), axis=0)
    rays = np.arange(len(spokes))
    okay = rising[peak, rays]
    if min(s.mean() for s in np.array_split(okay, 8)) < .64:
        return None
    edges = hole[:2] + radius[indices[peak], None]*spokes
    fitted = fit_label_circle(edges[okay], hole[:2], 58.2*ppm)
    residual = np.linalg.norm(edges - fitted[:2], axis=1)-fitted[2]
    consistent = okay & (abs(residual) < .20*ppm)
    if min(s.mean() for s in np.array_split(consistent, 8)) < .64:
        return None
    if not 57 <= fitted[2]/ppm <= 59.3 or np.linalg.norm(fitted[:2]-hole[:2]) > .65*ppm:
        return None
    # Stay just inside the transition, on the printed side of the rim.
    fitted[2] += min(0., np.quantile(residual[consistent], .05)) - .13*ppm
    cx, cy, r = fitted
    x, y = np.floor(fitted[:2]-r-2).astype(int)
    end_x, end_y = np.ceil(fitted[:2]+r+2).astype(int)
    if min(x, y, width-end_x, height-end_y) < 0:
        return None
    image = cv.cvtColor(scan[y:end_y, x:end_x], cv.COLOR_BGR2BGRA)
    alpha = image[:,:,3]
    apply_outer_inset(alpha, (cx-x,cy-y,r), 0)
    shift = 4
    center = tuple(np.rint((hole[:2]-(x,y))*(1<<shift)).astype(int))
    mask = np.full(image.shape[:2], 255, np.uint8)
    cv.circle(mask, center, round(hole[2]*(1<<shift)), 0, -1, cv.LINE_AA, shift=shift)
    if hole_audit is not None:
        hole_audit.update(status='measured', diameter_mm=float(2*hole[2]/ppm))
    np.minimum(alpha, (mask.astype(np.uint32)*np.iinfo(scan.dtype).max//255).astype(scan.dtype), out=alpha)
    return image


def crop_disc(scan, dpi, *, hole_audit=None):
    height, width = scan.shape[:2]
    maximum = np.iinfo(scan.dtype).max
    # Keep the detection scale stable when empty scanner margins were cropped.
    # Extend only a light, uniform backing so radial probes can read past it.
    top_pad = bottom_pad = left_pad = right_pad = 0
    target_height = round(297 * dpi / 25.4)
    if height < .75 * target_height:
        sides = np.concatenate((scan[0], scan[-1], scan[:, 0], scan[:, -1]))
        backing = np.median(sides, axis=0)
        if backing.min() > .92 * maximum and np.quantile(abs(sides - backing), .95) < .04 * maximum:
            vertical = target_height - height
            horizontal = max(0, round(216 * dpi / 25.4) - width)
            top_pad, left_pad = vertical // 2, horizontal // 2
            bottom_pad, right_pad = vertical - top_pad, horizontal - left_pad
            scan = cv.copyMakeBorder(
                scan, top_pad, bottom_pad, left_pad, right_pad,
                cv.BORDER_CONSTANT, value=tuple(map(float, backing)),
            )
            height, width = scan.shape[:2]
    scale = 1080 / height
    preview = cv.resize(scan, (round(width * scale), 1080), interpolation=cv.INTER_AREA)
    preview = np.rint(preview.astype(np.float32) * (255/maximum)).astype(np.uint8)
    gray = cv.cvtColor(preview, cv.COLOR_BGR2GRAY)
    circles = cv.HoughCircles(
        cv.GaussianBlur(gray, (7, 7), 2), cv.HOUGH_GRADIENT,
        1, 80, param1=65, param2=45, minRadius=round(min(gray.shape) * .19),
        maxRadius=round(min(gray.shape) * .44),
    )
    if circles is None:
        raise ValueError("Geen duidelijke ronde cd gevonden")
    cx, cy, radius = circles[0, 0]

    # Sample the transition along each ray. Requiring several purple pixels
    # in succession keeps isolated colored print from defining the cut.
    angles = np.arange(1440) * (2 * np.pi / 1440)
    distances = radius * np.linspace(.90, 1.12, 180)
    sample_x = (cx + np.cos(angles[:, None]) * distances).astype(np.float32)
    sample_y = (cy + np.sin(angles[:, None]) * distances).astype(np.float32)
    colors = cv.remap(preview, sample_x, sample_y, cv.INTER_LINEAR)
    blue, green, red = np.moveaxis(colors.astype(np.int16), 2, 0)
    purple = (red - green > 2) & (blue - red > 8)
    white_background = np.median(np.min(colors[:, -16:], axis=2)) > 235
    if white_background:
        paper = np.median(colors[:, -16:], axis=(0, 1))
        background = np.max(np.abs(colors.astype(np.float32) - paper), axis=2) < 23
    else:
        background = purple
    runs = np.lib.stride_tricks.sliding_window_view(background, 5, axis=1)
    sustained = runs.all(axis=2)
    found = sustained.any(axis=1)
    if found.mean() < .90:
        raise ValueError("Buitenrand onvoldoende zichtbaar")
    background_start = np.argmax(sustained, axis=1)
    if white_background:
        # Search inward from the exposed backing. Light label artwork can
        # match the paper color, so the first white sample is not an edge.
        dark_run = np.lib.stride_tricks.sliding_window_view(~background, 5, axis=1).all(axis=2)
        last_dark = np.max(np.where(dark_run, np.arange(dark_run.shape[1]), -1), axis=1)
        valid = (last_dark >= 0) & (last_dark + 15 < len(distances))
        if valid.mean() < .90:
            raise ValueError("Overgang naar de witte achtergrond onvoldoende zichtbaar")
        intensity = colors.astype(np.float32).mean(axis=2)
        gradient = np.gradient(intensity, axis=1)
        offsets = np.arange(len(distances))[None, :] - (last_dark + 5)[:,None]
        near_paper = (offsets >= -9) & (offsets <= 5)
        edge_samples = np.argmax(np.where(near_paper, gradient, -np.inf), axis=1)

        # The printed surface and its reflective plastic rim leave a second
        # transition, just inside the physical disc boundary.
        offsets = distances[None, :] - distances[edge_samples,None]
        baseline = np.nanmedian(np.where((offsets > -14) & (offsets < -9), intensity, np.nan), axis=1)
        baseline = np.median(
            np.lib.stride_tricks.sliding_window_view(np.pad(baseline, 18, mode="wrap"), 37),
            axis=1,
        )
        rim = (np.abs(intensity - baseline[:,None]) > 17) & (offsets > -10) & (offsets < 0)
        stable = np.lib.stride_tricks.sliding_window_view(rim, 5, axis=1).all(axis=2)
        has_rim = stable.any(axis=1)
        edge_samples = np.argmax(stable, axis=1)
        valid &= has_rim
    else:
        # Locate the bright label just inside the unprinted purple rim.
        offsets = np.arange(len(distances))[None, :] - background_start[:, None]
        bright = (green > 205) & (offsets <= 0) & (offsets >= -24)
        edge_samples = np.max(np.where(bright, np.arange(len(distances)), -1), axis=1)
        valid = found & (edge_samples >= 0)
        if valid.mean() < .90:
            raise ValueError("Lichte labelrand onvoldoende zichtbaar")
    if valid.mean() < .55:
        raise ValueError("Bedrukte buitenrand onvoldoende zichtbaar")
    directions = np.column_stack((np.cos(angles),np.sin(angles)))
    seed = np.array([cx,cy])
    observed = seed+directions[valid]*distances[edge_samples[valid],None]
    label = fit_label_circle(observed, seed, radius)
    if white_background:
        label = align_to_printed_text(scan, label, observed, scale)
    label_x, label_y, label_radius = label
    inset = trim_reflective_ring(scan, label, scale) if white_background else 0
    legacy_cut = np.array([label_x, label_y, label_radius-.15-inset])
    printed = printed_rim_circle(scan, legacy_cut / scale, dpi) if white_background else None
    lettering_radius = rim_lettering_radius(scan, legacy_cut/scale, dpi) if white_background and printed is None else None
    if lettering_radius is not None:
        legacy_cut[2] = lettering_radius*scale
    if printed is None:
        outline = (legacy_cut[:2] + directions * legacy_cut[2]) / scale
    else:
        outline = printed[:2] + directions * printed[2]

    # The physical hole must not share the label center or its fit.
    hole = fit_center_hole(gray, seed, radius, dpi*scale, directions) / scale
    wall = native_hole_wall(scan, hole, dpi)
    if wall is not None:
        hole = wall
    hole, audit = recover_spindle_wall(scan, hole, seed / scale, dpi)
    if hole_audit is not None:
        hole_audit.update(audit or {'status': 'measured'})
        hole_audit['diameter_mm'] = float(2*hole[2]*25.4/dpi)

    x, y, w, h = cv.boundingRect(outline.astype(np.float32))
    padding = 2
    if min(x-left_pad, y-top_pad, width-right_pad-x-w, height-bottom_pad-y-h) < padding:
        raise ValueError("Cd raakt de rand van de scan")
    x, y = x-padding, y-padding
    w, h = w+2*padding, h+2*padding
    result = cv.cvtColor(scan[y:y+h, x:x+w], cv.COLOR_BGR2BGRA)
    alpha = np.zeros((h, w), np.uint8)
    polygon = np.rint((outline - (x, y)) * 16).astype(np.int32)
    cv.fillPoly(alpha, [polygon], 255, cv.LINE_AA, shift=4)
    # Remove residual purple color spill from mixed pixels at the outer edge.
    # Preserve their luminance and leave the center and printed label alone.
    if white_background:
        if printed is None and lettering_radius is None:
            center = legacy_cut[:2] / scale - (x,y)
            clean_thin_rim(result,alpha,center,legacy_cut[2] / scale,dpi)
    else:
        edge_distance = cv.distanceTransform(alpha, cv.DIST_L2, 5)
        colors = result[:, :, :3].astype(np.float32) * (255/maximum)
        b, g, r = np.moveaxis(colors, 2, 0)
        fringe = (edge_distance <= 2 / scale) & (alpha > 0) & (r - g > 2) & (b - r > 8)
        neutral = cv.cvtColor(result, cv.COLOR_BGRA2GRAY)
        result[fringe, :3] = neutral[fringe, None]

    hole_center = tuple(np.rint((hole[:2]-(x,y))*16).astype(int))
    cv.circle(alpha, hole_center, round(hole[2]*16), 0, -1, cv.LINE_AA, shift=4)
    result[:, :, 3] = (alpha.astype(np.uint32)*maximum//255).astype(scan.dtype)
    contours, _ = cv.findContours((alpha >= 128).astype(np.uint8), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    edges = [np.rint((contour+(x,y))*scale).astype(np.int32) for contour in contours]
    cv.polylines(preview, edges, True, (65,220,35), 1, cv.LINE_AA)
    return result, preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uitvoer", required=True, type=Path)
    parser.add_argument("--dpi", type=float, help="Overschrijf de dpi uit de TIFF")
    parser.add_argument("scans", nargs="+", type=Path)
    args = parser.parse_args()
    if args.dpi is not None and (not np.isfinite(args.dpi) or args.dpi <= 0):
        parser.error("--dpi moet positief zijn")
    args.uitvoer.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in args.scans:
        try:
            scan = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if scan is None or scan.ndim != 3 or scan.shape[2] != 3 or scan.dtype not in (np.uint8,np.uint16):
                raise ValueError("Een RGB-scan van 8 of 16 bits per kanaal is vereist")
            result, preview = crop_disc(scan,args.dpi if args.dpi is not None else read_dpi(path))
            output = args.uitvoer / f"{path.stem}-uitsnede.png"
            if not cv.imwrite(str(output), result):
                raise ValueError("PNG kon niet worden opgeslagen")
            if not cv.imwrite(str(args.uitvoer / f"{path.stem}-controle.png"), preview):
                raise ValueError("Controlebeeld kon niet worden opgeslagen")
            print(output)
        except (ValueError, cv.error) as error:
            failed = True
            print(f"{path.name}: {error}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
