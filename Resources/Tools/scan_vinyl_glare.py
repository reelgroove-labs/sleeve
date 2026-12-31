"""Reduce broad, source-confirmed glare without resampling the vinyl texture."""
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np
from PIL import Image

from scan_rim import radial_sample


def _smooth(polar, radial_sigma=3., angular_sigma=4.):
    """Low-pass only the polar measurements. Wrap at the angular seam."""
    pad = 24
    wrap = ((pad, pad), (0, 0), (0, 0))
    padded = np.pad(polar, wrap, mode='wrap')
    return cv.GaussianBlur(padded, (0, 0), radial_sigma, sigmaY=angular_sigma)[pad:-pad]


def _apply_offset(image, amount, distances, pm, minimum, maximum, protect_shadows=False, relative=False):
    """Interpolate only the illumination estimate, keeping the image geometry."""
    height, width = image.shape[:2]
    cx, cy = (width-1)/2, (height-1)/2
    polar = np.concatenate((amount, amount[:1]), axis=0).astype(np.float32)
    xx = np.arange(width, dtype=np.float32)[None, :] - cx
    changed = 0
    for top in range(0, height, 96):
        tile = image[top:top+96]
        yy = np.arange(top, top+len(tile), dtype=np.float32)[:, None] - cy
        radius = np.hypot(xx, yy)/pm
        theta = np.rad2deg(np.arctan2(yy, xx)) % 360
        depth = (radius-distances[0])*((len(distances)-1)/(distances[-1]-distances[0]))
        local = cv.remap(polar, depth.astype(np.float32), theta.astype(np.float32),
                         cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
        if relative:
            # The same gain in all three channels keeps their color ratios.
            local = local*tile[:, :, :3]
        subtract = np.rint(local).astype(np.uint8)
        protected = (tile[:, :, 3] != 255) | (radius <= minimum) | (radius >= maximum)
        subtract[protected] = 0
        available = tile[:, :, :3]
        if protect_shadows:
            # Leave tonal room in the darkest individual grooves.
            available = (available.astype(np.uint16)*2//3).astype(np.uint8)
        subtract = np.minimum(subtract, available)
        changed += int(np.count_nonzero(subtract.any(axis=2)))
        tile[:, :, :3] -= subtract
    return changed


def _shared_illumination(first, second):
    """Find only broad angular variations reproduced on both sides."""
    def profile(samples):
        bands = np.fft.rfft(samples.mean(axis=2), axis=0)
        # Keep the broad lobes. Grooves, dirt and small printing cannot
        # contribute angular detail to this estimate.
        bands[0] = 0
        bands[5:8] *= np.array([.75, .4, .15])[:, None]
        bands[8:] = 0
        return np.fft.irfft(bands, n=samples.shape[0], axis=0).astype(np.float32)

    fields = [profile(samples) for samples in (first, second)]
    inner = slice(int(first.shape[1]*.2), int(first.shape[1]*.85))
    signatures = [field[:, inner].mean(axis=1) for field in fields]
    if min(np.ptp(signature) for signature in signatures) < 14.:
        return None
    agreement = float(np.corrcoef(signatures)[0, 1])
    if not np.isfinite(agreement) or agreement < .90:
        return None

    shared = (fields[0]+fields[1])*.5
    norm = np.linalg.norm(fields[0], axis=0)*np.linalg.norm(fields[1], axis=0)
    correlation = np.sum(fields[0]*fields[1], axis=0)/np.maximum(norm, 1.)
    radial_support = np.clip((correlation-.60)/.30, 0., 1.)
    # Keep the radius-dependent tone of the vinyl. The shared angular
    # envelope alone supplies the estimate of the raised illumination.
    raised = shared - np.quantile(shared, .30, axis=0)[None, :]
    support = np.clip((raised-2.)/7., 0., 1.)
    offsets = []
    for field in fields:
        # Refine the amount for each side while staying inside the shared lobe.
        local = np.maximum(raised + .65*(field-shared) - 1., 0.) * support
        local *= radial_support[None, :]
        offsets.append(_smooth(np.repeat(local[:, :, None], 3, axis=2), radial_sigma=1.1))
    return offsets, agreement


def _dark_reflection(first, second, reconstruct):
    """Estimate a coherent reflection and the original black tone below it."""
    baseline = [np.quantile(side, .45, axis=0).astype(np.float32) for side in (first, second)]
    excess = [side - level for side,level in zip((first, second), baseline)]
    middle = slice(first.shape[1]//4, first.shape[1]*9//10)
    curves = [side[:, middle].mean(axis=(1, 2)) for side in excess]
    agreement = float(np.corrcoef(curves)[0, 1])
    peaks = [curve.argmax() for curve in curves]
    if not np.isfinite(agreement) or agreement < .60 or min(np.ptp(curve) for curve in curves) < 1.6:
        return None
    if abs((peaks[0]-peaks[1]+180)%360-180) > 12:
        return None

    common = ((excess[0]+excess[1])*.5).mean(axis=2)
    peak = int(np.mean(curves, axis=0).argmax())
    angle_distance = np.abs((np.arange(len(curves[0]))-peak+180)%360-180)
    localized = np.clip((37.-angle_distance)/15., 0., 1.)
    if reconstruct:
        # Estimate the tone from dark portions of the same rings. Only
        # the smooth colour is reconstructed; the native grooves stay.
        donors = (angle_distance >= 42) & (angle_distance <= 125)
        reference = [np.quantile(side[donors], .37, axis=0).astype(np.float32)
                     for side in (first, second)]
        blend = np.clip((common-.14)/.82, 0., 1.) * localized[:, None]
    else:
        reference = baseline
        blend = np.clip((common-.38)/1.3, 0., 1.) * localized[:, None]

    amounts = []
    for side,target in zip((first, second), reference):
        delta = np.clip(side-target, 0., 13.)
        amounts.append(_smooth(delta*blend[:, :, None], radial_sigma=1.5, angular_sigma=1.8))
    return amounts, agreement


def _colored_reflection(first, second, refine):
    """Measure common bright patches and express the correction as a neutral gain."""
    weight = np.array([.114,.587,.299],dtype=np.float32)
    colors = [np.median(side,axis=(0,1)) for side in (first,second)]
    chroma = [color/color.sum() for color in colors]
    if np.max(np.abs(chroma[0]-chroma[1])) > .055:
        return None

    levels = [side @ weight for side in (first,second)]
    excess = [level-np.quantile(level,.40,axis=0)[None,:] for level in levels]
    middle = slice(levels[0].shape[1]//4,levels[0].shape[1]*9//10)
    curves = [side[:,middle].mean(axis=1) for side in excess]
    if min(np.ptp(curve) for curve in curves) < 2.5:
        return None
    agreement = float(np.corrcoef(curves)[0,1])
    if not np.isfinite(agreement) or agreement < .55:
        return None

    fields = []
    for index,(light,delta) in enumerate(zip(levels,excess)):
        # A small angular tolerance accounts for slightly shifted reflections.
        peer = np.maximum.reduce([np.roll(excess[1-index],steps,axis=0) for steps in (-6,0,6)])
        support = np.clip((peer-.35)/1.5,0.,1.)
        reduction = np.maximum(delta-(.30 if index in refine else .60),0.)*support
        fraction = np.clip(reduction/np.maximum(light,1.),0.,.16)
        fields.append(_smooth(np.repeat(fraction[:,:,None],3,axis=2),radial_sigma=1.6,angular_sigma=2.3))
    return fields,agreement


def _shared_samples(image, dpi, distances, dark=False, colored=False):
    height, width = image.shape[:2]
    theta = np.deg2rad(np.arange(360))[:, None]
    radii = distances[None, :] * (dpi/25.4)
    x = (width-1)/2 + np.cos(theta)*radii
    y = (height-1)/2 + np.sin(theta)*radii
    samples, valid = radial_sample(image, x, y, np.eye(2, 3))
    if not valid.all() or samples[:, :, 3].min() < 250:
        return None
    tone = _smooth(samples[:, :, :3], radial_sigma=1.1, angular_sigma=2.2 if dark or colored else 4.)
    median = np.median(tone, axis=(0, 1))
    if colored:
        if np.ptp(median) < 10. or np.median(median) < 14.:
            return None
    elif dark:
        if np.ptp(median) > 12 or not 6. <= np.median(median) <= 48.:
            return None
    elif np.ptp(median) > 24 or np.median(median) < 85:
        return None
    return tone


def _dark_residual(original, corrected):
    """Find a remaining low-frequency reflection in the already corrected area."""
    removed = (original-corrected).mean(axis=2)
    profile = removed.mean(axis=1)
    peak = int(profile.argmax())
    distance = np.abs((np.arange(len(profile))-peak+180)%360-180)
    donors = (distance >= 42) & (distance <= 125)
    reference = np.quantile(corrected[donors], .35, axis=0).astype(np.float32)
    excess = corrected-reference
    in_previous_reflection = np.clip((removed-.18)/.55,0.,1.)
    # Preserve the surrounding dark tone. Existing groove detail comes from
    # the export, while only the smooth positive residue gets another pass.
    amount = np.clip((excess-.04)*1.5,0.,2.) * in_previous_reflection[:, :, None]
    return _smooth(amount,radial_sigma=1.25,angular_sigma=1.0)


def _clear_residual(original, corrected):
    """Reduce leftover glare within the dominant confirmed reflection."""
    brightness = corrected.mean(axis=2)
    removed = original.mean(axis=2)-brightness
    peak = int(removed.mean(axis=1).argmax())
    distance = np.abs((np.arange(len(removed))-peak+180)%360-180)
    donors = (distance >= 55) & (distance <= 105)
    reference = np.quantile(brightness[donors],.44,axis=0)
    in_previous_reflection = np.clip((removed-2.)/8.,0.,1.)
    in_peak = np.clip((51.-distance)/19.,0.,1.)[:,None]
    offset = np.clip((brightness-reference-2.)*.80,0.,9.) * in_previous_reflection * in_peak
    return _smooth(np.repeat(offset[:,:,None],3,axis=2),radial_sigma=1.4,angular_sigma=2.6)


def _clear_inner_residual(original, corrected, radii):
    """Reconstruct the tone of a bright arc within the measured inner grooves."""
    brightness = corrected.mean(axis=2)
    removed = original.mean(axis=2)-brightness
    peak = int(removed.mean(axis=1).argmax())
    distance = np.abs((np.arange(len(removed))-peak+180)%360-180)
    donors = (distance >= 55) & (distance <= 105)
    reference = np.quantile(brightness[donors],.44,axis=0)
    profile = np.median(brightness[distance<=18],axis=0)-reference
    inner = (radii-radii[0])/(radii[-1]-radii[0])
    center = int(np.argmax(np.where((inner>=.08)&(inner<=.45),profile,-np.inf)))
    if profile[center] < 9.:
        return None

    # Match the drop into the inner grooves before borrowing their tone.
    # A small offset of the physical ring must not be interpreted as glare.
    section = np.flatnonzero(np.abs(radii-radii[center])<=4.2)
    reference_slope = np.gradient(reference,radii)[section]
    reference_edge = radii[section[np.argmin(reference_slope)]]
    slope = np.gradient(brightness,radii,axis=1)[:,section]
    edges = radii[section[np.argmin(slope,axis=1)]]
    shift = edges-reference_edge
    measured_edge = (slope.min(axis=1)<-5.) & (np.abs(shift)<=1.4)
    target = np.stack([np.interp(radii-offset,radii,reference) for offset in np.clip(shift,-1.4,1.4)])

    # Keep one connected band around the measured residual. Taper gently
    # before the tone rejoins the adjacent grooves.
    boundaries = np.flatnonzero(profile<=4.)
    left = boundaries[boundaries<center]
    right = boundaries[boundaries>center]
    if not len(left) or not len(right):
        return None
    start,end = radii[[left[-1],right[0]]]
    radial = np.clip(np.minimum(radii-start,end-radii)/1.8,0.,1.)
    angular = np.clip((51.-distance)/19.,0.,1.)*measured_edge
    offset = np.clip((brightness-target-1.)*.95,0.,36.) * angular[:,None] * radial[None,:]
    return _smooth(np.repeat(offset[:,:,None],3,axis=2),radial_sigma=.85,angular_sigma=3.)


def correct_shared_exports(paths, dpis, label_radii=(), dark_mode=None, refine=(), refine_inner=(), colored=False):
    """Optional correction for two sides with matching broad illumination."""
    paths = [Path(path) for path in paths]
    if len(paths) != 2 or paths[0].parent != paths[1].parent or not all(dpis):
        return []
    images = [cv.imread(str(path), cv.IMREAD_UNCHANGED) for path in paths]
    if any(image is None or image.ndim != 3 or image.shape[2] != 4 for image in images):
        return []
    rims = [(min(image.shape[:2])-1)*.5*25.4/dpi for image, dpi in zip(images, dpis)]
    if min(rims) < 110. or abs(rims[0]-rims[1]) > 1.:
        return []
    minimum = 58.
    if len(label_radii)==2 and all(.24*rim <= label <= .43*rim
                                  for label,rim in zip(label_radii,rims)):
        minimum = max(53., max(label_radii)+2.)
    # Measure near the rim where there is still a fully opaque source annulus.
    # The falloff at the rim is real and should not inherit the stronger
    # correction from the grooves just inside it.
    for rim_guard in (.65, 1.3, 3.):
        count = round((min(rims)-rim_guard-minimum)*1.5)
        measured = [np.linspace(minimum, rim-rim_guard, count) for rim in rims]
        samples = [_shared_samples(image, dpi, radii, dark=dark_mode is not None,colored=colored)
                   for image, dpi, radii in zip(images, dpis, measured)]
        if all(sample is not None for sample in samples):
            break
    else:
        return []
    if colored:
        estimate = _colored_reflection(*samples,refine=refine)
    elif dark_mode is None:
        estimate = _shared_illumination(*samples)
    else:
        estimate = _dark_reflection(*samples,reconstruct=dark_mode=='reconstruct')
    if estimate is None:
        return []
    fields, agreement = estimate
    stats = []
    for index,(image, dpi, rim, radii, field) in enumerate(zip(images, dpis, rims, measured, fields)):
        step = radii[1]-radii[0]
        measured_radii = radii
        radii = np.r_[measured_radii, measured_radii[-1] + step*np.arange(1, 5)]
        amount = np.pad(field, ((0, 0), (0, 4), (0, 0)), mode='edge')
        inner = np.clip((radii-minimum)/5., 0., 1.)
        edge = np.clip((rim-.36-radii)/1.3, 0., 1.)
        if colored:
            edge = np.clip((rim-3.-radii)/4.,0.,1.)
        feather = (inner*inner*(3.-2.*inner)*edge*edge*(3.-2.*edge))[None, :, None]
        amount *= feather
        changed = _apply_offset(image, amount, radii, dpi/25.4, minimum=minimum, maximum=rim-.36,
                                protect_shadows=dark_mode is not None,relative=colored)
        if not changed:
            return []
        method = 'colored_neutral_gain' if colored else 'shared_illumination' if dark_mode is None else 'dark_tone_'+dark_mode
        stats.append({'method': method, 'side_agreement': round(agreement, 3),
                      'pixels': changed,
                      ('peak_percent' if colored else 'peak_levels'):round(float(amount.max())*(100 if colored else 1),2),
                      'protected_radius_mm': round(minimum, 2), 'measured_to_mm': round(rim-rim_guard, 2)})
        if not colored and index in refine and dark_mode in (None,'reconstruct'):
            corrected = _shared_samples(image, dpi, measured_radii, dark=dark_mode is not None)
            if corrected is not None:
                estimate_residue = _clear_residual if dark_mode is None else _dark_residual
                residue = estimate_residue(samples[index],corrected)
                residue = np.pad(residue,((0,0),(0,4),(0,0)),mode='edge')
                if dark_mode is None:
                    outer = np.clip((rim-radii-3.)/5.,0.,1.)
                    residue *= (outer*outer*(3.-2.*outer))[None,:,None]
                stats[-1]['residual_pixels'] = _apply_offset(
                    image,residue*feather,radii,dpi/25.4,minimum=minimum,maximum=rim-.36,
                    protect_shadows=dark_mode is not None)
        if dark_mode is None and index in refine_inner:
            corrected = _shared_samples(image,dpi,measured_radii)
            if corrected is not None:
                residue = _clear_inner_residual(samples[index],corrected,measured_radii)
                if residue is not None:
                    residue = np.pad(residue,((0,0),(0,4),(0,0)),mode='constant')
                    stats[-1]['inner_residual_pixels'] = _apply_offset(
                        image,residue*feather,radii,dpi/25.4,minimum=minimum,maximum=rim-.36)
    with tempfile.TemporaryDirectory(prefix='.vinyl-light-', dir=paths[0].parent) as spool:
        for path, image in zip(paths, images):
            _save_corrected(path, image, Path(spool)/path.name)
        for path in paths:
            (Path(spool)/path.name).replace(path)
    return stats


def _save_corrected(path, image, staged):
    with Image.open(path) as original:
        metadata = {k: original.info[k] for k in ('dpi','icc_profile','exif') if k in original.info}
    Image.fromarray(cv.cvtColor(image, cv.COLOR_BGRA2RGBA)).save(staged, **metadata)

