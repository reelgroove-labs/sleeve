"""Read a visible cardboard edge even when only a narrow scan margin is present."""

import cv2 as cv
import numpy as np


def direct_edge_profiles(source, edge, turn, ppm):
    """Find a material step with visible backing before it and the same print after it."""
    raw,covered,pad = source
    width = len(edge.depth)
    positions = np.arange(width)
    core = (positions>=.045*width)&(positions<.955*width)
    if core.sum()<16:
        return None
    line = np.polyval(np.polyfit(positions[core],edge.depth[core],1),positions)
    if np.quantile(abs(line[core]-edge.depth[core]),.98)>.11*ppm:
        return None
    px = lambda mm: max(1,round(mm*ppm))
    zero = px(1.55)
    y = (line+pad-zero)[None,:]+np.arange(px(2.6))[:,None]
    x = np.float32(np.broadcast_to(positions+pad,y.shape))
    y = np.float32(y)
    band = cv.remap(np.rot90(raw,turn),x,y,cv.INTER_CUBIC)
    present = cv.remap(np.uint8(np.rot90(covered,turn)),x,y,cv.INTER_NEAREST)>0
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    rough = np.linalg.norm(np.diff(band.astype(np.float32),n=2,axis=1),axis=2)/3**.5
    stations = np.arange(px(2.6),width-px(2.6),px(1.8))
    rows = np.arange(-px(.92),px(.22)+1)+zero
    remote = slice(zero-px(1.25),zero-px(1.02)+1)
    core_print = slice(zero+px(.11),zero+px(.36)+1)

    def profile(values,start,stop,direction=1):
        samples = rows[:,None]+direction*np.arange(px(start),px(stop)+1)
        return np.median(values[samples],axis=1)

    scores = []
    for column in stations:
        area = slice(column-px(.70),column+px(.70))
        colour = np.median(lab[:,area],axis=1)
        texture = np.quantile(rough[:,area],.55,axis=1)
        before = profile(colour,.05,.22,-1)
        after = profile(colour,.06,.19)
        farther = profile(colour,.25,.42)
        backing = np.median(colour[remote],axis=0)
        print_colour = np.median(colour[core_print],axis=0)
        step = np.linalg.norm(after-before,axis=1)
        exterior = np.linalg.norm(before-backing,axis=1)
        continuation = np.linalg.norm(after-print_colour,axis=1)
        outside = profile(texture,.10,.27,-1)
        inside = profile(texture,.10,.25)
        visible = present[rows-px(.31),area].all(axis=1)&present[rows+px(.42),area].all(axis=1)
        visible &= present[remote,area].all() and present[core_print,area].all()
        clear = ((step>=17) & (exterior<=np.maximum(9.,.25*step))
                 & (continuation<=np.maximum(11.,.30*step))
                 & (np.linalg.norm(after-farther,axis=1)<=np.maximum(14.,.33*step)))
        # A uniformly inked strip can have little raster contrast, but
        # must retain the same colour immediately after a sharp boundary.
        has_print = (inside>=np.maximum(2.4,1.3*outside)) | ((step>=46)&(continuation<8))
        scores.append(np.where(visible&clear&has_print,step,0))
    return line,stations,rows-zero,np.asarray(scores)
