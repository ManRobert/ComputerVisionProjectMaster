import cv2
import numpy as np

DISCS = 20


def discs(mask, spacing):
    """
    Cut the mask into DISCS slices across its long axis, found from the image moments.
    :param mask: boolean mask of the left ventricle
    :param spacing: pixel size in mm (row, col)
    :return: slice widths and length in mm, plus the lines to draw; None if the mask is almost empty
    """
    size = min(spacing)
    scale = np.array(spacing) / size
    rows, cols = round(mask.shape[0] * scale[0]), round(mask.shape[1] * scale[1])
    grid = cv2.resize(mask.astype(np.uint8), (cols, rows), interpolation=cv2.INTER_NEAREST)
    moments = cv2.moments(grid, binaryImage=True)
    if moments["m00"] < 50:
        return None
    center = np.array([moments["m01"], moments["m10"]]) / moments["m00"]
    angle = 0.5 * np.arctan2(2 * moments["mu11"], moments["mu20"] - moments["mu02"])
    axis = np.array([np.sin(angle), np.cos(angle)])
    if axis[0] < 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]])
    points = np.argwhere(grid) - center
    along, across = points @ axis, points @ normal
    start = along.min() - 0.5
    length = along.max() + 0.5 - start
    thickness = length / DISCS
    index = np.minimum(((along - start) / thickness).astype(int), DISCS - 1)
    diameters = np.bincount(index, minlength=DISCS) / thickness * size
    ends = []
    for k in range(DISCS):
        middle = center + (start + (k + 0.5) * thickness) * axis
        side = across[index == k]
        ends.append([middle + side.min() * normal, middle + side.max() * normal] if side.size else [middle, middle])
    ends = np.array(ends) / scale
    tips = np.array([center + start * axis, center + (start + length) * axis]) / scale
    return {"diameters": diameters, "length": length * size, "ends": ends[..., ::-1], "axis": tips[:, ::-1]}


def disc_volume(first, second, step):
    """
    Method of discs: every slice is an ellipse with the two widths as axes.
    :param first: slice widths in one view (mm)
    :param second: slice widths in the other view (mm), or the same ones for round slices
    :param step: slice thickness (mm)
    :return: volume in ml
    """
    return float(np.pi / 4 * np.sum(first * second) * step / 1000)


def biplane(ed, es):
    """
    Simpson biplane volumes and ejection fraction, with one slice thickness for both phases.
    :param ed: discs of the two views at end-diastole
    :param es: discs of the two views at end-systole
    :return: EDV (ml), ESV (ml) and EF (%)
    """
    step = max(d["length"] for d in ed + es) / DISCS
    edv = disc_volume(ed[0]["diameters"], ed[1]["diameters"], step)
    esv = disc_volume(es[0]["diameters"], es[1]["diameters"], step)
    return edv, esv, 100 * (edv - esv) / edv


def curve(masks, spacing):
    """
    Volume of every frame from one view alone, so the slices are taken as round.
    :param masks: boolean masks of one sequence
    :param spacing: pixel size in mm
    :return: volume of every frame (missing ones interpolated) and the discs of every frame
    """
    found = [discs(mask, spacing) for mask in masks]
    step = max(d["length"] for d in found if d) / DISCS
    volumes = np.array([disc_volume(d["diameters"], d["diameters"], step) if d else np.nan for d in found])
    missing = np.isnan(volumes)
    if missing.any():
        volumes[missing] = np.interp(np.flatnonzero(missing), np.flatnonzero(~missing), volumes[~missing])
    return volumes, found


def smooth(values, fps, cutoff=8.0):
    """
    Fourier low-pass filter. The curve is mirrored first so its end joins its start smoothly.
    :param values: volume curve
    :param fps: frames per second of the sequence
    :param cutoff: frequency in Hz above which changes are damped
    :return: smoothed curve of the same length
    """
    mirrored = np.concatenate([values, values[::-1]])
    frequencies = np.fft.rfftfreq(len(mirrored), d=1 / fps)
    gain = 1 / (1 + (frequencies / cutoff) ** 4)
    return np.fft.irfft(np.fft.rfft(mirrored) * gain, len(mirrored))[:len(values)]


def phases(values):
    """
    Pick the full and the empty heart on a volume curve.
    :param values: volume curve
    :return: frame index of the largest (ED) and smallest (ES) volume
    """
    return int(np.argmax(values)), int(np.argmin(values))
