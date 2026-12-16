import cv2
import numpy as np

import data
import volume
from model import Segmenter, clean


def dice(first, second):
    """
    Overlap of two masks, 1 when they are identical.
    :param first: boolean mask
    :param second: boolean mask
    :return: Dice between 0 and 1
    """
    return 2 * np.logical_and(first, second).sum() / (first.sum() + second.sum())


def pieces(mask):
    """
    Count the separate blobs in a mask.
    :param mask: boolean mask
    :return: number of blobs
    """
    return cv2.connectedComponents(mask.astype(np.uint8))[0] - 1


def describe(errors):
    """
    Summarize the EF differences against the expert.
    :param errors: list of differences in points
    :return: text with the mean absolute error and the bias
    """
    errors = np.array(errors)
    return f"mean absolute error {np.abs(errors).mean():.1f} points, bias {errors.mean():+.1f}"


def main():
    segmenter = Segmenter()
    patients = data.patients("testing")
    dices = {"ED": [], "ES": []}
    broken = {"before": 0, "after": 0}
    frame_errors = {"fourier": [], "raw": []}
    ef_errors = {"fourier": [], "raw": [], "expert": []}
    for patient in patients:
        official = data.info(patient, "4CH")["ef"]
        expert = {}
        for view in data.VIEWS:
            for phase in ("ED", "ES"):
                image, labels, spacing = data.frame(patient, view, phase)
                raw = segmenter(image[None], cleaning=False)[0]
                cleaned = clean(raw)
                dices[phase].append(dice(cleaned, labels == data.LV))
                broken["before"] += pieces(raw) > 1
                broken["after"] += pieces(cleaned) > 1
                expert[phase, view] = volume.discs(labels == data.LV, spacing)
        expert_ef = volume.biplane((expert["ED", "2CH"], expert["ED", "4CH"]),
                                   (expert["ES", "2CH"], expert["ES", "4CH"]))[2]
        ef_errors["expert"].append(expert_ef - official)
        chosen = {"fourier": [], "raw": []}
        for view in data.VIEWS:
            frames, spacing = data.sequence(patient, view)
            info = data.info(patient, view)
            volumes, found = volume.curve(segmenter(frames), spacing)
            for name, values in (("fourier", volume.smooth(volumes, info["fps"])), ("raw", volumes)):
                ed, es = volume.phases(values)
                frame_errors[name] += [abs(ed - info["ed"]), abs(es - info["es"])]
                chosen[name].append((found[ed], found[es]))
        for name, ((ed_2ch, es_2ch), (ed_4ch, es_4ch)) in chosen.items():
            ef_errors[name].append(volume.biplane((ed_2ch, ed_4ch), (es_2ch, es_4ch))[2] - official)
    images = 4 * len(patients)
    lines = [
        f"test patients: {len(patients)}",
        f"left ventricle Dice: ED {np.mean(dices['ED']):.3f}, ES {np.mean(dices['ES']):.3f}",
        f"masks in more than one piece: {100 * broken['before'] / images:.1f}% before cleaning, "
        f"{100 * broken['after'] / images:.1f}% after",
        f"ED/ES frame error: {np.mean(frame_errors['fourier']):.2f} frames with Fourier, "
        f"{np.mean(frame_errors['raw']):.2f} without",
        f"EF with Fourier: {describe(ef_errors['fourier'])}",
        f"EF without Fourier: {describe(ef_errors['raw'])}",
        f"EF of our Simpson on expert masks: {describe(ef_errors['expert'])}",
    ]
    print("\n".join(lines))
    with open("results.txt", "w") as file:
        file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
