from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path("E:/Datasets/CAMUS")
VIEWS = ("2CH", "4CH")
LV = 1


def read_image(path, index=None):
    """
    Read a NIfTI file as uint8, with rows and columns in the usual image order.
    :param path: .nii.gz file
    :param index: frame to read from a sequence, None reads all of it
    :return: image (rows, cols) or sequence (frames, rows, cols), and the pixel size in mm as (row, col)
    """
    image = nib.load(path)
    voxels = image.dataobj if index is None else image.dataobj[:, :, index]
    array = np.round(np.asanyarray(voxels)).astype(np.uint8)
    width, height = image.header.get_zooms()[:2]
    spacing = (float(height), float(width))
    if array.ndim == 2:
        return array.T, spacing
    return np.transpose(array, (2, 1, 0)), spacing


def patients(group):
    """
    Patient numbers of one official split.
    :param group: "training", "validation" or "testing"
    :return: list of patient numbers
    """
    text = (ROOT / "database_split" / f"subgroup_{group}.txt").read_text()
    return [int(name.replace("patient", "")) for name in text.split()]


def group_of(patient):
    """
    Find which official split a patient is in.
    :param patient: patient number
    :return: "training", "validation", "testing" or "unknown"
    """
    for group in ("training", "validation", "testing"):
        if patient in patients(group):
            return group
    return "unknown"


def folder(patient):
    """
    Folder of a patient in the CAMUS database.
    :param patient: patient number
    :return: path of the folder
    """
    return ROOT / "database_nifti" / f"patient{patient:04d}"


def info(patient, view):
    """
    Read the Info_<view>.cfg file of a patient.
    :param patient: patient number
    :param view: "2CH" or "4CH"
    :return: dict with the expert ED and ES frames (counted from 0), the expert EF and the frame rate
    """
    values = {}
    for line in (folder(patient) / f"Info_{view}.cfg").read_text().splitlines():
        key, _, value = line.partition(":")
        values[key.strip()] = value.strip()
    return {"ed": int(values["ED"]) - 1, "es": int(values["ES"]) - 1, "ef": float(values["EF"]),
            "fps": float(values["FrameRate"])}


def frame(patient, view, phase):
    """
    One annotated frame and the expert drawing for it.
    :param patient: patient number
    :param view: "2CH" or "4CH"
    :param phase: "ED" or "ES"
    :return: image, expert labels (0 background, 1 cavity, 2 muscle, 3 atrium) and pixel size
    """
    stem = folder(patient) / f"patient{patient:04d}_{view}"
    image, spacing = read_image(f"{stem}_half_sequence.nii.gz", info(patient, view)[phase.lower()])
    labels, _ = read_image(f"{stem}_{phase}_gt.nii.gz")
    return image, labels, spacing


def sequence(patient, view):
    """
    The whole half sequence of a view, from ED to ES.
    :param patient: patient number
    :param view: "2CH" or "4CH"
    :return: frames (frames, rows, cols) and pixel size
    """
    return read_image(folder(patient) / f"patient{patient:04d}_{view}_half_sequence.nii.gz")
