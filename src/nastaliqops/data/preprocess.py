"""Stage 3: preprocess every accepted line image.

Two fit modes, chosen by data.fit_mode in params.yaml. The same function is
imported by the api, so training and serving always see identical pixels.

  canvas  the original behaviour. Resize to a fixed height and pad onto a
          fixed width canvas. This turned out to hurt badly: a 64 by 1024
          strip is 16:1, and the TrOCR processor then squares it to 384 by
          384, stretching the text about six times vertically and squashing
          it nearly three times horizontally. Padding to a fixed width also
          means a short line and a long line end up at different scales.

  native  denoise and normalise contrast, then leave the geometry alone and
          let the processor do its own resize. That is what TrOCR expects,
          and what it was trained on.
"""

import json

import cv2
import numpy as np

from nastaliqops.config import Paths, ensure_dirs, load_params
from nastaliqops.utils.urdu import normalise


def clean_gray(image_bgr):
    """Denoise and normalise contrast. Shared by both fit modes."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # light denoise, printed scans usually carry speckle
    gray = cv2.fastNlMeansDenoising(gray, None, 7, 7, 21)

    # normalise contrast so faint scans and dark scans look alike
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    return gray


def fit_canvas(gray, target_height, max_width):
    height, width = gray.shape
    scale = float(target_height) / float(height)
    new_width = int(width * scale)
    if new_width > max_width:
        new_width = max_width
    if new_width < 8:
        new_width = 8

    resized = cv2.resize(gray, (new_width, target_height), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_height, max_width), 255, dtype=np.uint8)
    # urdu reads right to left, so pad on the left and keep the text on the right
    start = max_width - new_width
    canvas[:, start:max_width] = resized

    return canvas


def fit_native(gray, max_side):
    """Keep the geometry. Only shrink if the image is unreasonably large."""
    height, width = gray.shape

    longest = height
    if width > longest:
        longest = width

    if longest <= max_side:
        return gray

    scale = float(max_side) / float(longest)
    new_width = int(width * scale)
    new_height = int(height * scale)
    if new_width < 8:
        new_width = 8
    if new_height < 8:
        new_height = 8

    return cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_AREA)


def preprocess_image(image_bgr, target_height, max_width, fit_mode="canvas"):
    gray = clean_gray(image_bgr)

    if fit_mode == "native":
        return fit_native(gray, max_width)

    return fit_canvas(gray, target_height, max_width)


def main():
    params = load_params()
    target_height = params["data"]["image_height"]
    max_width = params["data"]["max_width"]
    fit_mode = params["data"].get("fit_mode", "canvas")
    print("fit mode: " + fit_mode)

    ensure_dirs()
    out_images = Paths.processed / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    report_handle = open(Paths.reports / "data_validation.json", "r", encoding="utf-8")
    validation = json.load(report_handle)
    report_handle.close()

    rejected = {}
    for bad_id in validation["rejected_ids"]:
        rejected[bad_id] = True

    manifest_handle = open(Paths.raw / "manifest.jsonl", "r", encoding="utf-8")
    lines = manifest_handle.readlines()
    manifest_handle.close()

    kept = []
    for line in lines:
        line = line.strip()
        if line == "":
            continue
        record = json.loads(line)
        if record["id"] in rejected:
            continue

        source_path = str(Paths.raw / record.get("rel_path", "images/" + record["file_name"]))
        image = cv2.imread(source_path, cv2.IMREAD_COLOR)
        if image is None:
            continue

        processed = preprocess_image(image, target_height, max_width, fit_mode)
        cv2.imwrite(str(out_images / record["file_name"]), processed)

        new_record = {}
        new_record["id"] = record["id"]
        new_record["file_name"] = record["file_name"]
        new_record["text"] = normalise(record["text"])
        new_record["is_real"] = record.get("is_real", False)
        new_record["source"] = record.get("source", "unknown")
        kept.append(new_record)

    out_path = Paths.processed / "manifest.jsonl"
    handle = open(out_path, "w", encoding="utf-8")
    for record in kept:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.close()

    print("preprocessed " + str(len(kept)) + " images")


if __name__ == "__main__":
    main()
