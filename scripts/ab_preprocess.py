"""One off A/B: is the canvas fit mode hurting the model?

Runs the base checkpoint over the same golden lines twice, once per fit
mode, reading the original images rather than the preprocessed ones so both
modes see identical input and nothing else differs. The full dvc pipeline
takes over an hour on a free cpu runtime, and this answers the one question
in a few minutes.

  python scripts/ab_preprocess.py 25
"""

import json
import sys

import cv2

from nastaliqops.config import Paths
from nastaliqops.data.splits_io import read_split
from nastaliqops.models.predictor import OcrPredictor
from nastaliqops.utils.metrics import character_error_rate


def raw_paths_by_id():
    """The golden split points at processed files. Map back to the originals."""
    path = Paths.raw / "manifest.jsonl"
    handle = open(path, "r", encoding="utf-8")
    lines = handle.readlines()
    handle.close()

    lookup = {}
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index = index + 1
        if line == "":
            continue
        record = json.loads(line)
        rel = record.get("rel_path", "images/" + record["file_name"])
        lookup[record["id"]] = str(Paths.raw / rel)
    return lookup


def score(predictor, mode, records, lookup, limit):
    predictor.fit_mode = mode

    references = []
    hypotheses = []

    position = 0
    while position < len(records) and position < limit:
        record = records[position]
        position = position + 1

        source = lookup.get(record["id"])
        if source is None:
            continue

        image = cv2.imread(source, cv2.IMREAD_COLOR)
        if image is None:
            continue

        result = predictor.predict_line(image)
        references.append(record["text"])
        hypotheses.append(result["text"])

    if len(references) == 0:
        print(mode + ": no images could be read")
        return 1.0

    cer = character_error_rate(references, hypotheses)
    print(mode + ": cer " + str(round(cer, 4)) + " over " + str(len(references)) + " lines")

    print("  reference : " + references[0])
    print("  prediction: " + hypotheses[0])
    return cer


def main():
    limit = 25
    if len(sys.argv) > 1:
        limit = int(sys.argv[1])

    golden = read_split("golden")
    lookup = raw_paths_by_id()
    print("golden rows: " + str(len(golden)) + ", raw images indexed: " + str(len(lookup)))

    predictor = OcrPredictor(adapter_path=None)

    canvas = score(predictor, "canvas", golden, lookup, limit)
    native = score(predictor, "native", golden, lookup, limit)

    print("")
    print("canvas " + str(round(canvas, 4)) + "   native " + str(round(native, 4)))
    if native < canvas:
        print("native is better by " + str(round(canvas - native, 4)))
    else:
        print("native did not help")


if __name__ == "__main__":
    main()
