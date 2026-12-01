"""One off A/B: is the canvas fit mode hurting the model?

Runs the base checkpoint over the same real scanned lines twice, once per
fit mode, so both modes see identical input and nothing else differs.

It reads data/raw/real/manifest.jsonl directly rather than the golden split,
because those records already carry the text and a path to the original
image. That keeps the test independent of the dvc pipeline, which takes
over an hour to rebuild on a free cpu runtime.

  python scripts/ab_preprocess.py 20
"""

import json
import sys

import cv2

from nastaliqops.config import Paths
from nastaliqops.models.predictor import OcrPredictor
from nastaliqops.utils.metrics import character_error_rate


def load_real_records():
    path = Paths.raw / "real" / "manifest.jsonl"
    handle = open(path, "r", encoding="utf-8")
    lines = handle.readlines()
    handle.close()

    records = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index = index + 1
        if line == "":
            continue
        records.append(json.loads(line))
    return records


def score(predictor, mode, records, limit):
    predictor.fit_mode = mode

    references = []
    hypotheses = []

    position = 0
    while position < len(records) and len(references) < limit:
        record = records[position]
        position = position + 1

        rel = record.get("rel_path", "real/images/" + record["file_name"])
        source = str(Paths.raw / rel)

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
    print("")
    print(mode + ": cer " + str(round(cer, 4)) + " over " + str(len(references)) + " lines")
    print("  reference : " + references[0])
    print("  prediction: " + hypotheses[0])
    return cer


def main():
    limit = 20
    if len(sys.argv) > 1:
        limit = int(sys.argv[1])

    records = load_real_records()
    print("real lines available: " + str(len(records)))

    predictor = OcrPredictor(adapter_path=None)

    canvas = score(predictor, "canvas", records, limit)
    native = score(predictor, "native", records, limit)

    print("")
    print("canvas " + str(round(canvas, 4)) + "   native " + str(round(native, 4)))
    if native < canvas:
        print("native is better by " + str(round(canvas - native, 4)))
    else:
        print("native did not help")


if __name__ == "__main__":
    main()
