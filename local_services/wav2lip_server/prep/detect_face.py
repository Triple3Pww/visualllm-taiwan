"""One-time face-bbox detection for a static avatar portrait (Wav2Lip prep step).

Run in the isolated w2l_prep venv (pinned mediapipe<0.10.30 for the legacy `solutions` API --
see this dir's requirements.txt). Writes a small JSON the wav2lip server reads at load time, so
the runtime server never needs mediapipe at all.

Padding matches the original Wav2Lip inference.py convention: extend the box 10px below the chin
(pads = (0, 10, 0, 0)) so the crop covers the jaw, which the mouth-region model needs.
"""
import json
import sys

import cv2
import mediapipe as mp

PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT = 0, 10, 0, 0


def detect(image_path: str) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    with mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    ) as fd:
        results = fd.process(rgb)

    if not results.detections:
        raise RuntimeError(f"no face detected in {image_path}")

    box = results.detections[0].location_data.relative_bounding_box
    x1 = max(0, int(box.xmin * w) - PAD_LEFT)
    y1 = max(0, int(box.ymin * h) - PAD_TOP)
    x2 = min(w, int((box.xmin + box.width) * w) + PAD_RIGHT)
    y2 = min(h, int((box.ymin + box.height) * h) + PAD_BOTTOM)
    return {"image": image_path, "bbox": [x1, y1, x2, y2], "image_size": [w, h]}


if __name__ == "__main__":
    image_path = sys.argv[1]
    out_path = sys.argv[2]
    result = detect(image_path)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {out_path}: bbox={result['bbox']} (image {result['image_size']})")
