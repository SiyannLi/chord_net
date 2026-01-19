import os
import json
import re
import cv2
from tqdm import tqdm

jsonl_path = ""
output_dir = ""

os.makedirs(output_dir, exist_ok=True)

def parse_bbox(answer_str):
    if not answer_str:
        return None

    match = re.search(r"\{.*?\}", answer_str)
    if not match:
        return None

    try:
        data = json.loads(match.group())
        return data.get("bbox", None)
    except Exception:
        return None

def draw_bbox(img, bbox, color, label):
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        img,
        label,
        (x1, max(0, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

with open(jsonl_path, "r") as f:
    lines = f.readlines()

for idx, line in enumerate(tqdm(lines)):
    try:
        data = json.loads(line)
    except Exception as e:
        print(f"[Skip] Line {idx} JSON parse failed: {e}")
        continue

    try:
        img_path = data["image"]
        gt_answer = data.get("reference_answer", "")
        pred_answer = data.get("model_answer", "")

        gt_bbox = parse_bbox(gt_answer)
        pred_bbox = parse_bbox(pred_answer)

        if gt_bbox is None and pred_bbox is None:
            print(f"[Skip] Line {idx} no valid bbox")
            continue

        if not os.path.exists(img_path):
            print(f"[Skip] Image not found: {img_path}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"[Skip] Failed to load image: {img_path}")
            continue

        if gt_bbox is not None:
            draw_bbox(img, gt_bbox, (0, 0, 255), "GT")

        if pred_bbox is not None:
            draw_bbox(img, pred_bbox, (0, 255, 0), "Pred")

        img_name = os.path.basename(img_path)
        save_path = os.path.join(output_dir, img_name)

        cv2.imwrite(save_path, img)

    except Exception as e:
        print(f"[Skip] Line {idx} unexpected error: {e}")
        continue


print(f"\nDone! Visualization saved to: {output_dir}")