import json
import re
import torch
from torchvision.ops import box_iou, generalized_box_iou, complete_box_iou
from tqdm import tqdm

JSONL_PATH = ""


def extract_bbox(text):
    match = re.search(r'\[([0-9\.,\s]+)\]', text)
    if not match:
        return None
    nums = match.group(1).split(",")
    bbox = [float(x.strip()) for x in nums]
    if len(bbox) != 4:
        return None
    return bbox

def main():
    total_iou = 0.0
    total_giou = 0.0
    total_ciou = 0.0
    count = 0

    print(f"Loading data from: {JSONL_PATH}")

    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Computing metrics"):
            line = line.strip()
            if not line:
                continue

            data = json.loads(line)

            gt_box = extract_bbox(data["reference_answer"])
            pred_box = extract_bbox(data["model_answer"])

            if gt_box is None or pred_box is None:
                continue

            gt = torch.tensor(gt_box, dtype=torch.float32).unsqueeze(0)
            pred = torch.tensor(pred_box, dtype=torch.float32).unsqueeze(0)

            # IoU
            iou = box_iou(pred, gt)[0, 0].item()

            # GIoU
            giou = generalized_box_iou(pred, gt)[0, 0].item()

            # CIoU
            ciou = complete_box_iou(pred, gt)[0, 0].item()

            total_iou += iou
            total_giou += giou
            total_ciou += ciou
            count += 1

    print("\n========= Final Results =========")
    print(f"Total Samples: {count}")
    print(f"Average IoU :  {total_iou / count:.6f}")
    print(f"Average GIoU:  {total_giou / count:.6f}")
    print(f"Average CIoU:  {total_ciou / count:.6f}")


if __name__ == "__main__":
    main()