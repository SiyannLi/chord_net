import os
import json
import pickle as pkl
import argparse
from typing import Optional, List, Dict, Any

import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt

DEFAULT_SUFFIX = '''
Output the final answer in this format:

<answer>
{"bbox": [x1, y1, x2, y2]}
</answer>
'''

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_mask_gray(mask_path: str) -> Optional[np.ndarray]:
    if not mask_path or not os.path.exists(mask_path):
        return None
    img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = (img / img.max() * 255).astype(np.uint8) if img.max() > 0 else img.astype(np.uint8)
    return img


def extract_xyxy_from_mask(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def draw_and_save_mask_with_bbox(mask: np.ndarray, bbox: List[int], save_path: str, title: Optional[str] = None):
    if mask.ndim == 2:
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    else:
        mask_rgb = mask.copy()

    x1, y1, x2, y2 = bbox
    cv2.rectangle(mask_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

    plt.figure(figsize=(6, 6))
    plt.imshow(mask_rgb[..., ::-1])
    if title:
        plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def format_message(image_path: str, question: str, answer_xyxy: Optional[List[int]]) -> Dict[str, Any]:
    if answer_xyxy is None:
        return
    else:
        bbox_str = ", ".join(map(str, map(int, answer_xyxy)))
        solution = f"<answer> {{\"bbox\": [{bbox_str}]}} </answer>"

    return {
        "images": [image_path],
        "messages": [
            {
                "role": "user",
                "content": question.strip() + DEFAULT_SUFFIX
            }
        ],
        "solution": solution
    }


def main():
    parser = argparse.ArgumentParser(description="Convert PKL to JSONL and save visualizations (mask+bbox).")
    parser.add_argument("--pkl", help="pickle list")
    parser.add_argument("--base-path", help="base path of dataset")
    parser.add_argument("--out-jsonl", help="output path with jsonl")
    parser.add_argument("--out-dir", help="visualization path")
    args = parser.parse_args()

    data_set = ""
    vis_dir = os.path.join(args.out_dir, data_set)
    os.makedirs(vis_dir, exist_ok=True)
    ensure_dir(args.out_dir)

    source_path = os.path.join(args.base_path, args.pkl)
    print("[INFO] Reading from: ", source_path)
    jsonl_path = os.path.join(args.out_dir, args.out_jsonl)
    print("[INFO] Writing to: ", jsonl_path)
    with open(source_path, "rb") as f:
        data = pkl.load(f)
    assert isinstance(data, list), "top layer of pickle should be list"

    total = len(data) if args.limit is None else min(args.limit, len(data))
    written = 0

    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for i in tqdm(range(total), desc="Processing"):
            raw = data[i]
            frame_path = raw.get("frame_path")
            mask_path = raw.get("mask_path")
            question = raw.get("question", "").strip()

            if not frame_path:
                continue

            image_path = os.path.normpath(os.path.join(args.base_path, frame_path))
            mask_abs = os.path.normpath(os.path.join(args.base_path, mask_path)) if mask_path else None
            answer_xyxy = None
            mask_img = load_mask_gray(mask_abs) if mask_abs else None
            if mask_img is not None:
                answer_xyxy = extract_xyxy_from_mask(mask_img)

            record = format_message(image_path, question, answer_xyxy)
            if record:
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

            if mask_img is not None and answer_xyxy is not None:
                base_name = os.path.splitext(os.path.basename(frame_path))[0]
                vis_path = os.path.join(vis_dir, f"{i:06d}_{base_name}-maskvis.png")
                draw_and_save_mask_with_bbox(mask_img, answer_xyxy, vis_path, title=question)
            
    print(f"[DONE] Wrote {written} JSON lines to {jsonl_path}")

if __name__ == "__main__":
    main()