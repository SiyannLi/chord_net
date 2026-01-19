import re, json, numpy as np
from typing import List, Tuple, Any, Dict, Optional
import torch
from torchvision.ops import box_iou, generalized_box_iou, complete_box_iou
from swift.plugin import ORM, orms, rm_plugins

def _extract_between_tags(s: str, tag: str):
    m = re.search(rf'<{tag}>(.*?)</{tag}>', s, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def _parse_bboxes_from_str(s: str) -> List[List[float]]:
    s = (s or "").strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            if "bbox" in obj and isinstance(obj["bbox"], (list, tuple)) and len(obj["bbox"]) == 4:
                return [[float(v) for v in obj["bbox"]]]
            if "bboxes" in obj and isinstance(obj["bboxes"], (list, tuple)):
                return [[float(v) for v in bb] for bb in obj["bboxes"] if len(bb) == 4]
    except Exception:
        pass

    num_str = s.replace(",", " ")
    parts = [p for p in num_str.split() if p]
    if len(parts) == 4 and all(re.fullmatch(r'-?\d+(\.\d+)?', p) for p in parts):
        return [[float(p) for p in parts]]
    return []


def _bbox_l1(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


def _to_tensor_box(boxes: List[List[float]]) -> torch.Tensor:
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)

class AnswerFormatReward(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards = []
        for content in completions:
            has_ans = _extract_between_tags(content, "answer") is not None
            rewards.append(1.0 if has_ans else 0.0)
        return rewards


class SegmentationFormatReward(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards = []
        for content in completions:
            ans = _extract_between_tags(content, "answer")
            ok = 0.0
            if ans:
                try:
                    obj = json.loads(ans)
                    if isinstance(obj, dict) and (
                        ("bbox" in obj and isinstance(obj["bbox"], (list, tuple)) and len(obj["bbox"]) == 4)
                        or ("bboxes" in obj and isinstance(obj["bboxes"], (list, tuple))
                            and all(len(bb) == 4 for bb in obj["bboxes"]))
                    ):
                        ok = 1.0
                except Exception:
                    pass
            rewards.append(ok)
        return rewards


class BBoxL1Reward(ORM):
    def __init__(self, alpha: float = 0.1):
        super().__init__()
        self.alpha = alpha

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        gt = solution[0] if isinstance(solution, list) and len(solution) > 0 else solution
        rewards = []
        for content in completions:
            ans_p = _extract_between_tags(content, "answer")
            ans_g = _extract_between_tags(gt, "answer")
            preds, gts = _parse_bboxes_from_str(ans_p), _parse_bboxes_from_str(ans_g)

            if preds and gts:
                l1 = _bbox_l1(preds[0], gts[0])
                reward = 1.0 / (1.0 + self.alpha * l1)
                rewards.append(float(np.clip(reward, 0.0, 1.0)))
            else:
                rewards.append(0.0)
        return rewards


class BBoxCountReward(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        gt = solution[0] if isinstance(solution, list) and len(solution) > 0 else solution
        rewards = []
        for content in completions:
            ans_p = _extract_between_tags(content, "answer")
            ans_g = _extract_between_tags(gt, "answer")
            preds, gts = _parse_bboxes_from_str(ans_p), _parse_bboxes_from_str(ans_g)
            rewards.append(1.0 if len(preds) == len(gts) else 0.0)
        return rewards


class BBoxIoUReward(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        gt = solution[0] if isinstance(solution, list) and len(solution) > 0 else solution
        rewards = []
        for content in completions:
            ans_p = _extract_between_tags(content, "answer")
            ans_g = _extract_between_tags(gt, "answer")
            preds, gts = _parse_bboxes_from_str(ans_p), _parse_bboxes_from_str(ans_g)

            if preds and gts:
                pred_tensor = _to_tensor_box(preds)
                gt_tensor = _to_tensor_box(gts)
                iou_val = box_iou(pred_tensor, gt_tensor)[0, 0].item()
                rewards.append(iou_val)
            else:
                rewards.append(0.0)
        return rewards


class BBoxGIoUReward(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        gt = solution[0] if isinstance(solution, list) and len(solution) > 0 else solution
        rewards = []
        for content in completions:
            ans_p = _extract_between_tags(content, "answer")
            ans_g = _extract_between_tags(gt, "answer")
            preds, gts = _parse_bboxes_from_str(ans_p), _parse_bboxes_from_str(ans_g)

            if preds and gts:
                pred_tensor = _to_tensor_box(preds)
                gt_tensor = _to_tensor_box(gts)
                giou_val = generalized_box_iou(pred_tensor, gt_tensor)[0, 0].item()
                giou_val = np.nan_to_num(giou_val, nan=-1.0)
                reward = np.clip((giou_val + 1.0) / 2.0, 0.0, 1.0)
                rewards.append(reward)
            else:
                rewards.append(0.0)
        return rewards


class BBoxCIoUReward(ORM):
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        if complete_box_iou is None:
            raise ImportError("`complete_box_iou` requires torchvision >= 0.16.0")

        gt = solution[0] if isinstance(solution, list) and len(solution) > 0 else solution
        rewards = []
        for content in completions:
            ans_p = _extract_between_tags(content, "answer")
            ans_g = _extract_between_tags(gt, "answer")
            preds, gts = _parse_bboxes_from_str(ans_p), _parse_bboxes_from_str(ans_g)

            if preds and gts:
                pred_tensor = _to_tensor_box(preds)
                gt_tensor = _to_tensor_box(gts)
                ciou_val = complete_box_iou(pred_tensor, gt_tensor)[0, 0].item()
                ciou_val = np.nan_to_num(ciou_val, nan=-1.0)
                reward = np.clip((ciou_val + 1.0) / 2.0, 0.0, 1.0)
                rewards.append(reward)
            else:
                rewards.append(0.0)
        return rewards

orms['answer_format'] = AnswerFormatReward
orms['segmentation_format'] = SegmentationFormatReward
orms['bbox_iou'] = BBoxIoUReward
orms['bbox_l1'] = BBoxL1Reward
orms['bbox_count'] = BBoxCountReward
orms['bbox_giou'] = BBoxGIoUReward
orms['bbox_ciou'] = BBoxCIoUReward