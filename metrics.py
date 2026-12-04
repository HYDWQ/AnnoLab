"""Detection metrics computed from project annotations and predictions."""

from __future__ import annotations

from store import Annotation, Project, iou


def _match(gt: list[Annotation], pred: list[Annotation], iou_thr: float):
    """Greedy matching of predictions to ground truth; returns flags in score order."""
    matched = [False] * len(gt)
    flags: list[int] = []
    for pr in sorted(pred, key=lambda a: -a.score):
        best, best_iou = -1, iou_thr
        pb = pr.bbox()
        for i, g in enumerate(gt):
            if matched[i]:
                continue
            value = iou(pb, g.bbox())
            if value >= best_iou:
                best, best_iou = i, value
        if best >= 0:
            matched[best] = True
            flags.append(1)
        else:
            flags.append(0)
    return matched, flags


def _ap(recall: list[float], precision: list[float]) -> float:
    if not recall:
        return 0.0
    mrec = [0.0] + recall + [1.0]
    mpre = [0.0] + precision + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    area = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            area += (mrec[i] - mrec[i - 1]) * mpre[i]
    return area


def _pr_arrays(gt: list[Annotation], pred: list[Annotation], iou_thr: float):
    _, flags = _match(gt, pred, iou_thr)
    tp = fp = 0
    recalls, precisions = [], []
    for flag in flags:
        tp += flag
        fp += 1 - flag
        recalls.append(tp / max(1, len(gt)))
        precisions.append(tp / max(1, tp + fp))
    return recalls, precisions, flags


def _interpolate(curve_pts, total_gt: int) -> list[tuple[float, float]]:
    """41-point precision envelope: p(r) = max precision at recall >= r."""
    if not curve_pts:
        return []
    out = []
    for i in range(41):
        r = i / 40
        candidates = [p for rec, p in curve_pts if rec >= r - 1e-9]
        out.append((r, max(candidates) if candidates else 0.0))
    return out


def ap_range(project: Project, dataset_id: str | None = None,
             split: str | None = None) -> float:
    """Mean AP averaged over IoU 0.50:0.05:0.95 (the mAP@50-95 convention)."""
    values = []
    for i in range(10):
        result = evaluate(project, dataset_id, iou_thr=0.5 + i * 0.05, split=split)
        values.append(result["mAP50"])
    return sum(values) / len(values)


def confusion(project: Project, dataset_id: str | None = None,
              iou_thr: float = 0.5, size: int = 4, split: str | None = None):
    """Row-normalised confusion matrix over the classes that actually have GT.

    Returns ``(matrix, class_indices)`` where indices refer to project.classes.
    """
    keys = [k for k in project.keys_for(dataset_id, split) if project.annotations.get(k)]
    counts: dict[int, int] = {}
    for key in keys:
        for ann in project.annotations.get(key, []):
            counts[ann.cls] = counts.get(ann.cls, 0) + 1
    indices = [cls for cls, _n in sorted(counts.items(), key=lambda kv: -kv[1])[:size]]
    if not indices:
        return [], []
    position = {cls: i for i, cls in enumerate(indices)}
    matrix = [[0.0] * len(indices) for _ in indices]
    totals = [0] * len(indices)
    for key in keys:
        gts = project.annotations.get(key, [])
        preds = project.predictions.get(key, [])
        for g in gts:
            if g.cls not in position:
                continue
            row = position[g.cls]
            totals[row] += 1
            best, best_iou = None, iou_thr
            for pr in preds:
                if pr.cls not in position:
                    continue
                value = iou(g.bbox(), pr.bbox())
                if value >= best_iou:
                    best, best_iou = pr, value
            if best is not None:
                matrix[row][position[best.cls]] += 1
    for i, total in enumerate(totals):
        if total:
            matrix[i] = [v / total for v in matrix[i]]
    return matrix, indices


def evaluate(project: Project, dataset_id: str | None = None,
             iou_thr: float = 0.5, split: str | None = None) -> dict:
    keys = [k for k in project.keys_for(dataset_id, split) if project.annotations.get(k)]

    per_class = []
    total_tp = total_fp = total_fn = 0
    gt_all: list[Annotation] = []
    pred_all: list[Annotation] = []

    for cls_index, cls in enumerate(project.classes):
        gt_list, pred_list = [], []
        for key in keys:
            gt_list.extend([a for a in project.annotations.get(key, []) if a.cls == cls_index])
            pred_list.extend([a for a in project.predictions.get(key, []) if a.cls == cls_index])
        gt_all.extend(gt_list)

        if not gt_list:
            continue
        matched, flags = _match(gt_list, pred_list, iou_thr)
        tp = sum(flags)
        fp = len(flags) - tp
        fn = sum(1 for m in matched if not m)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        recalls, precisions, _ = _pr_arrays(gt_list, pred_list, iou_thr)
        ap = _ap(recalls, precisions)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        per_class.append({
            "name": cls["name"], "color": cls.get("color", "#94A3B8"),
            "gt": len(gt_list), "pred": len(pred_list),
            "tp": tp, "fp": fp, "fn": fn,
            "ap50": ap, "precision": precision, "recall": recall, "f1": f1,
        })

    # global curve: score-ordered predictions across all classes
    points = []
    total_gt = len(gt_all)
    matched_gt: set[int] = set()
    ordered = []
    for key in keys:
        idx = 0
        for pr in project.predictions.get(key, []):
            ordered.append((pr, key))
    ordered.sort(key=lambda item: -(item[0].score or 0))
    tp = fp = 0
    for pr, key in ordered:
        best_iou = iou_thr
        best = None
        for i, g in enumerate(project.annotations.get(key, [])):
            if g.cls != pr.cls:
                continue
            v = iou(pr.bbox(), g.bbox())
            if v >= best_iou:
                best, best_iou = (key, i), v
        if best is not None and best not in matched_gt:
            matched_gt.add(best)
            tp += 1
        else:
            fp += 1
        points.append((tp / max(1, total_gt), tp / max(1, tp + fp)))

    m_ap = sum(r["ap50"] for r in per_class) / max(1, len(per_class))
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "per_class": per_class,
        "mAP50": m_ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "gt_total": total_gt,
        "pred_total": sum(r["pred"] for r in per_class),
        "curve": _interpolate(points, total_gt),
        "iou": iou_thr,
        "images": len(keys),
    }
