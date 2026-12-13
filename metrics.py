"""Detection metrics computed from project annotations and predictions.

Every comparison is *per image*: boxes are normalised to 0..1, so without a
bucket a prediction in one picture can "match" ground truth in a completely
different one.  Matching therefore always happens inside a single image key,
which is also what COCO does.

The precision/recall curve and every AP number are derived from the same
sampled envelope (``AP_POINTS`` samples), so the area under the plotted curve
and the mAP50 card cannot disagree.
"""

from __future__ import annotations

import bisect

from store import Annotation, Project, iou

AP_POINTS = 101          # COCO-style sampling of the precision envelope
IOU_STEPS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def _score(ann: Annotation) -> float:
    """Score used for ordering; manual annotations default to 1.0, never None."""
    return ann.score if ann.score is not None else 0.0


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------
def _match(gt: list[Annotation], pred: list[Annotation], iou_thr: float):
    """Greedy matching of predictions to ground truth inside ONE image.

    Returns ``(matched, flags)`` where ``flags`` are 1/0 in descending score
    order, aligned with ``sorted(pred, key=-score)``.
    """
    matched = [False] * len(gt)
    flags: list[int] = []
    for pr in sorted(pred, key=lambda a: -_score(a)):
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


def _buckets(project: Project, keys: list[str]) -> dict:
    """``{image_key: {class_index: (gt_list, pred_list)}}``.

    Built once per evaluation so every class walks the same snapshot and the
    nested loops stay proportional to the boxes in *that* image only.
    """
    out: dict[str, dict[int, tuple[list, list]]] = {}
    for key in keys:
        by_cls: dict[int, tuple[list, list]] = {}
        for ann in project.annotations.get(key, []):
            by_cls.setdefault(ann.cls, ([], []))[0].append(ann)
        for ann in project.predictions.get(key, []):
            by_cls.setdefault(ann.cls, ([], []))[1].append(ann)
        out[key] = by_cls
    return out


# ---------------------------------------------------------------------------
# average precision (single source of truth for both AP and the curve)
# ---------------------------------------------------------------------------
def _envelope(recall: list[float], precision: list[float],
              points: int = AP_POINTS) -> list[float]:
    """``p(r) = max precision at recall >= r`` sampled at ``points`` positions.

    Recall is non-decreasing for score-ordered flags, so the candidates for a
    sample ``r`` form a suffix of the array: a suffix-max of precision plus one
    binary search per sample answers it in O(n log n + points log n).  The naive
    form (rescanning every point per sample, and this runs 11 times per
    evaluation) was the single hottest function in the whole page.
    """
    if not recall:
        return [0.0] * points
    pairs = sorted(zip(recall, precision))
    recs = [r for r, _p in pairs]
    suffix = [0.0] * len(pairs)
    best = 0.0
    for i in range(len(pairs) - 1, -1, -1):
        value = pairs[i][1]
        if value > best:
            best = value
        suffix[i] = best
    n = len(recs)
    out = []
    for i in range(points):
        r = i / (points - 1)
        j = bisect.bisect_left(recs, r - 1e-9)
        out.append(suffix[j] if j < n else 0.0)
    return out


def _ap(recall: list[float], precision: list[float]) -> float:
    """Area under the sampled envelope — the same numbers the curve plots."""
    if not recall:
        return 0.0
    samples = _envelope(recall, precision)
    return sum(samples) / len(samples)


def _curve(recall: list[float], precision: list[float]) -> list[tuple[float, float]]:
    """101 plotted points; its mean equals :func:`_ap` for the same input."""
    if not recall:
        return []
    samples = _envelope(recall, precision)
    return [(i / (AP_POINTS - 1), p) for i, p in enumerate(samples)]


def _pr_from_flags(flags: list[tuple[float, int]], n_gt: int):
    """Recall/precision arrays from ``(score, flag)`` pairs in score order."""
    tp = fp = 0
    recalls, precisions = [], []
    for _score_value, flag in flags:
        tp += flag
        fp += 1 - flag
        recalls.append(tp / max(1, n_gt))
        precisions.append(tp / max(1, tp + fp))
    return recalls, precisions


def _ap_from_flags(flags: list[tuple[float, int]], n_gt: int) -> float:
    if n_gt <= 0 or not flags:
        return 0.0
    recalls, precisions = _pr_from_flags(flags, n_gt)
    return _ap(recalls, precisions)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def ap_range(project: Project, dataset_id: str | None = None,
             split: str | None = None) -> float:
    """Mean AP averaged over IoU 0.50:0.05:0.95 (the mAP@50-95 convention)."""
    values = [evaluate(project, dataset_id, iou_thr=thr, split=split)["mAP50"]
              for thr in IOU_STEPS]
    return sum(values) / len(values)


def confusion(project: Project, dataset_id: str | None = None,
              iou_thr: float = 0.5, size: int | None = None,
              split: str | None = None):
    """Row-normalised confusion matrix over the classes that have ground truth.

    Matching is exclusive and score-ordered, exactly like :func:`_match`, so one
    prediction can never fill two cells.  A prediction of class B matched to a
    GT of class A lands in the off-diagonal cell — that is the point.

    Returns ``(matrix, class_indices)``; indices refer to ``project.classes``.
    Rows are ground-truth classes, columns are predicted classes, so a class the
    model predicts but nobody labelled still gets a column (its cells are pure
    false positives) instead of vanishing.  ``size=None`` keeps every class
    instead of silently dropping the tail.
    """
    keys = [k for k in project.keys_for(dataset_id, split) if project.annotations.get(k)]
    gt_counts: dict[int, int] = {}
    pred_counts: dict[int, int] = {}
    for key in keys:
        for ann in project.annotations.get(key, []):
            gt_counts[ann.cls] = gt_counts.get(ann.cls, 0) + 1
        for ann in project.predictions.get(key, []):
            pred_counts[ann.cls] = pred_counts.get(ann.cls, 0) + 1
    indices = [cls for cls, _n in sorted(gt_counts.items(),
                                        key=lambda kv: (-kv[1], kv[0]))]
    indices += [cls for cls, _n in sorted(pred_counts.items(),
                                          key=lambda kv: (-kv[1], kv[0]))
                if cls not in gt_counts]
    if size:
        indices = indices[:size]
    if not indices:
        return [], []

    position = {cls: i for i, cls in enumerate(indices)}
    matrix = [[0.0] * len(indices) for _ in indices]
    totals = [0] * len(indices)

    for key in keys:
        gts = [g for g in project.annotations.get(key, []) if g.cls in position]
        preds = [p for p in project.predictions.get(key, []) if p.cls in position]
        for g in gts:
            totals[position[g.cls]] += 1
        matched = [False] * len(gts)
        for pr in sorted(preds, key=lambda a: -_score(a)):
            best, best_iou = -1, iou_thr
            pb = pr.bbox()
            for i, g in enumerate(gts):
                if matched[i]:
                    continue
                value = iou(pb, g.bbox())
                if value >= best_iou:
                    best, best_iou = i, value
            if best >= 0:
                matched[best] = True
                matrix[position[gts[best].cls]][position[pr.cls]] += 1

    for i, total in enumerate(totals):
        if total:
            matrix[i] = [v / total for v in matrix[i]]
    return matrix, indices


def evaluate(project: Project, dataset_id: str | None = None,
             iou_thr: float = 0.5, split: str | None = None) -> dict:
    """Per-class and overall detection metrics at a single IoU threshold.

    Only images that carry ground truth are evaluated — an unlabelled picture
    says nothing about quality and is skipped rather than counted as failures.
    Predictions for a class that has *no* GT are counted as false positives
    (COCO does the same), otherwise a model that floods an unlabelled class
    would still score a perfect precision.
    """
    keys = [k for k in project.keys_for(dataset_id, split) if project.annotations.get(k)]
    buckets = _buckets(project, keys)

    per_class: list[dict] = []
    total_tp = total_fp = total_fn = 0
    gt_total = 0
    pred_total = 0
    all_flags: list[tuple[float, int]] = []

    for cls_index, cls in enumerate(project.classes):
        tp = fp = fn = gt_count = pred_count = 0
        class_flags: list[tuple[float, int]] = []

        for key in keys:
            gt_list, pred_list = buckets[key].get(cls_index, ([], []))
            gt_count += len(gt_list)
            pred_count += len(pred_list)

            if not gt_list:
                fp += len(pred_list)
                class_flags.extend((_score(pr), 0) for pr in pred_list)
                continue

            matched, flags = _match(gt_list, pred_list, iou_thr)
            ordered = sorted(pred_list, key=lambda a: -_score(a))
            tp += sum(flags)
            fp += len(flags) - sum(flags)
            fn += sum(1 for m in matched if not m)
            class_flags.extend((_score(pr), flag) for pr, flag in zip(ordered, flags))

        gt_total += gt_count
        pred_total += pred_count
        total_tp += tp
        total_fp += fp
        total_fn += fn

        class_flags.sort(key=lambda item: -item[0])
        all_flags.extend(class_flags)

        if not gt_count:
            continue                      # nothing to score; its FPs are already in

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        per_class.append({
            "name": cls["name"], "color": cls.get("color", "#94A3B8"),
            "gt": gt_count, "pred": pred_count,
            "tp": tp, "fp": fp, "fn": fn,
            "ap": _ap_from_flags(class_flags, gt_count),
            "ap50": _ap_from_flags(class_flags, gt_count),   # kept for old callers
            "precision": precision, "recall": recall, "f1": f1,
        })

    # global curve: every (score, hit) from the same matches, merged by score.
    # Because these flags come straight from _match, a GT can never be claimed
    # twice and the curve stays consistent with the per-class numbers.
    all_flags.sort(key=lambda item: -item[0])
    recalls, precisions = _pr_from_flags(all_flags, gt_total)

    m_ap = sum(r["ap"] for r in per_class) / len(per_class) if per_class else 0.0
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "per_class": per_class,
        "mAP50": m_ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "gt_total": gt_total,
        "pred_total": pred_total,
        "curve": _curve(recalls, precisions),
        "iou": iou_thr,
        "images": len(keys),
        "evaluated_classes": len(per_class),
    }
