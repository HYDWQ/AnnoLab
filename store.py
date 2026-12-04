"""Project state: datasets, annotations, predictions and persistence."""

from __future__ import annotations

import json
import os
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import theme

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_ROOT = Path(os.environ.get("ANNOLAB_HOME", Path.home() / "AnnoLabProjects"))
SAMPLE_DIR = Path(__file__).resolve().parent / "assets" / "samples"


def iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


@dataclass
class Dataset:
    id: str
    name: str
    path: str
    images: list[str] = field(default_factory=list)
    split: dict = field(default_factory=lambda: {"train": 80, "val": 15, "test": 5})
    parts: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.images)


@dataclass
class Annotation:
    kind: str          # "rect" | "polygon"
    cls: int
    pts: list          # normalized [[x, y], ...] in 0..1
    score: float = 1.0

    def to_dict(self) -> dict:
        return {"kind": self.kind, "cls": self.cls, "pts": self.pts, "score": self.score}

    @classmethod
    def from_dict(cls, d: dict) -> "Annotation":
        return cls(d["kind"], int(d["cls"]), d["pts"], float(d.get("score", 1.0)))

    def bbox(self):
        xs = [p[0] for p in self.pts]
        ys = [p[1] for p in self.pts]
        return [min(xs), min(ys), max(xs), max(ys)]


class Project:
    """A single AnnoLab project (one JSON document + image folders)."""

    def __init__(self, root: Path, name: str = "未命名项目"):
        self.root = Path(root)
        self.name = name
        self.classes: list[dict] = []
        self.datasets: list[Dataset] = []
        self.annotations: dict[str, list[Annotation]] = {}
        self.predictions: dict[str, list[Annotation]] = {}
        self.runs: list[dict] = []
        self.settings: dict = {
            "weights": "",
            "conf": 0.35,
            "iou": 0.5,
            "device": "cuda:0",
            "batch": 8,
            "sam_weights": "",
        }
        self.demo = False
        self.predictions_demo = True

    # -- persistence ---------------------------------------------------------
    @property
    def file(self) -> Path:
        return self.root / "project.json"

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        data = {
            "name": self.name,
            "demo": self.demo,
            "predictions_demo": self.predictions_demo,
            "classes": self.classes,
            "datasets": [
                {"id": d.id, "name": d.name, "path": d.path,
                 "images": d.images, "split": d.split, "parts": d.parts}
                for d in self.datasets
            ],
            "annotations": {k: [a.to_dict() for a in v] for k, v in self.annotations.items()},
            "predictions": {k: [a.to_dict() for a in v] for k, v in self.predictions.items()},
            "runs": self.runs,
            "settings": self.settings,
        }
        tmp = self.file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.file)

    GENERIC_NAMES = {"input", "images", "imgs", "image", "data", "dataset",
                     "train", "val", "test", "src", "raw", "output", "out"}

    @classmethod
    def load(cls, root: Path) -> "Project":
        root = Path(root)
        data = json.loads((root / "project.json").read_text(encoding="utf-8"))
        p = cls(root, data.get("name", root.name))
        p.demo = bool(data.get("demo"))
        p.predictions_demo = bool(data.get("predictions_demo", True))
        p.classes = data.get("classes", [])
        p.datasets = [Dataset(**d) for d in data.get("datasets", [])]
        p.annotations = {k: [Annotation.from_dict(a) for a in v]
                         for k, v in data.get("annotations", {}).items()}
        p.predictions = {k: [Annotation.from_dict(a) for a in v]
                         for k, v in data.get("predictions", {}).items()}
        p.runs = data.get("runs", [])
        p.settings.update(data.get("settings", {}))
        if p._normalise_datasets():
            try:
                p.save()
            except OSError:
                pass
        return p

    def _normalise_datasets(self) -> bool:
        """Merge duplicate datasets and give generic folder names a readable name."""
        seen: dict[str, Dataset] = {}
        kept: list[Dataset] = []
        changed = False
        for ds in self.datasets:
            try:
                key = str(Path(ds.path).resolve()).lower()
            except OSError:
                key = ds.path.lower()
            if key in seen:
                changed = True
                keep = seen[key]
                if not keep.images and ds.images:
                    keep.images = ds.images
                for mapping in (self.annotations, self.predictions):
                    for old_key in [k for k in list(mapping) if k.startswith(ds.id + "/")]:
                        new_key = keep.id + old_key[len(ds.id):]
                        mapping.setdefault(new_key, mapping.pop(old_key))
                continue
            seen[key] = ds
            kept.append(ds)
            if ds.name.strip().lower() in self.GENERIC_NAMES:
                parent = Path(ds.path).parent.name
                if parent:
                    ds.name = parent
                    changed = True
        for ds in self.datasets:
            if not ds.parts and ds.images:
                ds.parts = compute_parts(ds.images, ds.split, ds.id)
                changed = True
        self.datasets = kept
        return changed

    # -- helpers -------------------------------------------------------------
    def class_name(self, index: int) -> str:
        if 0 <= index < len(self.classes):
            return self.classes[index]["name"]
        return f"class_{index}"

    def class_color(self, index: int) -> str:
        if 0 <= index < len(self.classes):
            return self.classes[index].get("color", theme.CLASS_COLORS[index % 8])
        return theme.CLASS_COLORS[index % 8]

    def dataset(self, dataset_id: str) -> Dataset | None:
        for d in self.datasets:
            if d.id == dataset_id:
                return d
        return None

    def key_for(self, dataset_id: str, image: str) -> str:
        return f"{dataset_id}/{image}"

    def image_path(self, dataset_id: str, image: str) -> Path:
        ds = self.dataset(dataset_id)
        base = Path(ds.path) if ds else self.root
        return base / image

    def annotated_count(self) -> int:
        return sum(1 for k, v in self.annotations.items() if v)

    def image_count(self) -> int:
        return sum(d.count for d in self.datasets)

    def find_dataset_by_path(self, path: str) -> Dataset | None:
        try:
            target = Path(path).resolve()
        except OSError:
            return None
        for ds in self.datasets:
            try:
                if Path(ds.path).resolve() == target:
                    return ds
            except OSError:
                continue
        return None

    def keys_for(self, dataset_id: str | None = None, split: str | None = None) -> list[str]:
        keys = []
        for ds in self.datasets:
            if dataset_id and ds.id != dataset_id:
                continue
            images = ds.images
            if split:
                images = ds.parts.get(split, [])
                if not images:
                    images = []
            keys.extend(self.key_for(ds.id, image) for image in images)
        return keys

    def add_dataset(self, name: str, path: str, images: list[str]) -> Dataset:
        existing = self.find_dataset_by_path(path)
        if existing is not None:
            if images:
                merged = list(existing.images)
                for image in images:
                    if image not in merged:
                        merged.append(image)
                existing.images = merged
            if name:
                existing.name = name
            return existing
        ids = [d.id for d in self.datasets]
        index = 1
        while f"ds{index}" in ids:
            index += 1
        ds = Dataset(id=f"ds{index}", name=name, path=path, images=images)
        self.datasets.append(ds)
        return ds


# ---------------------------------------------------------------------------
# dataset scanning (import preview)
# ---------------------------------------------------------------------------
def scan_folder(path: str) -> dict:
    root = Path(path)
    images: list[str] = []
    label_files: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            ext = Path(fn).suffix.lower()
            rel = str(Path(dirpath, fn).relative_to(root))
            if ext in IMAGE_EXT:
                images.append(rel)
            elif ext in {".json", ".txt", ".xml"}:
                label_files.append(rel)
    classes: list[str] = []
    coco = [f for f in label_files if f.lower().endswith(".json")]
    for f in coco[:1]:
        try:
            data = json.loads((root / f).read_text(encoding="utf-8"))
            cats = data.get("categories") or []
            classes = [c.get("name", str(c.get("id"))) for c in cats]
        except Exception:
            pass
    if not classes:
        for f in label_files:
            if f.lower().endswith(".txt") and "classes" in f.lower():
                try:
                    classes = [ln.strip() for ln in (root / f).read_text(encoding="utf-8").splitlines() if ln.strip()]
                except Exception:
                    pass
                break
    return {
        "images": images,
        "label_files": label_files,
        "classes": classes,
        "format": "COCO" if coco else ("YOLO" if any(f.endswith(".txt") for f in label_files) else "无标注"),
    }


# ---------------------------------------------------------------------------
# importing existing annotations (COCO / YOLO)
# ---------------------------------------------------------------------------
def _box_exists(annotations: list, cls: int, pts) -> bool:
    for ann in annotations:
        if ann.cls != cls or len(ann.pts) != 2:
            continue
        if all(abs(ann.pts[i][j] - pts[i][j]) < 1e-4 for i in range(2) for j in range(2)):
            return True
    return False


def _ensure_class(project: "Project", name: str) -> int:
    for index, cls in enumerate(project.classes):
        if cls["name"] == name:
            return index
    project.classes.append({"name": name,
                            "color": theme.CLASS_COLORS[len(project.classes) % 8]})
    return len(project.classes) - 1


def import_annotations(project: "Project", dataset: Dataset, scan: dict) -> int:
    """Read COCO json / YOLO txt next to the images and merge them as annotations."""
    root = Path(dataset.path)
    added = 0
    image_names = list(dataset.images)

    def target_for(file_name: str):
        if not file_name:
            return None
        rel = file_name.replace("\\", "/")
        for image in image_names:
            if image.replace("\\", "/") == rel:
                return image
        base = Path(rel).name
        for image in image_names:
            if Path(image).name == base:
                return image
        return None

    # ---- COCO ----
    for rel in scan.get("label_files", []):
        if not rel.lower().endswith(".json"):
            continue
        try:
            data = json.loads((root / rel).read_text(encoding="utf-8"))
        except Exception:
            continue
        images = data.get("images") or []
        annotations = data.get("annotations") or []
        categories = {c.get("id"): c.get("name", str(c.get("id")))
                      for c in data.get("categories") or []}
        if not images or not annotations or not categories:
            continue
        sizes = {}
        for item in images:
            if "width" in item and "height" in item:
                sizes[item.get("id")] = (float(item["width"]), float(item["height"]))
        for item in annotations:
            image_name = target_for(_image_file_name(images, item.get("image_id")))
            if image_name is None:
                continue
            size = sizes.get(item.get("image_id"))
            if not size or not size[0] or not size[1]:
                continue
            x, y, w, h = [float(v) for v in item.get("bbox", [0, 0, 0, 0])]
            width, height = size
            name = categories.get(item.get("category_id"))
            if name is None:
                continue
            index = _ensure_class(project, str(name))
            key = project.key_for(dataset.id, image_name)
            boxes = [[max(0.0, x / width), max(0.0, y / height)],
                     [min(1.0, (x + w) / width), min(1.0, (y + h) / height)]]
            bucket = project.annotations.setdefault(key, [])
            if _box_exists(bucket, index, boxes):
                continue
            bucket.append(Annotation("rect", index, boxes))
            added += 1

    # ---- YOLO ----
    if scan.get("format") == "YOLO" or any(f.lower().endswith(".txt")
                                           for f in scan.get("label_files", [])):
        class_names = scan.get("classes") or []
        for image in image_names:
            stem = Path(image).stem
            candidates = [root / "labels" / f"{stem}.txt",
                          root.parent / "labels" / f"{stem}.txt",
                          Path(image).with_suffix(".txt"),
                          root / f"{stem}.txt"]
            label_file = next((c for c in candidates if c.exists()), None)
            if label_file is None:
                continue
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    cx, cy, w, h = [float(v) for v in parts[1:5]]
                except ValueError:
                    continue
                name = (class_names[cls_id] if 0 <= cls_id < len(class_names)
                        else f"class_{cls_id}")
                index = _ensure_class(project, name)
                key = project.key_for(dataset.id, image)
                boxes = [[max(0.0, cx - w / 2), max(0.0, cy - h / 2)],
                         [min(1.0, cx + w / 2), min(1.0, cy + h / 2)]]
                bucket = project.annotations.setdefault(key, [])
                if _box_exists(bucket, index, boxes):
                    continue
                bucket.append(Annotation("rect", index, boxes))
                added += 1
    return added


def export_dataset_coco(project: "Project", dataset: Dataset,
                        target_dir: Path | None = None) -> dict:
    """Write per-split COCO files (train/val/test) with the manual annotations."""
    target = Path(target_dir) if target_dir else (project.root / "exports" / dataset.name)
    target.mkdir(parents=True, exist_ok=True)
    categories = [{"id": i + 1, "name": c["name"]}
                  for i, c in enumerate(project.classes)]
    splits = {key: names for key, names in dataset.parts.items() if names}
    if not splits:
        splits = {"all": list(dataset.images)}
    result = {}
    for split, images in splits.items():
        payload = {"images": [], "annotations": [], "categories": categories}
        ann_id = 1
        for image_id, image in enumerate(images, start=1):
            path = project.image_path(dataset.id, image)
            width = height = 0
            try:
                from imaging import read_qimage
                qimage = read_qimage(path)
                if qimage is not None:
                    width, height = qimage.width(), qimage.height()
            except Exception:
                pass
            payload["images"].append({"id": image_id, "file_name": image,
                                      "width": width, "height": height})
            for ann in project.annotations.get(project.key_for(dataset.id, image), []):
                x1, y1, x2, y2 = ann.bbox()
                payload["annotations"].append({
                    "id": ann_id, "image_id": image_id,
                    "category_id": ann.cls + 1,
                    "bbox": [round(x1 * width, 1), round(y1 * height, 1),
                             round((x2 - x1) * width, 1), round((y2 - y1) * height, 1)],
                    "area": round((x2 - x1) * (y2 - y1) * width * height, 1),
                    "iscrowd": 0,
                })
                ann_id += 1
        file = target / f"annotations_{split}.json"
        file.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        result[split] = (file, len(payload["annotations"]), len(images))
    return result


def _image_file_name(images, image_id) -> str:
    for item in images:
        if item.get("id") == image_id:
            return item.get("file_name", "")
    return ""


# ---------------------------------------------------------------------------
# demo project
# ---------------------------------------------------------------------------
DEMO_CLASSES = [
    ("person", "#22C55E"),
    ("car", "#3B82F6"),
    ("building", "#F59E0B"),
    ("bicycle", "#8B5CF6"),
]

DEMO_BOXES = {
    "street-01.jpg": [(0, [0.04, 0.55, 0.13, 0.90]), (0, [0.14, 0.58, 0.21, 0.88]),
                      (1, [0.82, 0.66, 0.97, 0.86])],
    "street-02.jpg": [(0, [0.33, 0.60, 0.40, 0.92]), (1, [0.58, 0.70, 0.77, 0.95]),
                      (1, [0.78, 0.64, 0.92, 0.88])],
    "city-01.jpg": [(1, [0.06, 0.60, 0.33, 0.83])],
    "city-02.jpg": [(2, [0.45, 0.25, 0.75, 0.85]), (0, [0.05, 0.55, 0.12, 0.86])],
    "street-03.jpg": [(0, [0.02, 0.60, 0.10, 0.92]), (1, [0.55, 0.55, 0.72, 0.72])],
}


def compute_parts(images: list[str], split: dict, seed_key: str = "") -> dict:
    """Deterministically split images into train/val/test by the given ratios."""
    total = sum(float(v) for v in split.values()) or 1.0
    ratios = {key: float(value) / total for key, value in split.items()}
    shuffled = list(images)
    random.Random(hash(seed_key) & 0xFFFFFFFF).shuffle(shuffled)
    count = len(shuffled)
    counts = {key: int(count * ratio) for key, ratio in ratios.items()}
    used = sum(counts.values())
    order = ["train", "val", "test"]
    for key in order:
        if used >= count:
            break
        if key in counts:
            counts[key] += 1
            used += 1
    parts, start = {}, 0
    for key in ratios:
        end = start + counts.get(key, 0)
        parts[key] = shuffled[start:end]
        start = end
    return parts


def _copy_samples(root: Path) -> list[str]:
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    names = []
    if not SAMPLE_DIR.exists():
        return names
    mapping = {
        "photo04.jpg": "street-01.jpg",
        "photo03.jpg": "street-02.jpg",
        "photo00.jpg": "city-01.jpg",
        "photo02.jpg": "city-02.jpg",
        "photo01.jpg": "street-03.jpg",
    }
    for src, dst in mapping.items():
        s = SAMPLE_DIR / src
        if s.exists():
            shutil.copyfile(s, images_dir / dst)
            names.append(dst)
    return names


def create_demo(root: Path | None = None) -> Project:
    root = Path(root or DEFAULT_ROOT / "demo")
    project = Project(root, "街景目标检测 · 演示项目")
    project.demo = True
    project.classes = [{"name": n, "color": c} for n, c in DEMO_CLASSES]
    names = _copy_samples(root)
    ds = project.add_dataset("street-0812", str(root / "images"), names)
    ds.split = {"train": 60, "val": 20, "test": 20}
    ds.parts = compute_parts(ds.images, ds.split, ds.id)

    rng = random.Random(7)
    for image, boxes in DEMO_BOXES.items():
        key = project.key_for(ds.id, image)
        project.annotations[key] = [
            Annotation("rect", cls, [[x1, y1], [x2, y2]]) for cls, (x1, y1, x2, y2) in boxes
        ]
        # a plausible "previous run" prediction set: mostly right, a few misses/offsets
        preds = []
        for cls, (x1, y1, x2, y2) in boxes:
            if rng.random() < 0.22:
                continue
            dx = rng.uniform(-0.02, 0.02)
            dy = rng.uniform(-0.02, 0.02)
            conf = rng.uniform(0.45, 0.97)
            preds.append(Annotation("rect", cls,
                                    [[x1 + dx, y1 + dy], [x2 + dx, y2 + dy]], conf))
        if rng.random() < 0.5:
            bx, by = rng.uniform(0.2, 0.7), rng.uniform(0.2, 0.7)
            preds.append(Annotation("rect", rng.randrange(len(DEMO_CLASSES)),
                                    [[bx, by], [bx + 0.08, by + 0.12]],
                                    rng.uniform(0.3, 0.55)))
        project.predictions[key] = preds

    project.runs = [
        {"name": "run-1023", "model": "YOLOv8s-seg", "mAP50": 0.892, "P": 0.904,
         "R": 0.867, "time": "今天 14:20", "demo": True},
        {"name": "run-1019", "model": "YOLOv8s-seg", "mAP50": 0.873, "P": 0.896,
         "R": 0.871, "time": "10-19 18:02", "demo": True},
        {"name": "run-1012", "model": "YOLOv8m", "mAP50": 0.861, "P": 0.889,
         "R": 0.854, "time": "10-12 09:41", "demo": True},
    ]
    project.save()
    return project


def open_or_create_demo() -> Project:
    DEFAULT_ROOT.mkdir(parents=True, exist_ok=True)
    root = DEFAULT_ROOT / "demo"
    if (root / "project.json").exists():
        try:
            return Project.load(root)
        except Exception:
            pass
    return create_demo(root)
