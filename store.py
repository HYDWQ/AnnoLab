"""Project state: datasets, annotations, predictions and persistence."""

from __future__ import annotations

import json
import os
import random
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# 同一个进程里可能同时有界面定时器和后台线程在写项目文件；串行化避免
# 两个写入者争同一个临时文件（Windows 上第二个会拿到 PermissionError）。
_SAVE_LOCK = threading.Lock()

import theme
from demo_data import DEMO_CLASSES, DEMO_GT, DEMO_PRED, DEMO_RUNS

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
        # Bumped on every mutation that must reach disk; the annotation page
        # uses it to skip redundant whole-file writes.
        self.revision = 0
        self.saved_revision = 0
        self.saved_signature: tuple = ()

    # -- persistence ---------------------------------------------------------
    @property
    def file(self) -> Path:
        return self.root / "project.json"

    def touch(self) -> None:
        """Mark the project as changed (without writing anything)."""
        self.revision += 1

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
        # Pretty-printing a 40k-box project costs ~15 ms of dump time and 2.4x
        # the bytes; nobody reads that file by hand, so large projects go
        # compact while small ones stay diff-friendly.
        boxes = sum(len(v) for v in self.annotations.values())
        boxes += sum(len(v) for v in self.predictions.values())
        if boxes > 2000:
            text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        else:
            text = json.dumps(data, ensure_ascii=False, indent=1)
        with _SAVE_LOCK:
            # 每次都用独立的临时名：即使有并发写入者，也不会互相覆盖同一个
            # <name>.tmp；写入或替换偶发失败时退避重试（杀毒软件、同步盘会
            # 短暂占用刚创建的文件）。
            last_error: OSError | None = None
            for attempt in range(5):
                tmp = self.file.with_name(
                    f".{self.file.name}.{os.getpid()}.{threading.get_ident()}."
                    f"{attempt}.tmp")
                try:
                    tmp.write_text(text, encoding="utf-8")
                    os.replace(tmp, self.file)
                    last_error = None
                    break
                except OSError as exc:  # noqa: PERF203 - 重试是有意的
                    last_error = exc
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    time.sleep(0.05 * (attempt + 1))
            if last_error is not None:
                raise last_error
        self.saved_revision = self.revision
        self.saved_signature = self.signature()

    def signature(self) -> tuple:
        """Cheap shape of the document, used to notice out-of-band edits.

        Callers that mutate ``annotations`` directly (rather than through the
        canvas) never bump :attr:`revision`; comparing this tuple as well keeps
        those writes from being skipped.
        """
        return (len(self.classes), len(self.datasets), len(self.runs),
                sum(len(v) for v in self.annotations.values()),
                sum(len(v) for v in self.predictions.values()))

    def needs_save(self) -> bool:
        """True when something changed since the last successful :meth:`save`."""
        return (self.revision != self.saved_revision
                or self.signature() != self.saved_signature)

    def stamp(self) -> tuple:
        """Cheap content version, used to key derived results (evaluation).

        Combines the mutation counter with :meth:`signature`, so an edit made
        through the canvas and an out-of-band list edit that changes the counts
        both invalidate the key.  A coordinate moved in place without touching
        ``revision`` and without changing any count would slip through — the
        same blind spot :meth:`needs_save` already accepts in exchange for not
        walking 40k boxes on every keystroke.
        """
        return (self.revision, self.signature())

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
        # A freshly loaded project already matches the file on disk, so the
        # first needs_save() must not report it as dirty.
        p.saved_revision = p.revision
        p.saved_signature = p.signature()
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
            # One unreadable label file (wrong encoding, locked, permission) must
            # not abort the whole dataset import — labels are optional extras.
            try:
                text = label_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                try:
                    text = label_file.read_text(encoding="utf-8-sig")
                except (OSError, UnicodeDecodeError):
                    continue
            for line in text.splitlines():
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


def coco_payload(images: list[str], sizes: list[tuple[int, int]],
                 boxes: list[list[tuple[int, tuple]]],
                 categories: list[dict]) -> dict:
    """Build one COCO document from plain data (no Project access).

    Kept separate from :func:`export_dataset_coco` so the export can run on a
    worker thread against a snapshot: threading the ``Project`` itself into
    another thread would race with the user still drawing boxes.
    """
    payload = {"images": [], "annotations": [], "categories": categories}
    ann_id = 1
    for image_id, (image, (width, height)) in enumerate(zip(images, sizes), start=1):
        payload["images"].append({"id": image_id, "file_name": image,
                                  "width": width, "height": height})
        for cls, bbox in boxes[image_id - 1]:
            x1, y1, x2, y2 = bbox
            payload["annotations"].append({
                "id": ann_id, "image_id": image_id,
                "category_id": cls + 1,
                "bbox": [round(x1 * width, 1), round(y1 * height, 1),
                         round((x2 - x1) * width, 1), round((y2 - y1) * height, 1)],
                "area": round((x2 - x1) * (y2 - y1) * width * height, 1),
                "iscrowd": 0,
            })
            ann_id += 1
    return payload


def write_coco(payload: dict, file: Path) -> None:
    """Write one COCO document atomically, so a crash cannot leave half a file."""
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, file)


def export_dataset_coco(project: "Project", dataset: Dataset,
                        target_dir: Path | None = None,
                        progress=None) -> dict:
    """Write per-split COCO files (train/val/test) with the manual annotations.

    ``progress(done, total, label)`` is called per image so a caller can drive a
    progress bar; the walk itself is unchanged, so this stays the one place
    that knows how a COCO file is shaped.
    """
    target = Path(target_dir) if target_dir else (project.root / "exports" / dataset.name)
    target.mkdir(parents=True, exist_ok=True)
    categories = [{"id": i + 1, "name": c["name"]}
                  for i, c in enumerate(project.classes)]
    splits = {key: names for key, names in dataset.parts.items() if names}
    if not splits:
        splits = {"all": list(dataset.images)}
    total = sum(len(names) for names in splits.values())
    done = 0
    result = {}
    for split, images in splits.items():
        sizes, boxes = [], []
        for image in images:
            path = project.image_path(dataset.id, image)
            # Header read only: turning normalised boxes into COCO pixels needs
            # width/height, not the pixels.  A full decode here cost ~16 ms per
            # image, i.e. 1.9 s of silence on a 120-image dataset.
            try:
                from imaging import image_size
                sizes.append(image_size(path))
            except Exception:  # noqa: BLE001
                sizes.append((0, 0))
            boxes.append([(a.cls, a.bbox()) for a in
                          project.annotations.get(project.key_for(dataset.id, image), [])])
            done += 1
            if progress is not None:
                progress(done, total, f"{split} · {image}")
        payload = coco_payload(images, sizes, boxes, categories)
        file = target / f"annotations_{split}.json"
        write_coco(payload, file)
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
    # 演示项目全部划入验证集：评估页一打开就有 3 张图的完整指标
    ds.split = {"train": 0, "val": 100, "test": 0}
    ds.parts = compute_parts(ds.images, ds.split, ds.id)

    for image, boxes in DEMO_GT.items():
        key = project.key_for(ds.id, image)
        if not key:
            continue
        project.annotations[key] = [
            Annotation("rect", cls, [[x1, y1], [x2, y2]]) for cls, (x1, y1, x2, y2) in boxes
        ]
        project.predictions[key] = [
            Annotation("rect", cls, [[x1, y1], [x2, y2]], score)
            for cls, (x1, y1, x2, y2), score in DEMO_PRED.get(image, [])
        ]

    project.predictions_demo = False
    project.runs = [dict(run) for run in DEMO_RUNS]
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
