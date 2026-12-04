"""Model backends: environment probing and YOLO / SAM adapters.

No weights ship with AnnoLab.  The user points the app at a local ``.pt`` /
``.onnx`` file (``annolab/models`` by default); everything degrades
gracefully when the corresponding package is not installed.

The Ultralytics source can also live in ``third_party/ultralytics-main`` next
to the project — it is added to ``sys.path`` on demand so the app works before
``pip install ultralytics`` has run.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from store import Annotation

ROOT = Path(__file__).resolve().parent
# When PyInstaller freezes the app the code sits in ``_internal/`` but users
# drop their weights next to ``AnnoLab.exe``, so prefer that folder.
APP_HOME = (Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False) else ROOT)
MODELS_DIR = APP_HOME / "models"
VENDOR_DIRS = [
    ROOT.parent / "third_party" / "ultralytics-main",
    ROOT / "third_party" / "ultralytics-main",
]
def _conda_candidates() -> list[Path]:
    """Look for conda the way a shell would, then fall back to the usual spots.

    ``ANNOLAB_CONDA`` wins over everything, so a machine with an exotic install
    (mamba, micromamba, a drive letter other than C:) only needs one variable.
    Before the guesses, the running interpreter is asked where its own conda
    lives — that is exact, and it is how a working setup is found with no
    configuration at all.
    """
    found: list[Path] = []
    override = os.environ.get("ANNOLAB_CONDA") or os.environ.get("CONDA_EXE")
    if override:
        found.append(Path(override))
    for prefix in (sys.prefix, getattr(sys, "base_prefix", sys.prefix)):
        base = Path(prefix)
        for rel in ("Scripts/conda.exe", "condabin/conda.bat", "bin/conda"):
            found.append(base / rel)
        # envs/<name> -> the root that owns it
        if base.parent.name.lower() == "envs":
            found.append(base.parent.parent / "Scripts" / "conda.exe")
            found.append(base.parent.parent / "bin" / "conda")
    for name in ("conda", "conda.exe", "micromamba", "micromamba.exe"):
        which = shutil.which(name)
        if which:
            found.append(Path(which))
    home = Path.home()
    found += [
        Path("C:/ProgramData/anaconda3/Scripts/conda.exe"),
        Path("C:/ProgramData/miniconda3/Scripts/conda.exe"),
        home / "anaconda3" / "Scripts" / "conda.exe",
        home / "miniconda3" / "Scripts" / "conda.exe",
        home / "miniforge3" / "Scripts" / "conda.exe",
        home / "mambaforge" / "Scripts" / "conda.exe",
        Path("/opt/conda/bin/conda"),
        Path("/usr/local/bin/conda"),
    ]
    seen, unique = set(), []
    for path in found:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def prepare_environment() -> None:
    """Make Ultralytics work from a read-only app folder."""
    config_dir = APP_HOME / ".ultralytics"
    try:
        config_dir.mkdir(exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    except OSError:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(APP_HOME / "workspace" / ".ultralytics"))
    if importlib.util.find_spec("ultralytics") is None:
        for vendor in VENDOR_DIRS:
            if (vendor / "ultralytics").is_dir():
                sys.path.insert(0, str(vendor))
                break


def probe() -> dict:
    prepare_environment()
    info = {
        "python": platform.python_version(),
        "prefix": sys.prefix,
        "torch": None,
        "cuda": False,
        "gpu": "",
        "ultralytics": None,
        "sam": None,
        "opencv": None,
        "vendor": "",
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    for key, module in (("ultralytics", "ultralytics"), ("opencv", "cv2")):
        try:
            info[key] = _module_version(module)
        except Exception:
            pass
    sam_ok, _reason = sam_available()
    info["sam"] = "sam3" if sam_ok else None
    for vendor in VENDOR_DIRS:
        if (vendor / "ultralytics").is_dir():
            info["vendor"] = str(vendor)
            break
    return info


def _module_version(name: str) -> str | None:
    prepare_environment()
    if importlib.util.find_spec(name) is None:
        return None
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "已安装")
    except Exception:
        return "已安装"


def list_weights(directory: Path | None = None) -> list[Path]:
    directory = directory or MODELS_DIR
    if not directory.exists():
        return []
    return sorted([p for p in directory.iterdir()
                   if p.is_file() and p.suffix.lower() in {".pt", ".onnx", ".pth"}])


class BackendUnavailable(RuntimeError):
    pass


def run_yolo(weights: str, images: list[str], conf: float = 0.35,
             iou: float = 0.5, device: str = "cpu") -> dict:
    """Run Ultralytics YOLO; returns ``{image_path: [{name, score, box}]}``."""
    prepare_environment()
    if importlib.util.find_spec("ultralytics") is None:
        raise BackendUnavailable(
            "未检测到 ultralytics。请把 ultralytics 源码放到 third_party/，"
            "或执行：pip install ultralytics")
    if not Path(weights).exists():
        raise BackendUnavailable(f"权重文件不存在：{weights}")
    from ultralytics import YOLO  # type: ignore

    model = YOLO(weights)
    results = model.predict(images, conf=conf, iou=iou, device=device, verbose=False)
    out: dict[str, list[dict]] = {}
    for path, res in zip(images, results):
        h, w = res.orig_shape
        dets: list[dict] = []
        boxes = getattr(res, "boxes", None)
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                dets.append({
                    "name": str(res.names[int(box.cls[0].item())]),
                    "score": float(box.conf[0].item()),
                    "box": [[x1 / w, y1 / h], [x2 / w, y2 / h]],
                })
        out[path] = dets
    return out


def run_sam(weights: str, images: list[str], device: str = "cuda:0") -> dict:
    if importlib.util.find_spec("sam3") is None:
        raise BackendUnavailable(
            "未检测到 SAM 3。请安装 sam3（pip install sam3）后，再指定权重文件。")
    raise BackendUnavailable("批量推理暂只支持 YOLO；SAM 请在「标注」页用提示点分割。")


# ---------------------------------------------------------------------------
# SAM 3 point-prompt segmentation
# ---------------------------------------------------------------------------
# SAM 3 ships as the ``sam3`` package (``pip install sam3``); a vendored copy
# with its dependencies lives in ``third_party/sam3`` so the app also works
# offline.  Click-to-segment builds the image model with
# ``enable_inst_interactivity=True``: the heavy image encoder runs once per
# picture (``Sam3Processor.set_image``) and every click is a cheap
# ``model.predict_inst`` on those cached embeddings.
SAM_VENDOR = [ROOT.parent / "third_party" / "sam3",
              ROOT / "third_party" / "sam3",
              ROOT.parent / "third_party" / "segment-anything-3-main",
              ROOT / "third_party" / "segment-anything-3-main"]
SAM_MARKERS = ("sam3", "sam 3")
# SAM 3 tokenises its text prompts with a CLIP BPE vocabulary that the PyPI
# wheel does not ship, so we keep a copy next to the app.
SAM_BPE_NAME = "bpe_simple_vocab_16e6.txt.gz"
SAM_ASSET_DIRS = [ROOT / "third_party" / "sam3-assets",
                  ROOT.parent / "third_party" / "sam3-assets"]
_SAM_STATE = {"key": None, "model": None, "processor": None,
              "image": None, "state": None}


def _prepare_sam() -> None:
    if importlib.util.find_spec("sam3") is not None:
        return
    for vendor in SAM_VENDOR:
        if (vendor / "sam3").is_dir():
            sys.path.insert(0, str(vendor))
            return


def sam_available() -> tuple[bool, str]:
    _prepare_sam()
    if importlib.util.find_spec("sam3") is None:
        return False, ("未找到 SAM 3（执行 pip install sam3，"
                       "或把源码放到 third_party/sam3）")
    for module in ("torch", "cv2", "iopath", "timm"):
        if importlib.util.find_spec(module) is None:
            return False, f"缺少依赖：{module}"
    if _sam_bpe_path() is None:
        return False, f"缺少 SAM 3 词表 {SAM_BPE_NAME}（应放在 third_party/sam3-assets/）"
    return True, ""


def _sam_bpe_path() -> str | None:
    """Locate the CLIP BPE vocabulary SAM 3 needs for text prompts."""
    for folder in SAM_ASSET_DIRS:
        candidate = folder / SAM_BPE_NAME
        if candidate.exists():
            return str(candidate)
    spec = importlib.util.find_spec("sam3")
    if spec and spec.origin:
        base = Path(spec.origin).parent
        for candidate in (base / "assets" / SAM_BPE_NAME,
                          base.parent / "assets" / SAM_BPE_NAME):
            if candidate.exists():
                return str(candidate)
    return None


def is_sam_weight(path: str) -> bool:
    """True when the file name looks like a SAM 3 checkpoint."""
    name = Path(path).name.lower()
    return any(marker in name for marker in SAM_MARKERS)


def _sam_device(device: str) -> str:
    """SAM 3 only understands ``cuda`` / ``cpu``, not ``cuda:0``."""
    return "cuda" if str(device).lower().startswith("cuda") else "cpu"


def _sam_model(weights: str, device: str):
    """Build (and cache) the SAM 3 image model plus its prompt processor."""
    _prepare_sam()
    dev = _sam_device(device)
    key = (str(Path(weights).resolve()), dev)
    if _SAM_STATE["key"] != key:
        from sam3.model_builder import build_sam3_image_model  # type: ignore
        from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore

        kwargs = {}
        bpe = _sam_bpe_path()
        if bpe:
            kwargs["bpe_path"] = bpe
        model = build_sam3_image_model(
            checkpoint_path=str(weights), device=dev, load_from_HF=False,
            enable_inst_interactivity=True, **kwargs)
        if getattr(model, "inst_interactive_predictor", None) is None:
            raise BackendUnavailable(
                "SAM 3 没有启用交互分割分支（enable_inst_interactivity）")
        _SAM_STATE.update(key=key, model=model,
                          processor=Sam3Processor(model, device=dev),
                          image=None, state=None)
    return _SAM_STATE["model"], _SAM_STATE["processor"]


def segment_at_point(weights: str, image_path: str, point: tuple[float, float],
                     device: str = "cuda") -> list[dict]:
    """Return polygons (normalized) for a point prompt on one image."""
    ok, reason = sam_available()
    if not ok:
        raise BackendUnavailable(reason or "SAM 3 不可用")
    if not Path(weights).exists():
        raise BackendUnavailable(f"SAM 权重不存在：{weights}")
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    model, processor = _sam_model(weights, device)
    image = cv2.imread(str(image_path))
    if image is None:
        raise BackendUnavailable(f"无法读取图像：{image_path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_key = str(Path(image_path).resolve())
    if _SAM_STATE["image"] != image_key:
        from PIL import Image  # noqa: PLC0415 - Pillow ships with torchvision

        _SAM_STATE["state"] = processor.set_image(Image.fromarray(rgb))
        _SAM_STATE["image"] = image_key

    height, width = image.shape[:2]
    # ``normalize_coords=True`` means "these are absolute pixels, divide them by
    # the image size" — the docstring of transform_coords says the same.
    px = np.array([[float(point[0]) * width, float(point[1]) * height]])
    masks, scores, _ = model.predict_inst(
        _SAM_STATE["state"], point_coords=px, point_labels=np.array([1]),
        multimask_output=True, normalize_coords=True)
    for mask, score in zip(masks, scores):
        polygons = _mask_polygons(mask, width, height, float(score), min_area=30.0)
        if polygons:
            return polygons[:1]
    return []


def _mask_polygons(mask, width: int, height: int, score: float,
                   min_area: float = 40.0) -> list[dict]:
    """Largest external contour of one binary mask, as a normalised polygon."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if mask_u8.ndim != 2 or mask_u8.sum() == 0:
        return []
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area <= best_area:
            continue
        eps = 0.004 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        best, best_area = approx, area
    if best is None:
        return []
    return [{
        "points": [[float(x) / width, float(y) / height] for x, y in best],
        "score": float(score),
        "area": best_area,
    }]


def segment_by_text(weights: str, image_path: str, prompts: list[str],
                    device: str = "cuda", conf: float = 0.5) -> list[dict]:
    """Run SAM 3 text prompts over one image and return instance polygons.

    ``prompts`` are concept names (usually the project class names).  Each
    returned item is ``{"name": prompt, "points": [[x, y], ...], "score": s}``
    with normalised coordinates.
    """
    ok, reason = sam_available()
    if not ok:
        raise BackendUnavailable(reason or "SAM 3 不可用")
    if not Path(weights).exists():
        raise BackendUnavailable(f"SAM 权重不存在：{weights}")
    prompts = [str(p).strip() for p in prompts if str(p).strip()]
    if not prompts:
        return []
    import cv2  # type: ignore
    from PIL import Image  # noqa: PLC0415 - Pillow ships with torchvision

    model, processor = _sam_model(weights, device)
    image = cv2.imread(str(image_path))
    if image is None:
        raise BackendUnavailable(f"无法读取图像：{image_path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_key = str(Path(image_path).resolve())
    if _SAM_STATE["image"] != image_key:
        _SAM_STATE["state"] = processor.set_image(Image.fromarray(rgb))
        _SAM_STATE["image"] = image_key
    state = _SAM_STATE["state"]
    height, width = image.shape[:2]
    min_area = max(40.0, width * height * 0.0004)

    results: list[dict] = []
    processor.confidence_threshold = float(conf)
    for prompt in prompts:
        try:
            out = processor.set_text_prompt(prompt, state)
        except Exception as exc:  # noqa: BLE001 - one concept may fail, keep going
            raise BackendUnavailable(f"文本提示「{prompt}」失败：{exc}") from exc
        masks = out.get("masks")
        scores = out.get("scores")
        if masks is None or scores is None:
            continue
        for mask, score in zip(masks, scores):
            polygons = _mask_polygons(_to_numpy(mask), width, height,
                                      float(_to_numpy(score)), min_area=min_area)
            for polygon in polygons:
                polygon["name"] = prompt
                results.append(polygon)
    return results


def _to_numpy(value):
    """torch tensor / numpy scalar / python float -> numpy array or float."""
    import numpy as np  # type: ignore

    if hasattr(value, "detach"):
        array = value.detach().float().cpu().numpy()
        return array.squeeze() if array.ndim > 2 else array
    return np.asarray(value)


def conda_path() -> Path | None:
    return next((c for c in _conda_candidates() if c.exists()), None)


def conda_envs() -> list[str]:
    conda = conda_path()
    if not conda:
        return []
    try:
        proc = subprocess.run([str(conda), "env", "list"], capture_output=True,
                              text=True, timeout=20)
        names = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            names.append(line.split()[-1])
        return names
    except Exception:
        return []


def export_environment(project_root: Path) -> Path:
    target = project_root / "environment.yml"
    target.write_text(
        "name: annolab\n"
        "channels:\n  - conda-forge\n  - defaults\n"
        "dependencies:\n"
        "  - python=3.10\n"
        "  - pip\n"
        "  - pip:\n"
        "      - PySide6>=6.6\n"
        "      - opencv-python>=4.9\n"
        "      - numpy>=1.26\n"
        "      - ultralytics>=8.2\n",
        encoding="utf-8")
    return target
