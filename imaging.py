"""Image loading helpers.

PySide6 wheels shipped with some conda builds do not expose Qt's JPEG/TIFF
image plugins, so reading through OpenCV is the reliable path here.  It also
keeps decoding consistent with the models (OpenCV BGR conventions).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap


def read_qimage(path: str | Path) -> QImage | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        image = None
    if image is None:
        return None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    fmt = QImage.Format_RGBA8888 if image.shape[2] == 4 else QImage.Format_RGB888
    return QImage(image.data, width, height, image.strides[0], fmt).copy()


def read_pixmap(path: str | Path) -> QPixmap:
    image = read_qimage(path)
    return QPixmap.fromImage(image) if image is not None else QPixmap()


def image_size(path: str | Path) -> tuple[int, int]:
    """Pixel size without decoding the pixels.

    Exports only need width/height to turn normalised boxes into COCO pixels,
    but they used to call :func:`read_qimage`, i.e. a full 1080p decode per
    image (~16-21 ms).  A JPEG header carries its dimensions, and Pillow reads
    just that — 0.44 ms here, 30-45x faster, and it never fails on a truncated
    file that OpenCV would choke on (returns ``(0, 0)`` instead).
    """
    try:
        from PIL import Image
        with Image.open(str(path)) as handle:
            return int(handle.size[0]), int(handle.size[1])
    except Exception:  # noqa: BLE001 - corrupt/unsupported file
        pass
    try:
        image = read_qimage(path)
        if image is not None:
            return image.width(), image.height()
    except Exception:  # noqa: BLE001
        pass
    return 0, 0


# -- filmstrip thumbnails ---------------------------------------------------
_THUMB_ROOT: Path | None = None


def _thumb_root() -> Path:
    """Where decoded thumbnails are cached between runs.

    The filmstrip re-asks for every thumbnail whenever a dataset is opened, so
    decoding full 1920x1080 JPEGs for 86x52 icons is the single most expensive
    thing this page does.  Thumbnails are derived data, so they go under the
    user cache directory, never inside the project folder.
    """
    global _THUMB_ROOT
    if _THUMB_ROOT is None:
        base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
        _THUMB_ROOT = Path(base) / "AnnoLab" / "thumbs"
    return _THUMB_ROOT


def _thumb_key(path: Path, width: int, height: int) -> str:
    """Cache key: the picture's identity *and* its pixel size.

    mtime and size are folded in so an edited or replaced file misses the cache
    instead of showing a stale thumbnail forever.
    """
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}|{width}x{height}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def read_thumb(path: str | Path, width: int, height: int) -> QPixmap:
    """A ``width x height`` centre-cropped thumbnail, decoded at half size.

    Cache hits cost a small decode instead of a full JPEG decode, which is what
    keeps re-opening a 1000-image dataset responsive.
    """
    image = thumb_image(path, width, height)
    return QPixmap.fromImage(image) if image is not None else QPixmap()


def thumb_image(path: str | Path, width: int, height: int) -> QImage | None:
    """Like :func:`read_thumb` but returns a QImage, so a worker thread may call
    it (QPixmap may only be touched from the GUI thread)."""
    path = Path(path)
    if not path.is_file() or width <= 0 or height <= 0:
        return None
    cache = None
    try:
        cache = _thumb_root() / _thumb_key(path, width, height)
        if cache.is_file():
            hit = cv2.imdecode(np.fromfile(str(cache), dtype=np.uint8),
                               cv2.IMREAD_COLOR)
            if hit is not None:
                return _qimage_from_bgr(hit)
    except Exception:
        cache = None

    # Half-size decode is already ~3x faster than full size and still above
    # the target icon size, so the extra resize stays cheap.
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_REDUCED_COLOR_2)
    except Exception:
        image = None
    if image is None:
        return None
    image = _cover(image, width, height)
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if ok:
                cache.write_bytes(buf.tobytes())
        except OSError:
            pass
    return _qimage_from_bgr(image)



def _cover(image, width: int, height: int):
    """Scale to fill then centre-crop — the ``KeepAspectRatioByExpanding`` look."""
    h, w = image.shape[:2]
    scale = max(width / w, height / h)
    resized = cv2.resize(image, (max(1, int(round(w * scale))),
                                max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    rh, rw = resized.shape[:2]
    top = max(0, (rh - height) // 2)
    left = max(0, (rw - width) // 2)
    return np.ascontiguousarray(resized[top:top + height, left:left + width])


def _qimage_from_bgr(image) -> QImage:
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0],
                  QImage.Format_RGB888).copy()


def _pixmap_from_bgr(image) -> QPixmap:
    return QPixmap.fromImage(_qimage_from_bgr(image))
