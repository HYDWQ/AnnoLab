"""Image loading helpers.

PySide6 wheels shipped with some conda builds do not expose Qt's JPEG/TIFF
image plugins, so reading through OpenCV is the reliable path here.  It also
keeps decoding consistent with the models (OpenCV BGR conventions).
"""

from __future__ import annotations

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
