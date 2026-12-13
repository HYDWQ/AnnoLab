"""End-to-end smoke test for AnnoLab.

Run:  python tests/smoke_test.py
It uses a temporary project inside ./workspace/smoke and never touches real data.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))
TEMP = APP_DIR / "workspace" / "smoke"
os.environ["ANNOLAB_HOME"] = str(TEMP)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["YOLO_CONFIG_DIR"] = str(APP_DIR / ".ultralytics")

import cv2
import numpy as np

RESULTS: list[tuple[str, bool, str]] = []
SKIPPED: list[tuple[str, str]] = []


class Skip(Exception):
    """Raised when a case cannot run in this environment (no weights, no GPU)."""


def check(name: str, fn):
    try:
        detail = fn() or ""
    except Skip as exc:
        SKIPPED.append((name, str(exc)))
        print(f"SKIP  {name}  {exc}")
        return
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
        print(f"FAIL  {name}  {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=2)
        return
    RESULTS.append((name, True, str(detail)))
    print(f"PASS  {name}  {detail}")


def wait_for_worker(page, attr: str = "_run_worker", timeout: int = 120_000):
    """Inference runs on a QThread now, so a case must wait for it to finish."""
    worker = getattr(page, attr, None)
    if worker is None:
        raise AssertionError("没有启动后台 worker")
    if not worker.wait(timeout):
        raise AssertionError(f"{attr} 在 {timeout // 1000}s 内没有结束")
    for _ in range(20):      # let the queued done-signal reach the slot
        app.processEvents()


def make_dataset(root: Path, count: int = 3) -> Path:
    """真实街景图（含人和车），保证 YOLO 能检测到东西。"""
    root.mkdir(parents=True, exist_ok=True)
    samples = [APP_DIR / "assets" / "samples" / name
               for name in ("photo04.jpg", "photo03.jpg", "photo00.jpg")]
    for i in range(count):
        source = samples[i % len(samples)]
        if source.exists():
            shutil.copyfile(source, root / f"img{i + 1}.jpg")
        else:
            img = np.full((240, 320, 3), 245, np.uint8)
            cv2.rectangle(img, (30, 40), (120, 180), (30, 80, 220), -1)
            cv2.imwrite(str(root / f"img{i + 1}.jpg"), img)
    labels = root / "labels"
    labels.mkdir(exist_ok=True)
    for i in range(count):
        (labels / f"img{i + 1}.txt").write_text("0 0.25 0.45 0.2 0.4\n", encoding="utf-8")
    (root / "classes.txt").write_text("orange\nstem\n", encoding="utf-8")
    return root


def reset() -> None:
    if TEMP.exists():
        shutil.rmtree(TEMP, ignore_errors=True)
    TEMP.mkdir(parents=True, exist_ok=True)


reset()

# ---------------------------------------------------------------------------
# 1. store basics
# ---------------------------------------------------------------------------
import store  # noqa: E402


def t_project_basics():
    probe = make_dataset(TEMP / "src")
    project = store.Project(TEMP / "p1", "测试项目")
    project.classes = [{"name": "orange", "color": "#22C55E"}]
    ds = project.add_dataset("src", str(probe), ["img1.jpg", "img2.jpg"])
    again = project.add_dataset("src2", str(probe), ["img1.jpg"])
    assert ds.id == again.id, "重复路径应当复用同一个数据集"
    assert len(project.datasets) == 1
    project.annotations[project.key_for(ds.id, "img1.jpg")] = [
        store.Annotation("rect", 0, [[0.1, 0.2], [0.4, 0.6]])]
    project.save()
    loaded = store.Project.load(TEMP / "p1")
    assert loaded.image_count() == 2
    assert loaded.annotated_count() == 1
    return f"{loaded.image_count()} 张 / {loaded.annotated_count()} 已标注"


check("项目 保存/加载/去重", t_project_basics)


def t_scan():
    info = store.scan_folder(str(TEMP / "src"))
    assert info["format"] == "YOLO", info["format"]
    assert info["classes"] == ["orange", "stem"], info["classes"]
    assert len(info["images"]) == 3
    return f"{len(info['images'])} 图 · {info['format']}"


check("目录扫描 + 类别识别", t_scan)


def t_parts():
    images = [f"i{i}.jpg" for i in range(10)]
    parts = store.compute_parts(images, {"train": 80, "val": 15, "test": 5}, "ds1")
    flat = [name for names in parts.values() for name in names]
    assert sorted(flat) == sorted(images), "划分必须覆盖全部且不重复"
    assert len(parts["train"]) + len(parts["val"]) + len(parts["test"]) == 10
    return f"训练 {len(parts['train'])} / 验证 {len(parts['val'])} / 测试 {len(parts['test'])}"


check("训练/验证/测试 划分", t_parts)


def t_split_eval():
    import metrics as _metrics
    project = store.Project(TEMP / "split", "split")
    project.classes = [{"name": "a", "color": "#22C55E"}]
    ds = project.add_dataset("d", str(TEMP / "src"), ["img1.jpg", "img2.jpg"])
    ds.parts = {"train": ["img1.jpg"], "val": ["img2.jpg"], "test": []}
    for image in ds.images:
        project.annotations[project.key_for(ds.id, image)] = [
            store.Annotation("rect", 0, [[0.1, 0.1], [0.4, 0.4]])]
    all_result = _metrics.evaluate(project)
    val_result = _metrics.evaluate(project, split="val")
    assert all_result["images"] == 2, all_result["images"]
    assert val_result["images"] == 1, val_result["images"]
    return "全部 2 张 / 验证集 1 张"


check("按数据集划分评估", t_split_eval)


def t_parts_migration():
    project = store.Project.load(TEMP / "p1")
    data = json.loads(project.file.read_text(encoding="utf-8"))
    for item in data["datasets"]:
        item.pop("parts", None)
    project.file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    loaded = store.Project.load(TEMP / "p1")
    assert loaded.datasets and loaded.datasets[0].parts, "旧项目应自动补划分"
    return "旧项目自动补齐"


check("旧项目 自动补划分", t_parts_migration)


def t_export_splits():
    project = store.Project(TEMP / "expo", "expo")
    project.classes = [{"name": "orange", "color": "#22C55E"}]
    ds = project.add_dataset("d", str(TEMP / "src"), ["img1.jpg", "img2.jpg"])
    ds.parts = {"train": ["img1.jpg"], "val": ["img2.jpg"], "test": []}
    for image in ds.images:
        project.annotations[project.key_for(ds.id, image)] = [
            store.Annotation("rect", 0, [[0.1, 0.1], [0.5, 0.5]])]
    result = store.export_dataset_coco(project, ds, TEMP / "expo" / "out")
    assert "train" in result and "val" in result and "test" not in result
    train = json.loads(result["train"][0].read_text(encoding="utf-8"))
    val = json.loads(result["val"][0].read_text(encoding="utf-8"))
    assert len(train["images"]) == 1 and len(train["annotations"]) == 1
    assert len(val["images"]) == 1 and len(val["annotations"]) == 1
    assert train["categories"][0]["name"] == "orange"
    return f"train {len(train['images'])} / val {len(val['images'])}"


check("导出 COCO 按划分拆分", t_export_splits)


# ---------------------------------------------------------------------------
# 2. metrics
# ---------------------------------------------------------------------------
import metrics  # noqa: E402


def _project_with(preds, gts, classes=("a",)):
    p = store.Project(TEMP / "m", "m")
    p.classes = [{"name": c, "color": "#22C55E"} for c in classes]
    ds = p.add_dataset("d", str(TEMP / "src"), ["img1.jpg"])
    key = p.key_for(ds.id, "img1.jpg")
    p.annotations[key] = [store.Annotation("rect", c, [[x1, y1], [x2, y2]])
                          for c, x1, y1, x2, y2 in gts]
    p.predictions[key] = [store.Annotation("rect", c, [[x1, y1], [x2, y2]], 0.9)
                          for c, x1, y1, x2, y2 in preds]
    return p


def t_metrics_perfect():
    p = _project_with([(0, .1, .1, .4, .4)], [(0, .1, .1, .4, .4)])
    r = metrics.evaluate(p)
    assert abs(r["mAP50"] - 1) < 1e-6, r["mAP50"]
    assert abs(r["precision"] - 1) < 1e-6 and abs(r["recall"] - 1) < 1e-6
    return f"mAP={r['mAP50']:.3f}"


check("指标 完全命中", t_metrics_perfect)


def t_metrics_miss():
    p = _project_with([(0, .6, .6, .9, .9)], [(0, .1, .1, .4, .4)])
    r = metrics.evaluate(p)
    assert r["mAP50"] == 0, r["mAP50"]
    assert r["recall"] == 0
    return f"mAP={r['mAP50']:.3f}"


check("指标 完全错位", t_metrics_miss)


def t_metrics_empty():
    p = store.Project(TEMP / "empty", "empty")
    r = metrics.evaluate(p)
    assert r["mAP50"] == 0 and r["images"] == 0
    matrix, idx = metrics.confusion(p)
    assert matrix == [] and idx == []
    assert metrics.ap_range(p) == 0
    return "空项目不崩溃"


check("指标 空项目", t_metrics_empty)


def t_confusion_choice():
    p = _project_with([(0, .1, .1, .4, .4)], [(0, .1, .1, .4, .4), (1, .5, .5, .8, .8)],
                      classes=("a", "b", "unused"))
    matrix, idx = metrics.confusion(p)
    names = [p.classes[i]["name"] for i in idx]
    assert "unused" not in names, names
    return "只统计有 GT 的类别"


check("混淆矩阵 类别选择", t_confusion_choice)


# ---------------------------------------------------------------------------
# 3. UI construction
# ---------------------------------------------------------------------------
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import main  # noqa: E402

QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)

app = main.create_app()


def build_window():
    project = store.Project.load(TEMP / "p1")
    win = main.MainWindow(project)
    win.resize(1280, 800)
    for index in range(6):
        win.navigate(index)
        app.processEvents()
    return win


window = None


def t_window():
    global window
    window = build_window()
    assert window.stack.count() == 6
    return "六页均可构建"


check("主窗口 六页构建", t_window)


def t_dataset_import():
    global window
    page = window.pages[1]
    page.scan(str(TEMP / "src"))
    page.do_import()
    page.scan(str(TEMP / "src"))
    page.do_import()
    assert len(window.project.datasets) == 1, len(window.project.datasets)
    return "重复导入不产生重复数据集"


check("数据集 导入/去重", t_dataset_import)


def t_class_merge():
    """导入带类别的数据集时，不应清空其它数据集已有的类别。"""
    page = window.pages[1]
    window.project.classes.append({"name": "keepme", "color": "#3B82F6"})
    page.scan(str(TEMP / "src"))
    page.do_import()
    names = [c["name"] for c in window.project.classes]
    assert "keepme" in names, names
    return "类别合并而非覆盖"


check("数据集 导入保留已有类别", t_class_merge)


def t_import_coco():
    root = TEMP / "coco"
    (root / "images").mkdir(parents=True, exist_ok=True)
    for i in (1, 2):
        shutil.copyfile(APP_DIR / "assets" / "samples" / "photo04.jpg",
                        root / "images" / f"c{i}.jpg")
    payload = {
        "images": [{"id": 1, "file_name": "images/c1.jpg", "width": 1100, "height": 733},
                   {"id": 2, "file_name": "images/c2.jpg", "width": 1100, "height": 733}],
        "categories": [{"id": 1, "name": "orange"}, {"id": 2, "name": "leaf"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                         "bbox": [100, 120, 200, 180]},
                        {"id": 2, "image_id": 2, "category_id": 2,
                         "bbox": [300, 200, 120, 90]}],
    }
    (root / "annotations.json").write_text(json.dumps(payload), encoding="utf-8")
    page = window.pages[1]
    page.scan(str(root))
    page.do_import()
    dataset = window.project.find_dataset_by_path(str(root))
    assert dataset is not None
    count = sum(len(window.project.annotations.get(window.project.key_for(dataset.id, img), []))
                for img in dataset.images)
    assert count == 2, count
    page.scan(str(root))
    page.do_import()   # 再导入一次，不应重复添加标注
    count2 = sum(len(window.project.annotations.get(window.project.key_for(dataset.id, img), []))
                 for img in dataset.images)
    assert count2 == count, f"{count} -> {count2}"
    return f"{count} 个标注，重复导入不累加"


check("导入 COCO 标注", t_import_coco)


def t_import_yolo():
    root = TEMP / "yolo"
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    for i in (1, 2):
        shutil.copyfile(APP_DIR / "assets" / "samples" / "photo03.jpg",
                        root / "images" / f"y{i}.jpg")
        (root / "labels" / f"y{i}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n", encoding="utf-8")
    (root / "classes.txt").write_text("orange\nleaf\n", encoding="utf-8")
    page = window.pages[1]
    page.scan(str(root))
    page.do_import()
    dataset = window.project.find_dataset_by_path(str(root))
    assert dataset is not None
    count = sum(len(window.project.annotations.get(window.project.key_for(dataset.id, img), []))
                for img in dataset.images)
    assert count == 4, count
    return f"{count} 个标注"


check("导入 YOLO 标注", t_import_yolo)


def t_undo():
    page = window.pages[2]
    page.reload()
    page.load_image(0)
    canvas = page.canvas
    before = len(canvas.annotations())
    canvas._snapshot()
    canvas.annotations().append(store.Annotation("rect", 0, [[0.2, 0.2], [0.4, 0.4]]))
    assert len(canvas.annotations()) == before + 1
    assert canvas.undo() is True
    assert len(canvas.annotations()) == before
    return "撤销可用"


check("标注 撤销", t_undo)


def t_annotate_basic():
    page = window.pages[2]
    page.reload()
    if page.dataset is None:
        raise AssertionError("没有数据集")
    page.load_image(0)
    before = len(page.canvas.annotations())
    page.canvas.annotations().append(store.Annotation("rect", 0, [[0.1, 0.1], [0.3, 0.3]]))
    page._update_counts()
    page.save_current()
    loaded = store.Project.load(TEMP / "p1")
    total = sum(len(v) for v in loaded.annotations.values())
    assert total >= before + 1, total
    return f"标注 {before} → {before + 1}"


check("标注 添加/保存", t_annotate_basic)


def t_class_delete():
    page = window.pages[2]
    page.reload()
    classes_before = len(window.project.classes)
    while len(window.project.classes) > 1:
        page._delete_class(len(window.project.classes) - 1)
    assert len(window.project.classes) == 1, len(window.project.classes)
    page._delete_class(0)   # 不允许删到 0
    assert len(window.project.classes) == 1
    return f"类别 {classes_before} → 1（最后一个删不掉）"


check("标注 删除类别", t_class_delete)


def t_sam():
    import inference
    ok, reason = inference.sam_available()
    if not ok:
        raise Skip(reason)
    weights = inference.MODELS_DIR / "sam3.pt"
    if not weights.exists():
        raise Skip("没有 SAM 权重")
    image = TEMP / "src" / "img1.jpg"
    polys = inference.segment_at_point(str(weights), str(image), (0.25, 0.45),
                                       "cuda" if inference.probe()["cuda"] else "cpu")
    assert polys and len(polys[0]["points"]) >= 3
    return f"{len(polys[0]['points'])} 个顶点"


check("SAM 点选分割", t_sam)


def t_inference():
    page = window.pages[3]
    weights = APP_DIR / "models" / "yolov8n.pt"
    if not weights.exists():
        raise Skip("没有 YOLO 权重")
    page.select_weight(str(weights))
    page.dataset_combo.setCurrentIndex(0)
    page.run_inference(auto_convert=False)
    wait_for_worker(page)
    total = sum(len(v) for v in window.project.predictions.values())
    assert total > 0, "推理没有写入结果"
    return f"{total} 个预测"


check("YOLO 推理", t_inference)


def t_export_coco():
    page = window.pages[3]
    page.export_coco()
    files = list((TEMP / "p1" / "exports").glob("*.json"))
    assert files, "没有导出文件"
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["images"] and "annotations" in data
    return f"{len(data['annotations'])} 条"


check("导出 COCO", t_export_coco)


def t_eval_pdf():
    page = window.pages[4]
    page.refresh()
    target = TEMP / "report.pdf"
    QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(target), "PDF (*.pdf)"))
    page.export_pdf()
    assert target.exists() and target.stat().st_size > 1000
    return f"{target.stat().st_size // 1024} KB"


check("评估 导出 PDF", t_eval_pdf)


def t_env_export():
    page = window.pages[5]
    page.refresh()
    path = page.project.root / "environment.yml"
    from inference import export_environment
    export_environment(page.project.root)
    assert path.exists()
    return path.name


check("环境 导出 environment.yml", t_env_export)


def t_delete_dataset():
    page = window.pages[2]
    while window.project.datasets:
        page.reload()
        page._delete_dataset()
    assert len(window.project.datasets) == 0
    page.reload()  # 没有数据集时不应崩溃
    window.pages[3].refresh()
    window.pages[4].refresh()
    window.navigate(0)
    return "删除全部数据集后各页仍可用"


check("数据集 删除（最后一个）", t_delete_dataset)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
failed = [r for r in RESULTS if not r[1]]
skipped = SKIPPED
print("\n" + "=" * 60)
print(f"共 {len(RESULTS) + len(skipped)} 项，通过 {len(RESULTS) - len(failed)}，"
      f"失败 {len(failed)}，跳过 {len(skipped)}")
for name, ok, detail in failed:
    print(f"  FAIL {name}: {detail}")
for name, reason in skipped:
    print(f"  SKIP {name}: {reason}")
sys.exit(1 if failed else 0)
