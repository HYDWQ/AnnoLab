# AnnoLab 优化记录

本文记录本轮性能与健壮性优化，基线提交为 `3ad0c6e`。所有数字均为本机实测
（Windows 11 x64 / RTX 4060 Laptop / Python 3.13 / PySide6 6.9.2）。

改动涉及 15 个文件，`+1321 / −230`。验证脚本在 `workspace/`（已被 `.gitignore` 忽略），
端到端测试是 `tests/smoke_test.py`，共 24 项。

## 一、主线程不再承担耗时操作

Qt 的单线程规则决定了任何超过 ~50 ms 的同步调用都会表现为界面卡顿。原先有六处
重活在主线程里跑：

| 位置 | 原状 | 现在 |
|---|---|---|
| 胶片缩略图 | 每次打开数据集都同步解码全部原图 | `ThumbWorker`（`pages/annotate.py:649`）逐张产出，配合磁盘缓存 |
| 评估计算 | 点"评估"后主线程算完再刷新 | `EvalWorker`（`pages/evaluation.py:18`） |
| YOLO 批量推理 | 整批同步推理 | 后台线程 + 逐图进度信号 |
| COCO 导出 | 逐图 `image_size()` + 写盘 | `ExportWorker`（`pages/annotate.py:680`） |
| 环境探测 | 每次进设置页都重新探 | `probe_cached()`（`inference.py:98`），页面 `showEvent` 时才探 |
| 设备枚举 | 模型页构造时同步跑 nvidia-smi | `_detect_device()`（`pages/models.py:190`）延后到页面可见 |

关窗路径也补了 `MainWindow.closeEvent`（`main.py`），逐页调用各自的 `shutdown()`，
避免 Qt 先销毁控件、线程后访问。实测窗口运行中关闭，worker 在 **0.10 s** 内停止。

## 二、能缓存就缓存

- **缩略图磁盘缓存**：`imaging.py:76 _thumb_root()` 落在
  `%LOCALAPPDATA%\AnnoLab\thumbs`（派生数据不进项目目录），`_thumb_key()`
  把路径 + mtime_ns + size + 目标尺寸一起哈希，改图就自动失效。
  实测缓存命中后胶片 **212 ms** 填满。
- **缩略图半尺寸解码**：`cv2.IMREAD_REDUCED_*`，图标只有 86×52，没必要解出 1920×1080。
- **模型缓存**：`inference.py:175 _MODEL_CACHE` 按「权重 + 设备」缓存 YOLO 实例，
  换权重时按路径淘汰旧条目，避免反复 `YOLO()` 重建。
- **评估结果缓存**：以 `project.stamp()`（revision + 签名）为键，同一份数据不重复算。
- **SAM 图像编码**：同一张图的 `processor.set_image()` 只做一次，之后每次点选
  约 50 ms；首次加载 3.45 GB 权重约 20 秒，这部分无法规避，只能移到后台。

## 三、少写盘

- **大项目紧凑 JSON**：`store.py:120-131`，标注框总数超过 2000 时用
  `separators=(",", ":")` 而非 `indent=1`。实测 40000 框 **81 ms / 2.5 MB**
  （原来 dump 一次约 15 ms、字节数 2.4 倍）。
- **跳过无变更写入**：`needs_save()`（`store.py:147`）比较 revision 与
  `signature()`，自动保存定时器空转时不再反复落盘。
- **设置防抖**：`pages/models.py:275 _store_setting` 做 400 ms 合并，
  `_flush_settings()` 在页面离开与关窗时兜底，滑块拖动不再每帧写文件。
- **尾部原子写**保留：临时文件 + `os.replace`，异常退出不会写坏 `project.json`。

## 四、修既有正确性缺陷

这些问题不是性能问题，但都会在真实使用中造成数据损坏：

1. **撤销历史跨图污染**（`canvas.py` `load()`）：切图不清 `_history`，在 B 图上
   Ctrl+Z 会把 A 图的标注拼进 B，下一次自动保存就写进磁盘。现在切图清空历史与选中。
2. **`zip` 对齐错位**（`inference.py:196 run_yolo`）：Ultralytics 跳过某张图时，
   后面所有框会整体前移一张。现在按 `res.path` 建 `alias` 映射回调用方传的字符串，
   模型没返回的图补空列表。
3. **混淆矩阵写死 4 类**（`metrics.py:152 confusion`）：改为按实际类别数动态分配，
   超出 4 类的项目原先会直接漏统计。
4. **AP 采样与曲线不一致**（`metrics.py:19 AP_POINTS=101`、`:76 _envelope`）：
   原实现用 `mrec/mpre` 分段积分，与页面上画的 PR 曲线不是同一套数；现在
   `_ap()` = 101 点包络采样的均值，曲线均值与 mAP 严格相等。`_envelope` 用
   排序 + 后缀最大值 + `bisect_left`，把原先页面最热的函数降到 O(n log n)。
   实测同一项目旧版 mAP50 = 0.8242、新版 0.8223，差异完全来自采样点数。
5. **打包缺 QtPrintSupport**（`build_exe.ps1`）：PDF 导出在独立版里会失败，
   现在补 `--hidden-import` 与 `Qt6PrintSupport.dll`，同时排除
   PyQt5/PyQt6/PySide2/tkinter/matplotlib/pandas/scipy 控制体积。

## 五、可读性与一致性

- 依赖清单补 `Pillow`：`requirements.txt` / `environment.yml`。`inference.py` 把
  cv2 的 BGR 帧交给 SAM 的 processor 时用的是 `PIL.Image`，之前是隐式依赖。
- `main.py` 在 `QApplication` 之前设 `HighDpiScaleFactorRoundingPolicy.PassThrough`，
  125%/150% 缩放下位图不再糊。
- `widgets.py` `Card.set_subtitle()`：状态副标题可以原地更新，不用重建整张卡片。

## 六、验证

```
python tests\smoke_test.py      # 24 项，全通过
python workspace\check_metrics.py
python workspace\check_filmstrip.py
python workspace\check_save.py
python workspace\check_shutdown.py
```

## 七、仍未做

- 分割掩码未参与 mAP（仍按外接框 IoU）。
- SAM 3 只支持正向点选，缺负样本点与框提示。
- 类别是项目级的，多数据集共用一套类别。
- 未集成训练模块。
- 导出只有 COCO，没有直接产出 YOLO 的 `labels/` + `data.yaml`。
