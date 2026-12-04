# AnnoLab · 图像标注与分割工作台

一个界面简洁的桌面工具，面向**图像标注**与**实例分割**任务：批量导入数据集、手动标注（矩形 / 多边形）、
加载 YOLO / SAM 等模型做推理、查看标注与分割结果，并给出 mAP、Precision、Recall 等评估指标。

程序本身**不内置任何模型权重**——权重请自行从 GitHub / 官方渠道下载，放到 `models/` 目录，或在界面里指定路径。

## 界面

![工作台](docs/screenshots/01-dashboard.png)

| 页面 | 作用 |
| --- | --- |
| 工作台 | 数据量、标注进度、模型数、平均 mAP；快速开始与最近任务 |
| 数据集 | 选择目录自动扫描图像 / 标注文件，按比例划分训练/验证/测试后导入 |
| 标注 | 矩形、多边形、画笔；类别管理、图层列表、缩略图翻图、自动保存 |
| 模型与权重 | 选择权重、设置置信度 / NMS / 设备、批量推理、结果预览 |
| 评估报告 | mAP@50、mAP@50-95、P/R/F1、PR 曲线、混淆矩阵、每类指标 |
| 设置 | conda 环境与依赖检查、导出 environment.yml、打包分发说明 |

其余截图见 `docs/screenshots/`。

## 快速开始

```bash
git clone https://github.com/HYDWQ/AnnoLab.git
cd AnnoLab
```

> 仓库只含源码：模型权重（`models/`，含 3.45 GB 的 `sam3.pt`）和第三方运行时
> （`third_party/`，ultralytics / sam3 等解包代码）都没有上传，按下面的步骤自己装。

## 环境（Anaconda）

```powershell
# 换成你自己的 Anaconda 路径
conda create -n annolab python=3.10 -y
conda run -n annolab python -m pip install -r requirements.txt
```

也可以直接 `conda env create -f environment.yml`。

需要 YOLO / SAM 推理时再补装（体积较大，纯标注不需要）：

```powershell
conda run -n annolab python -m pip install ultralytics sam3
```

程序启动时会自动把 `third_party/ultralytics-main`、`third_party/sam3` 加入
`sys.path`——如果你习惯把解包版源码放在那里，就不必 pip install。

## 启动

```powershell
conda run -n annolab python main.py
```

Windows 上也可以双击 `start.bat`（脚本里的 conda 路径改成自己的即可）。

首次启动会在 `%USERPROFILE%\AnnoLabProjects\demo` 生成一个演示项目（3 张街景图 + 已核对的标注与
yolov8n 真实推理结果），方便先看界面。删除该目录即可重新生成。

> 想换项目目录，设置环境变量 `ANNOLAB_HOME` 指到别处即可。

## 使用流程

1. **导入**：数据集 → 选择文件夹 → 自动识别图像数量与标注格式（COCO / YOLO）→ 调整划分比例 → 开始导入。
2. **标注**：标注 → 选择工具（矩形/多边形）→ 在图上拖动或逐点点击（双击闭合）→ 切换类别 → 自动保存。
3. **SAM 3 点选分割**：标注 → 选工具栏第 4 个「魔棒」→ 在目标物体上点一下 →
   SAM 3 生成掩码并转成多边形，自动加入当前类别（右下角状态栏显示顶点数与置信度）。
   第一次点击要加载 3.45 GB 权重（约 10–30 秒），之后同一张图上的点选是毫秒级。
4. **推理**：模型与权重 → 导入本地权重（`.pt` / `.onnx`）→ 设置阈值与设备 → 开始批量推理 → 结果写入项目。
   模型库行尾的垃圾桶按钮可以删除 `models/` 里的本地权重（会二次确认，删除后不可恢复）。
5. **自动分割（SAM 3）**：模型与权重 → 选中 SAM 3 → 点「自动分割」→ 用项目类别名作为文本提示
   （`person`、`car`…）逐张生成多边形，直接写入标注；检测多少个由「置信度阈值」控制，
   重复框（与已有标注重叠 > 0.75）会自动跳过。耗时约每张 5–10 秒（GPU）。
6. **评估**：评估报告 → 查看 mAP / P / R、PR 曲线、混淆矩阵与每类指标，拖动 IoU 阈值实时重算。

> SAM 3 需要 `pip install sam3`（官方包，依赖 `timm` / `iopath` / `ftfy` / `einops` /
> `pycocotools`）。权重 `sam3.pt` 在 Hugging Face 上是**受控模型**，下载方法见
> [获取 SAM 3 权重](#获取-sam-3-权重)。按钮不显示掩码时先看「设置」页的 SAM 状态。
> 没装 sam3 / 没放权重时点选会提示「未找到 SAM 3」，其余功能不受影响。


## 权重放置

```
annolab/
└── models/            # 自己下载的权重放这里
    ├── yolov8n.pt
    ├── yolov8s-seg.pt
    ├── yolov8m-seg.pt
    └── sam3.pt        # SAM 3（需在 Hugging Face 申请授权）
```

支持的格式：Ultralytics `.pt`、`.onnx`；SAM 权重为 `sam3.pt`，需额外 `pip install sam3`
（当前版本 SAM 不做按框批量推理，但支持「自动分割」的文本提示批量出掩码和标注页点选）。

## 获取 SAM 3 权重

`sam3.pt` 不随仓库分发（3.45 GB，超出 GitHub 限制），按下面任一来源下载后放进 `models/`。

`sam3.pt` 是 3.45 GB 的单个文件，有两处来源，**内容完全相同**：

| 来源 | 是否需要账号 | 速度（本机实测） |
| --- | --- | --- |
| **ModelScope**（推荐）<https://www.modelscope.cn/models/facebook/sam3> | 不需要 | ~7 MB/s（国内 CDN） |
| Hugging Face（官方，gated）<https://huggingface.co/facebook/sam3> | 需同意协议 + token | ~0.3 MB/s |

两边的文件都是 **3,450,062,241 字节**，SHA-256 均为
`9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`。
项目脚本会用这个哈希校验，下完即可确认与官方完全一致。

### 方法 A：ModelScope（无需 token）

```powershell
# 在仓库根目录执行
python tools\fetch_sam3.py                    # 默认就选 ModelScope
python tools\fetch_sam3.py --source modelscope --check
```

也可以浏览器打开 <https://www.modelscope.cn/models/facebook/sam3/files>，
下载 `sam3.pt` 后放进 `models\`。

### 方法 B：官方 Hugging Face（需授权）

1. **申请权限**：登录 <https://huggingface.co/facebook/sam3>，点
   *Agree and access repository*，同意 SAM License。提交后通常立即生效；
   若页面显示 *Your request ... is pending*，等审批通过再继续。
2. **建 token**：<https://huggingface.co/settings/tokens> → *New token* →
   权限选 **Read** → 复制 `hf_...`。
3. **下载**：

```powershell
$env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"
python tools\fetch_sam3.py --source hf
python tools\fetch_sam3.py --source hf --check    # 只验证权限
```

> 脚本只用标准库（不依赖 huggingface_hub），支持 `.part` 断点续传；
> `--source auto`（默认）会先试 ModelScope，失败再走 HF。
> HF 访问不稳时可加 `--endpoint https://hf-mirror.com`（仍要 token）。
>
> 运行 SAM 3 还需要代码依赖：`pip install sam3`。PyPI 的 wheel **不含词表文件**，
> 需要自己把 `bpe_simple_vocab_16e6.txt.gz` 放到 `third_party/sam3-assets/`，
> `inference.py` 会自动把它作为 `bpe_path` 传给模型。

### 仓库里有什么 / 缺什么

仓库只提交源码（约 3.6 MB）。下面这些体积大或在本地生成的东西都在 `.gitignore` 里，需要自己准备：

| 路径 | 内容 | 怎么拿到 |
| --- | --- | --- |
| `models/` | YOLO / SAM 3 权重 | 见上一节；`yolov8n.pt` 等可在「模型与权重」页下载或从 Ultralytics Releases 取 |
| `third_party/ultralytics-main/` | Ultralytics 8.4.183 解包源码 | `pip install ultralytics`（推荐），或自己解包放这里 |
| `third_party/sam3/` | SAM 3 运行时（`sam3` + `timm` / `ftfy` / `einops` / `pycocotools` 等） | `pip install sam3`，或把解包版放这里 |
| `third_party/sam3-assets/` | SAM 3 词表 `bpe_simple_vocab_16e6.txt.gz`（1.3 MB） | PyPI 包没带，需从 SAM 3 仓库取 `clip/bpe_simple_vocab_16e6.txt.gz` 放到这里，否则建不起模型 |
| `workspace/`、`build/`、`dist/`、`release/` | 运行期项目、打包产物 | 运行时自动生成 / 用 `build_exe.ps1` 重新打包 |

`inference.py` 找不到 `third_party/*` 时会退回已安装的 pip 包，所以只 `pip install` 也能跑推理。

> 两个 `-seg` 权重来自 Ultralytics 官方 GitHub Releases（v8.3.0），可直接用于实例分割推理；
> 程序本身不内置任何权重，`models/` 下的文件都可以在「模型与权重」页用垃圾桶删除。
> 删除后想恢复：`yolov8s-seg.pt` / `yolov8m-seg.pt` 见
> https://github.com/ultralytics/assets/releases/tag/v8.3.0 。

推理时按**类别名**映射到项目类别：模型输出里项目没有的类别（如 umbrella、truck）会被跳过并计数。


## 打包分发

```powershell
powershell -ExecutionPolicy Bypass -File build_exe.ps1
# 产物：dist\AnnoLab\AnnoLab.exe（整目录拷贝到目标机器即可运行）
```

打包脚本会自己找 conda（环境变量 `ANNOLAB_CONDA` > PATH > 常见安装位置），找不到时用 `-Conda` 显式指定：

```powershell
.\build_exe.ps1 -EnvName annolab -Conda "D:\anaconda3\Scripts\conda.exe"
```

打包版**不含** torch / ultralytics / sam3 运行时（体积原因，见脚本里的 `--exclude-module`）：

- 可以：建项目、导入数据集、矩形/多边形标注、改类别、看评估报告、导出 COCO/PDF；
- 不可以：YOLO 推理、SAM 3 点选 / 自动分割（点了会提示「未检测到 ultralytics / SAM 3」）；
- 权重目录是 **exe 同级**的 `models\`（源码版才是 `annolab\models\`），把 `.pt` 丢进去就能在模型库看到。

需要完整推理能力时用源码版启动（`python main.py`），或去掉脚本里的排除项重新打包。

## 代码结构

```
annolab/
├── main.py            # 入口：窗口、导航、截图模式
├── theme.py           # 配色与全局 QSS
├── icons.py           # 运行时绘制的矢量图标
├── widgets.py         # 卡片 / 侧边栏 / 表格等通用控件
├── canvas.py          # 标注画布（矩形、多边形、缩放、选中）
├── store.py           # 项目数据模型与 JSON 持久化
├── metrics.py         # mAP / P / R / 混淆矩阵计算
├── inference.py       # 环境探测与 YOLO / SAM 适配
├── imaging.py         # OpenCV 读图（绕开 Qt 图像插件缺失）
└── pages/             # 六个页面
```

## 测试

```powershell
conda run -n annolab python tests\smoke_test.py
```

24 项端到端检查：项目读写、目录扫描、COCO/YOLO 标注导入、标注增删/撤销、YOLO 推理、SAM 分割、
指标计算、COCO/PDF 导出、数据集删除后各页可用。

## 说明

- 标注以归一化坐标存在 `project.json`，换机器拷贝项目目录即可。
- 指标基于当前项目的标注（GT）与预测结果计算；没有跑过推理时评估页为空是正常的。
- 演示项目的 GT 是人工逐个框核对过的（以 yolov8m-seg 的候选框为起点，删掉误检、合并重复框），
  预测是 **yolov8n 在 conf=0.25 / iou=0.45 下真实推理**的结果，两者都是静态数据、不在运行时随机生成。
  因此评估页标「真实预测」，任何人 clone 下来看到的 mAP@50 = 0.824、P/R = 0.833 都一致。
- 打包版（`dist/AnnoLab`）为了体积禁用了 torch / ultralytics：**能标注、能看报告，但不能跑推理**。
  需要在目标机器上推理时，请装 `ultralytics` 后使用源码版，或重新打包时去掉排除项。
- 演示集只有 3 张图、30 个实例，指标波动大，仅用于演示流程；真实评估请以你自己的人工标注为准。

## 关于

个人项目，2026 年 3 月起持续开发，目前约 6400 行 Python。

- 作者：HYDWQ
- 仓库：https://github.com/HYDWQ/AnnoLab

欢迎提 issue 交流；如果能帮到你，点个 star 就好。

## 开源协议

[MIT](LICENSE)

