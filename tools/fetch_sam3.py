"""Download the SAM 3 checkpoint (``sam3.pt``) into ``models/``.

Two sources, same file:

* **modelscope** (default) — Meta's ``facebook/sam3`` repo mirrored on
  ModelScope's CDN. No account needed, and parallel range requests reach
  ~15 MB/s in mainland China.
* **hf** — the official gated Hugging Face repo. Needs you to accept the SAM
  License at https://huggingface.co/facebook/sam3 and pass a Read token
  (``--token`` / ``HF_TOKEN``).

Both serve the identical 3,450,062,241-byte file with SHA-256
``9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e``;
the script verifies size and hash when it finishes.

Examples::

    python tools/fetch_sam3.py                  # ModelScope, no token
    python tools/fetch_sam3.py --check
    python tools/fetch_sam3.py --connections 8
    python tools/fetch_sam3.py --source hf --token hf_xxxxxxxx
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILENAME = "sam3.pt"
EXPECTED_SIZE = 3_450_062_241
EXPECTED_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
CHUNK = 1 << 20
CHUNK_SIZE = 64 * CHUNK          # 64 MB per range request
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "models"

MS_URL = f"https://www.modelscope.cn/models/facebook/sam3/resolve/master/{FILENAME}"
HF_REPO = "facebook/sam3"
UA = "AnnoLab/1.0"


def hf_url(endpoint: str | None = None) -> str:
    endpoint = endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    return f"{endpoint.rstrip('/')}/{HF_REPO}/resolve/main/{FILENAME}"


def find_token(explicit: str | None) -> str | None:
    if explicit:
        return explicit.strip()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(key)
        if value and value.strip():
            return value.strip()
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        text = token_file.read_text(encoding="utf-8").strip()
        if text:
            return text
    return None


def human(n: float) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def headers_for(token: str | None, range_start: int | None = None,
                range_end: int | None = None) -> dict[str, str]:
    headers = {"User-Agent": UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if range_start is not None:
        end = "" if range_end is None else str(range_end)
        headers["Range"] = f"bytes={range_start}-{end}"
    return headers


def explain_gate(status: int) -> int:
    print(f"\n无法从 Hugging Face 下载：HTTP {status} —— 该权重是受限（gated）模型。")
    print("处理步骤：")
    print("  1. 登录 https://huggingface.co/facebook/sam3 ，同意 SAM License（Agree and access）。")
    print("  2. 在 https://huggingface.co/settings/tokens 新建 Read 权限 token。")
    print("  3. set HF_TOKEN=hf_xxxxxxxx 后重跑，或直接用默认的 ModelScope 源（不需要 token）。")
    return 2


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 * CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def check(url: str, token: str | None, source: str) -> int:
    try:
        req = urllib.request.Request(url, headers=headers_for(token), method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            size = int(resp.headers.get("Content-Length") or 0)
            hint = human(size) if size else "大小未报告"
            print(f"{source}: 可访问，HTTP {resp.status}，{hint}")
            return 0
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return explain_gate(exc.code)
        print(f"{source}: 检查失败 HTTP {exc.code} {exc.reason}")
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"{source}: 检查失败 {type(exc).__name__}: {exc}")
        return 1


def verify(path: Path) -> bool:
    size = path.stat().st_size
    if size != EXPECTED_SIZE:
        print(f"大小不符：{size} 字节，期望 {EXPECTED_SIZE}；保留文件以便排查。")
        return False
    print("正在校验 SHA-256 …", flush=True)
    digest = sha256_of(path)
    if digest.lower() == EXPECTED_SHA256:
        print(f"SHA-256 通过：{digest}")
        return True
    print(f"SHA-256 不匹配：\n  实际 {digest}\n  期望 {EXPECTED_SHA256}")
    return False


def supports_ranges(url: str, token: str | None) -> bool:
    try:
        req = urllib.request.Request(url, headers=headers_for(token, 0, 0))
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status == 206 and resp.headers.get("Content-Range", "").startswith("bytes 0-0/")
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# single-connection fallback
# ---------------------------------------------------------------------------
def download_stream(url: str, token: str | None, part: Path, target: Path) -> int:
    start = part.stat().st_size if part.exists() else 0
    if start:
        print(f"断点续传：已有 {human(start)}")
    try:
        req = urllib.request.Request(url, headers=headers_for(token, start or None))
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return explain_gate(exc.code)
        print(f"下载失败：HTTP {exc.code} {exc.reason}")
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"下载失败：{type(exc).__name__}: {exc}")
        return 1

    with resp:
        total = int(resp.headers.get("Content-Length") or 0) + start
        mode = "ab" if start and resp.status == 206 else "wb"
        if mode == "wb":
            start = 0
        written = start
        t0 = time.time()
        step = 0
        with open(part, mode) as fh:
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                fh.write(block)
                written += len(block)
                if written // (200 * CHUNK) != step:
                    step = written // (200 * CHUNK)
                    speed = (written - start) / max(time.time() - t0, 1e-9) / 1e6
                    pct = f" ({written / total * 100:.0f}%)" if total else ""
                    print(f"  {human(written)} / {human(total)}{pct}  {speed:.1f} MB/s", flush=True)
    return 0 if part.stat().st_size == EXPECTED_SIZE else 1


# ---------------------------------------------------------------------------
# parallel range download (much faster on ModelScope's CDN)
# ---------------------------------------------------------------------------
def download_parallel(url: str, token: str | None, part: Path, parts_dir: Path,
                      connections: int) -> int:
    parts_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    index = 0
    start = 0
    while start < EXPECTED_SIZE:
        end = min(start + CHUNK_SIZE, EXPECTED_SIZE) - 1
        jobs.append((index, start, end))
        index += 1
        start = end + 1
    print(f"分块下载：{len(jobs)} 块 × 64 MB，{connections} 个并发连接")

    done = {"bytes": 0}
    lock = threading.Lock()
    t0 = time.time()
    last_report = [0.0]

    def report(extra: int):
        with lock:
            done["bytes"] += extra
            finished = done["bytes"]
        now = time.time()
        if now - last_report[0] >= 3:
            last_report[0] = now
            speed = finished / max(now - t0, 1e-9) / 1e6
            print(f"  {human(finished)} / {human(EXPECTED_SIZE)}"
                  f" ({finished / EXPECTED_SIZE * 100:.0f}%)  {speed:.1f} MB/s", flush=True)

    def fetch(job) -> bool:
        idx, first, last = job
        path = parts_dir / f"{idx:04d}.bin"
        want = last - first + 1
        if path.exists() and path.stat().st_size == want:
            report(want)
            return True
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=headers_for(token, first, last))
                with urllib.request.urlopen(req, timeout=90) as resp, open(path, "wb") as fh:
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        fh.write(block)
                if path.stat().st_size == want:
                    report(want)
                    return True
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    print(f"\n分块 {idx} 失败：{type(exc).__name__}: {exc}")
                else:
                    time.sleep(1 + attempt * 2)
        return False

    with ThreadPoolExecutor(max_workers=connections) as pool:
        results = list(pool.map(fetch, jobs))

    if not all(results):
        print("有分块失败；已完成的块会保留，重新运行可续传。")
        return 1

    print("合并分块 …", flush=True)
    with open(part, "wb") as out:
        for idx, _first, _last in jobs:
            with open(parts_dir / f"{idx:04d}.bin", "rb") as fh:
                shutil.copyfileobj(fh, out, 8 * CHUNK)
    shutil.rmtree(parts_dir, ignore_errors=True)
    return 0


def download(url: str, token: str | None, dest_dir: Path, connections: int = 8) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / FILENAME
    part = dest_dir / (FILENAME + ".part")
    parts_dir = dest_dir / (FILENAME + ".parts")
    if target.exists():
        print(f"已存在 {target}，先校验 …")
        return 0 if verify(target) else 1

    if connections > 1 and supports_ranges(url, token):
        if download_parallel(url, token, part, parts_dir, connections) != 0:
            return 1
    else:
        print("服务器不支持分段或已禁用并发，使用单连接下载 …")
        if download_stream(url, token, part, target) != 0:
            print(f"大小不符：保留 {part.name} 可续传。")
            return 1

    if part.stat().st_size != EXPECTED_SIZE:
        print(f"大小不符：{part.stat().st_size} 字节；保留 {part.name} 可续传。")
        return 1
    part.replace(target)
    print(f"下载完成：{target}（{human(target.stat().st_size)}）")
    if not verify(target):
        return 1
    print("文件与官方版本一致，可以直接在「模型与权重」页选择 SAM 3。")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载 SAM 3 权重 sam3.pt")
    parser.add_argument("--source", choices=("auto", "modelscope", "hf"), default="auto",
                        help="auto：优先 ModelScope，失败再试 Hugging Face")
    parser.add_argument("--token", help="Hugging Face token（仅 hf 源需要）")
    parser.add_argument("--dest", default=str(DEFAULT_DEST), help="目标目录，默认 models/")
    parser.add_argument("--endpoint", default=None, help="HF 站点，例如 https://hf-mirror.com")
    parser.add_argument("--connections", type=int, default=8, help="并发连接数，默认 8；1 为单连接")
    parser.add_argument("--check", action="store_true", help="只检查可访问性，不下载")
    args = parser.parse_args(argv)

    token = find_token(args.token)
    sources = []
    if args.source in ("auto", "modelscope"):
        sources.append(("ModelScope", MS_URL, None))
    if args.source in ("auto", "hf"):
        sources.append(("Hugging Face", hf_url(args.endpoint), token))

    if args.check:
        for name, url, tok in sources:
            check(url, tok, name)
        return 0

    if args.source == "hf" and not token:
        print("Hugging Face 源需要 token；不设也可以直接用默认的 ModelScope 源。")
        return 2

    for name, url, tok in sources:
        print(f"== 尝试 {name} ==")
        code = download(url, tok, Path(args.dest), max(1, args.connections))
        if code == 0:
            return 0
        print(f"{name} 失败，换下一个源。" if args.source == "auto" else "")
    return 1


if __name__ == "__main__":
    sys.exit(main())
