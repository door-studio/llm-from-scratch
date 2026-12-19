"""一键启动（跨平台）。Linux / Windows 都能跑，只需要 Python 3。

用法：
    python setup_cloud.py            # 装依赖 -> 转语料 -> 训练 -> 验货
    python setup_cloud.py --check    # 只检查环境
    python setup_cloud.py --resume   # 断点续训
    python setup_cloud.py --no-train # 只准备环境和数据，不训练
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)


def run(cmd, **kw):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=True, **kw)


def check():
    print(f"系统: {platform.system()} {platform.release()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"工作目录: {ROOT}")
    if sys.version_info < (3, 9):
        raise SystemExit("需要 Python 3.9 或更高")

    # GPU 检测：ROCm 上 torch.cuda 就是 AMD 显卡
    try:
        import torch
        has = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if has else "无"
        print(f"GPU: {name}")
        if not has:
            print("警告: 没检测到 GPU，训练会用 CPU（极慢）。AMD ROCm 请确认已装好。")
    except ImportError:
        print("torch 还没装，稍后自动安装")

    raw = ROOT / "data" / "raw"
    n = len(list(raw.glob("*.txt"))) if raw.exists() else 0
    print(f"语料 .txt 文件: {n} 个")
    import os
    print(f"权重回传 token: {'已设置' if (os.environ.get('GH_TOKEN') or '') else '未设置（权重不会回传，训练照常）'}")


def install():
    try:
        import torch, numpy, tokenizers
        print("依赖齐全，跳过安装")
        return
    except ImportError:
        pass
    print("安装依赖...")
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


def prepare():
    """把 jsonl 语料转成纯文本，再训练 tokenizer + 编码。"""
    import json

    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    # 首次运行：从仓库附带的 corpus.zip 解压语料
    zipfile_path = ROOT / "corpus.zip"
    if zipfile_path.exists() and not any(raw.glob("*.txt")):
        import zipfile
        print(f"解压 {zipfile_path.name} ...")
        with zipfile.ZipFile(zipfile_path) as z:
            z.extractall(raw)
        print("语料已解压")

    # jsonl -> txt（Skypile / CCI3 等，字段 text）
    converted = 0
    for jf in list(raw.glob("*.jsonl")):
        out = jf.with_suffix(".txt")
        if out.exists() and out.stat().st_size > 0:
            continue
        print(f"转换 {jf.name} -> {out.name}")
        n = 0
        with jf.open("r", encoding="utf-8", errors="ignore") as fi, \
             out.open("w", encoding="utf-8") as fo:
            for line in fi:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("content") or ""
                except (json.JSONDecodeError, ValueError):
                    text = line  # 不是 json 就当纯文本
                if text.strip():
                    fo.write(text.strip() + "\n\n")
                    n += 1
        print(f"  {n:,} 条")
        converted += 1
    if converted == 0:
        print("语料已是纯文本")

    txts = list(raw.glob("*.txt"))
    if not txts:
        raise SystemExit("data/raw/ 里没有任何语料，请先放 .txt 或 .jsonl 文件")

    binfile = ROOT / "data" / "train.bin"
    if binfile.exists() and binfile.stat().st_size > 0:
        print(f"train.bin 已存在 ({binfile.stat().st_size/1e6:.0f} MB)，跳过编码")
        return
    run([sys.executable, "prep_data.py"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--stage", choices=["all", "pretrain", "sft", "align"], default="all",
                    help="all=三阶段全跑；也可单独跑某阶段")
    ap.add_argument("--fetch", action="store_true", help="从 HuggingFace 下载语料")
    args = ap.parse_args()

    check()
    if args.check:
        return
    install()

    if args.fetch:
        run([sys.executable, "fetch_data.py"])

    if args.stage in ("all", "pretrain"):
        prepare()
        if args.no_train:
            print("数据已就绪，跳过训练")
            return
        cmd = [sys.executable, "train.py"]
        if args.resume:
            cmd.append("--resume")
        run(cmd)

    # 阶段2：SFT —— 让模型学会对话，而不是只会续写
    if args.stage in ("all", "sft"):
        sft_data = ROOT / "data" / "sft_data.jsonl"
        if not sft_data.exists():
            run([sys.executable, "prep_sft.py"])
        run([sys.executable, "sft.py"])

    # 阶段3：对齐（拒绝采样微调）
    if args.stage in ("all", "align"):
        run([sys.executable, "align.py"])

    # 验货
    try:
        run([sys.executable, "sample.py"])
    except subprocess.CalledProcessError:
        print("生成验货失败，不影响训练结果")


if __name__ == "__main__":
    main()
