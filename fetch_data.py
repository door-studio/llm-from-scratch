"""从 HuggingFace 拉取语料（跨平台，只需 Python）。

用法：
    python fetch_data.py            # 下载预训练 + 对话语料到 data/raw/
    python fetch_data.py --sft-only # 只下对话语料
"""
import argparse
import urllib.request
from pathlib import Path

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

# 每个源：URL, 本地文件名, Range 字节数（None = 全量）
SOURCES = {
    "pretrain": [
        ("https://huggingface.co/datasets/Skywork/SkyPile-150B/resolve/main/data/2020-40_zh_head_0000.jsonl",
         "skypile_raw.jsonl", 60_000_000),
    ],
    "sft": [
        ("https://huggingface.co/datasets/BelleGroup/train_1M_CN/resolve/main/Belle_open_source_1M.json",
         "belle_dialogue.json", 20_000_000),
    ],
}


def download(url, dst, max_bytes=None, retries=3):
    import time
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            if max_bytes:
                req.add_header("Range", f"bytes=0-{max_bytes - 1}")
            print(f"下载 {dst.name} ... (尝试 {attempt+1}/{retries})", flush=True)
            with urllib.request.urlopen(req, timeout=600) as r, dst.open("wb") as f:
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
            print(f"  完成: {dst.stat().st_size/1e6:.1f} MB", flush=True)
            return True
        except Exception as e:
            print(f"  失败: {e}", flush=True)
            if dst.exists():
                dst.unlink()
            time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-only", action="store_true")
    ap.add_argument("--pretrain-only", action="store_true")
    a = ap.parse_args()

    groups = []
    if not a.sft_only:
        groups.append("pretrain")
    if not a.pretrain_only:
        groups.append("sft")

    for g in groups:
        for url, name, rng in SOURCES[g]:
            dst = RAW / name
            if dst.exists() and dst.stat().st_size > 1000:
                print(f"{name} 已存在，跳过")
                continue
            download(url, dst, rng)
    print("语料下载完毕")


if __name__ == "__main__":
    main()
