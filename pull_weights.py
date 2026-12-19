"""本地拉取云端最新权重（跨平台，只需 Python + requests）。

用法：
    python pull_weights.py              # 拉最新权重到 ./downloaded_weights/
    python pull_weights.py --status     # 只看训练进度，不拉权重
"""
import argparse
import json
import time
from pathlib import Path
import urllib.request

REPO = "door-studio/llm-from-scratch"
BRANCH = "weights"
API = f"https://api.github.com/repos/{REPO}/contents"
OUT = Path("downloaded_weights")


def fetch(path):
    url = f"{API}/{path}?ref={BRANCH}"
    req = urllib.request.Request(url, headers={"User-Agent": "weight-puller"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def download(url, dst):
    req = urllib.request.Request(url, headers={"User-Agent": "weight-puller"})
    with urllib.request.urlopen(req, timeout=300) as r, dst.open("wb") as f:
        while chunk := r.read(1024 * 1024):
            f.write(chunk)


def show_status():
    try:
        info = fetch("status.json")
        import base64
        s = json.loads(base64.b64decode(info["content"]))
        print(f"step {s.get('step')}/{s.get('total_steps')}  loss {s.get('loss')}  "
              f"tokens {s.get('tokens_M')}M  elapsed {s.get('elapsed_min')}min")
        print(f"更新于 {s.get('updated')}")
    except Exception as e:
        print(f"读状态失败（权重分支可能还没建）: {e}")


def pull():
    manifest = fetch("weights/manifest.json")
    import base64
    m = json.loads(base64.b64decode(manifest["content"]))
    print(f"云端最新权重: step {m['step']}, {m['parts']} 片, {m['bytes']/1e9:.2f}GB")

    OUT.mkdir(exist_ok=True)
    local_manifest = OUT / "manifest.json"
    if local_manifest.exists():
        old = json.loads(local_manifest.read_text())
        if old.get("step") == m["step"]:
            print("本地已是最新，跳过")
            return

    parts = []
    for i in range(m["parts"]):
        name = f"weights/part_{i:03d}.bin"
        dst = OUT / f"part_{i:03d}.bin"
        meta = fetch(name)
        print(f"  下载 {i+1}/{m['parts']} ...", flush=True)
        download(meta["download_url"], dst)
        parts.append(dst)

    # 拼回单个文件
    merged = OUT / f"weights_step_{m['step']}.pt"
    with merged.open("wb") as fo:
        for p in parts:
            fo.write(p.read_bytes())
    local_manifest.write_text(json.dumps(m, indent=2))
    for p in parts:
        p.unlink()
    print(f"完成: {merged} ({merged.stat().st_size/1e9:.2f}GB)")
    print("可以用 torch.load 加载，或 python sample.py --ckpt <文件>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        show_status()
    else:
        pull()
