"""后台权重回传：透过 GitHub 中转，把权重送到本地电脑。

设计原则：
  1. 全异步 —— 训练循环只往队列丢任务，不等网络
  2. 失败无害 —— 任何异常都吞掉记日志，训练绝不中断
  3. 只传最新 —— 队列里同类任务合并，网络慢也不会堆积落后权重
  4. 断点可续 —— 本地和 GitHub 双份，任一份在就能续训

云端需要设置 GH_TOKEN 环境变量（有 repo 权限的 token）。
本地用 pull_weights.py 拉取。
"""
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

from config import SYNC_REPO, SYNC_BRANCH, GH_TOKEN

CHUNK_MB = 80  # GitHub 单文件 100MB 限制，切 80MB 安全


def _token():
    return GH_TOKEN or os.environ.get("GH_TOKEN", "")


def _run(cmd, **kw):
    """静默跑命令，返回 (code, output)。绝不抛异常。"""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=kw.pop("timeout", 300), **kw)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return 1, str(e)


class WeightSync:
    def __init__(self, root="."):
        self.root = Path(root).resolve()
        self.token = _token()
        self.work = self.root / ".sync_repo"
        self.status_file = self.root / "sync_status.json"
        self.log_file = self.root / "sync.log"
        self.q = queue.Queue()
        self._fail = 0
        self._ok = 0
        self._init_repo()
        threading.Thread(target=self._worker, daemon=True, name="weight-sync").start()
        self.log("回传线程已启动")

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        try:
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass
        print("[SYNC]", msg, flush=True)

    def _init_repo(self):
        if not self.token:
            self.log("警告: 未设置 GH_TOKEN，权重回传已停用（训练照常）")
            return
        try:
            if not (self.work / ".git").exists():
                url = f"https://x-access-token:{self.token}@github.com/{SYNC_REPO}.git"
                code, out = _run(["git", "clone", "--depth", "1", "-b", SYNC_BRANCH,
                                  url, str(self.work)], timeout=600)
                if code != 0 and "empty" in out.lower() or "branch" in out.lower():
                    # 分支还不存在：先建孤儿分支
                    self.work.mkdir(parents=True, exist_ok=True)
                    _run(["git", "init"], cwd=self.work)
                    _run(["git", "checkout", "--orphan", SYNC_BRANCH], cwd=self.work)
                    _run(["git", "remote", "add", "origin", url], cwd=self.work)
                elif code != 0:
                    self.log(f"仓库初始化失败（回传停用）: {out[-300:]}")
                    return
            self.log("仓库就绪")
        except Exception as e:
            self.log(f"仓库初始化异常（回传停用）: {e}")

    def _push_status(self, info):
        """推状态小文件，几 KB。"""
        if not self.token or not (self.work / ".git").exists():
            return
        try:
            (self.work / "status.json").write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            _run(["git", "add", "status.json"], cwd=self.work)
            _run(["git", "-c", "user.name=sync", "-c", "user.email=sync@local",
                  "commit", "-q", "-m", f"status step {info.get('step')}", "--allow-empty"], cwd=self.work)
            code, out = _run(["git", "push", "origin", SYNC_BRANCH, "-f"], cwd=self.work, timeout=300)
            if code == 0:
                self._ok += 1
            else:
                self._fail += 1
                self.log(f"状态推送失败（训练继续）: {out[-200:]}")
        except Exception as e:
            self._fail += 1
            self.log(f"状态推送异常（训练继续）: {e}")

    def _push_weights(self, ckpt_path):
        """把 checkpoint 里的模型权重切成 80MB 片推到 GitHub。"""
        if not self.token or not (self.work / ".git").exists():
            return
        try:
            import torch
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt)
            step = ckpt.get("step", "?")

            # 推完删掉本地临时权重文件，避免堆积占磁盘（训练仍在写新的）
            try:
                Path(ckpt_path).unlink(missing_ok=True)
            except Exception:
                pass

            wdir = self.work / "weights"
            if wdir.exists():
                shutil.rmtree(wdir)  # 删旧片，只保留最新一份
            wdir.mkdir(parents=True)

            # 存成单个临时文件再切片
            tmp = wdir / "full.pt"
            torch.save({"model": state, "step": step}, tmp)
            # 用 safetensors 风格的分片命名，本地拉取按序拼
            data = tmp.read_bytes()
            n = (len(data) + CHUNK_MB * 1024 * 1024 - 1) // (CHUNK_MB * 1024 * 1024)
            for i in range(n):
                part = data[i * CHUNK_MB * 1024 * 1024:(i + 1) * CHUNK_MB * 1024 * 1024]
                (wdir / f"part_{i:03d}.bin").write_bytes(part)
            tmp.unlink()
            (wdir / "manifest.json").write_text(json.dumps({
                "step": step, "parts": n, "bytes": len(data),
                "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), encoding="utf-8")

            _run(["git", "add", "-A", "weights"], cwd=self.work)
            _run(["git", "-c", "user.name=sync", "-c", "user.email=sync@local",
                  "commit", "-q", "-m", f"weights step {step}"], cwd=self.work)
            code, out = _run(["git", "push", "origin", SYNC_BRANCH, "-f"], cwd=self.work, timeout=1200)
            if code == 0:
                self._ok += 1
                self.log(f"权重 step {step} 已回传（{n} 片, {len(data)/1e9:.2f}GB）")
            else:
                self._fail += 1
                self.log(f"权重推送失败（训练继续）: {out[-200:]}")
        except Exception as e:
            self._fail += 1
            self.log(f"权重推送异常（训练继续）: {e}")

    def queue_status(self, info):
        self.q.put(("status", dict(info)))

    def queue_weights(self, path):
        self.q.put(("weights", str(path)))

    def _worker(self):
        while True:
            kind, payload = self.q.get()
            # 合并同类积压任务：只保留最后一个（最新的）
            batch = [(kind, payload)]
            while not self.q.empty():
                try:
                    k, p = self.q.get_nowait()
                    if k == kind:
                        batch[-1] = (k, p)  # 替换成更新的
                    else:
                        batch.append((k, p))
                except queue.Empty:
                    break
            for k, p in batch:
                try:
                    if k == "status":
                        self._push_status(p)
                    elif k == "weights":
                        self._push_weights(p)
                except Exception as e:
                    # 兜底：任何漏网异常都不能杀死线程
                    self._fail += 1
                    self.log(f"任务异常（训练继续）: {e}")
            time.sleep(0.2)

    def summary(self):
        return f"推送成功 {self._ok} 次 / 失败 {self._fail} 次"
