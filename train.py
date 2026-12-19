"""从零预训练。ROCm 上 torch.cuda 就是 GPU，无需改代码。

用法：python train.py            # 从头
      python train.py --resume   # 从最新 checkpoint 续训
"""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from config import *
from model import GPT

p = argparse.ArgumentParser()
p.add_argument("--resume", action="store_true")
p.add_argument("--data", default="data/train.bin")
p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
p.add_argument("--no-sync", action="store_true", help="关闭权重回传")
args = p.parse_args()

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}", torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)

# 性能开关
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    except Exception:
        pass

# 语料：常驻显存，去掉每步 CPU->GPU 拷贝（最大提速点）
raw = np.memmap(args.data, dtype=np.uint32, mode="r")
print(f"语料: {len(raw):,} tokens ({len(raw)*4/1e6:.0f} MB)", flush=True)
if GPU_DATA and device == "cuda":
    data = torch.from_numpy(np.array(raw)).to(device)
else:
    data = np.asarray(raw)
del raw

tok = Tokenizer.from_file(args.tokenizer)
assert tok.get_vocab_size() == VOCAB_SIZE, "词表大小和 config 不一致"

model = GPT().to(device)
n = sum(p.numel() for p in model.parameters())
print(f"参数量: {n/1e9:.3f}B", flush=True)

if COMPILE and hasattr(torch, "compile"):
    try:
        model = torch.compile(model)
        print("torch.compile 已启用", flush=True)
    except Exception as e:
        print(f"compile 不可用，已跳过: {e}", flush=True)

# fused AdamW
def make_opt():
    kw = dict(lr=LEARNING_RATE, betas=BETAS, weight_decay=WEIGHT_DECAY)
    if FUSED_ADAM and device == "cuda":
        try:
            return torch.optim.AdamW(model.parameters(), fused=True, **kw)
        except Exception:
            pass
    return torch.optim.AdamW(model.parameters(), **kw)

opt = make_opt()
CKPT_DIR = Path(CKPT_DIR)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
start_step, t0 = 0, time.time()

if args.resume:
    cps = sorted(CKPT_DIR.glob("step_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
    if cps:
        ck = torch.load(cps[-1], map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        print(f"续训自 step {start_step}", flush=True)

# 权重回传（非阻塞）
sync = None
if not args.no_sync:
    try:
        from sync import WeightSync
        sync = WeightSync(".")
    except Exception as e:
        print(f"回传模块加载失败（训练继续）: {e}", flush=True)


def lr_at(step):
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    prog = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (LEARNING_RATE - MIN_LR) * (1 + math.cos(math.pi * min(prog, 1.0)))


def get_batch():
    """GPU 上直接索引，零 CPU 拷贝。"""
    hi = len(data) - MAX_SEQ_LEN - 1
    if isinstance(data, torch.Tensor):
        ix = torch.randint(0, hi, (BATCH_SIZE,), device=device)
        off = torch.arange(MAX_SEQ_LEN, device=device)
        idx = ix[:, None] + off[None, :]
        return data[idx], data[idx + 1]
    else:
        ix = np.random.randint(0, hi, size=BATCH_SIZE)
        x = torch.stack([torch.from_numpy(np.asarray(data[i:i+MAX_SEQ_LEN], dtype=np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(np.asarray(data[i+1:i+1+MAX_SEQ_LEN], dtype=np.int64)) for i in ix])
        return x.to(device), y.to(device)


for step in range(start_step, MAX_STEPS):
    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)

    loss_sum = 0.0
    # 保留 loss tensor 在 GPU 上累积，只在 LOG_EVERY 时同步一次（避免每步 GPU->CPU 卡顿）
    loss_acc = None
    for _ in range(GRAD_ACCUM):
        x, y = get_batch()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda" and BF16)):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        (loss / GRAD_ACCUM).backward()
        loss_acc = loss.detach() if loss_acc is None else loss_acc + loss.detach()

    # 梯度裁剪降频：每步全参 reduce 很贵，每 CLIP_EVERY 步做一次足够
    if step % CLIP_EVERY == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()
    loss_sum = loss_acc.item() / GRAD_ACCUM  # 唯一一次同步

    el = time.time() - t0
    tok_seen = (start_step * 0 + step + 1) * BATCH_SIZE * MAX_SEQ_LEN * GRAD_ACCUM

    if step % LOG_EVERY == 0:
        eta = (MAX_STEPS - step - 1) * el / max(step - start_step + 1, 1)
        print(f"step {step}/{MAX_STEPS} loss {loss_sum:.4f} lr {lr:.2e} "
              f"tokens {tok_seen/1e6:.1f}M elapsed {el/60:.1f}min eta {eta/60:.1f}min", flush=True)

    # 状态回传：几 KB，高频
    if sync and step % STATUS_EVERY == 0:
        try:
            sync.queue_status({"step": step, "loss": round(loss_sum, 4),
                               "tokens_M": round(tok_seen / 1e6, 1),
                               "elapsed_min": round(el / 60, 1),
                               "total_steps": MAX_STEPS,
                               "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
        except Exception:
            pass

    if (step + 1) % SAVE_EVERY == 0 or step == MAX_STEPS - 1:
        path = CKPT_DIR / f"step_{step+1}.pt"
        try:
            # compile 后的模型 state_dict key 带 _orig_mod. 前缀，存的时候去掉
            sd = model.state_dict()
            if any(k.startswith("_orig_mod.") for k in sd):
                sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
            torch.save({"model": sd, "opt": opt.state_dict(), "step": step + 1}, path)
            print(f"已保存 {path}", flush=True)
            if sync:
                # 单独存一份纯权重（不含优化器），给回传线程读
                # 否则每次回传要读 10GB 的优化器状态，白白浪费 IO
                wpath = CKPT_DIR / f"weights_{step+1}.pt"
                torch.save({"model": sd, "step": step + 1}, wpath)
                sync.queue_weights(wpath)  # 丢队列就走，不等待
        except Exception as e:
            print(f"保存失败（训练继续）: {e}", flush=True)

    # 高频回传开关：SYNC_EVERY=1 时每 10 步推一次纯权重（不含优化器）
    if sync and SYNC_EVERY == 1 and (step + 1) % 10 == 0 and (step + 1) % SAVE_EVERY != 0:
        try:
            sd = model.state_dict()
            if any(k.startswith("_orig_mod.") for k in sd):
                sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
            wpath = CKPT_DIR / f"weights_{step+1}.pt"
            torch.save({"model": sd, "step": step + 1}, wpath)
            sync.queue_weights(wpath)
        except Exception:
            pass

if sync:
    print(sync.summary(), flush=True)
print("训练完成", flush=True)
