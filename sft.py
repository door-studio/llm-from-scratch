"""阶段2：监督微调（SFT）。让模型学会「提问 -> 回答」，而不是只会续写。

只在助手回复上算 loss（prompt 部分 mask 掉），这是 SFT 的关键。

用法：
    python sft.py                        # 从最新预训练权重开始 SFT
    python sft.py --from-scratch         # 没预训练过也能跑（不推荐）
"""
import argparse
import json
import math
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from config import *
from model import GPT

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/sft_data.jsonl")
p.add_argument("--ckpt", default=None, help="起点 checkpoint，默认最新的")
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--max-steps", type=int, default=800)
p.add_argument("--no-sync", action="store_true")
args = p.parse_args()

random.seed(SEED)
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}", flush=True)
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
BOS, EOS, PAD = (tok.token_to_id(t) for t in ("<bos>", "<eos>", "<pad>"))

# 读对话数据
pairs = []
with open(args.data, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        conv = obj.get("conversations", [])
        for i in range(0, len(conv) - 1, 2):
            h, g = conv[i], conv[i+1]
            if h.get("from") in ("human", "user") and g.get("from") in ("gpt", "assistant"):
                q, a = h.get("value", "").strip(), g.get("value", "").strip()
                if q and a:
                    pairs.append((q, a))
print(f"对话样本: {len(pairs):,} 对", flush=True)
if not pairs:
    raise SystemExit("没有对话数据，先跑 prep_sft.py")

model = GPT().to(device)
if COMPILE and hasattr(torch, "compile"):
    try:
        model = torch.compile(model)
        print("torch.compile 已启用", flush=True)
    except Exception:
        pass

# 加载预训练权重
CKPT_DIR_PATH = Path(CKPT_DIR)
CKPT_DIR_PATH.mkdir(exist_ok=True)
if args.ckpt:
    start = Path(args.ckpt)
else:
    cps = sorted(CKPT_DIR_PATH.glob("step_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
    start = cps[-1] if cps else None
if start and start.exists():
    ck = torch.load(start, map_location=device, weights_only=False)
    sd = ck.get("model", ck)
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd)
    print(f"加载起点权重: {start}", flush=True)
else:
    print("从零开始 SFT（没有预训练基座）", flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=BETAS, weight_decay=0.0)


def make_example(q, a):
    """构造 input / labels：prompt 部分 label=-100，只在回答上算 loss。"""
    qids = tok.encode(q).ids[: MAX_SEQ_LEN // 2]
    aids = tok.encode(a).ids[: MAX_SEQ_LEN // 2]
    ids = [BOS] + qids + [EOS] + aids + [EOS]
    ids = ids[:MAX_SEQ_LEN]
    labels = [-100] * (1 + len(qids) + 1) + aids + [EOS]
    labels = labels[:MAX_SEQ_LEN]
    return ids, labels


def collate(batch):
    m = max(len(x[0]) for x in batch)
    ix = torch.full((len(batch), m), PAD, dtype=torch.long)
    lb = torch.full((len(batch), m), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        ix[i, :len(ids)] = torch.tensor(ids)
        lb[i, :len(labels)] = torch.tensor(labels)
    return ix.to(device), lb.to(device)


# 回传（可选）
sync = None
if not args.no_sync:
    try:
        from sync import WeightSync
        sync = WeightSync(".")
    except Exception as e:
        print(f"回传未启用: {e}", flush=True)

step = 0
t0 = time.time()
for epoch in range(args.epochs):
    random.shuffle(pairs)
    for i in range(0, len(pairs), BATCH_SIZE):
        if step >= args.max_steps:
            break
        chunk = pairs[i:i+BATCH_SIZE]
        batch = [make_example(q, a) for q, a in chunk]
        x, y = collate(batch)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda" and BF16)):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        if step % LOG_EVERY == 0:
            print(f"[SFT] step {step}/{args.max_steps} loss {loss.item():.4f} "
                  f"epoch {epoch+1} elapsed {(time.time()-t0)/60:.1f}min", flush=True)
        if sync and step % STATUS_EVERY == 0:
            try:
                sync.queue_status({"phase": "sft", "step": step, "loss": round(loss.item(), 4),
                                   "elapsed_min": round((time.time()-t0)/60, 1),
                                   "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
            except Exception:
                pass
        step += 1
    if step >= args.max_steps:
        break

# 保存 SFT 权重（独立目录，不覆盖预训练）
sft_dir = Path("sft_checkpoints")
sft_dir.mkdir(exist_ok=True)
sp = sft_dir / f"sft_final_{step}.pt"
sd = model.state_dict()
sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
torch.save({"model": sd, "step": step}, sp)
print(f"SFT 完成，权重: {sp}", flush=True)
if sync:
    sync.queue_weights(sp)
    print(sync.summary(), flush=True)
