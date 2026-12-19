"""阶段3：对齐（拒绝采样微调 RFT）。

不用 DPO/PPO —— 1B 小模型上那俩容易训崩，且要额外的偏好数据和参考模型。
RFT 做法：用 SFT 模型对每个问题生成 N 个回答，启发式挑最好的，再微调一轮。
这是对齐阶段里对小模型最稳的方案。

用法：
    python align.py                 # 从 sft_checkpoints 最新权重开始
    python align.py --samples 4     # 每个问题生成 4 个候选
"""
import argparse
import json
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
p.add_argument("--samples", type=int, default=2 if CPU_MODE else 4)
p.add_argument("--max-prompts", type=int, default=200 if CPU_MODE else 3000)
p.add_argument("--max-new", type=int, default=80 if CPU_MODE else 160)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--steps", type=int, default=150 if CPU_MODE else 400)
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

# 读 prompt
prompts = []
with open(args.data, encoding="utf-8") as f:
    for line in f:
        try:
            conv = json.loads(line)["conversations"]
            q = conv[0]["value"]
            if q.strip():
                prompts.append(q.strip())
        except Exception:
            continue
random.shuffle(prompts)
prompts = prompts[:args.max_prompts]
print(f"对齐 prompt: {len(prompts):,}", flush=True)

# 加载 SFT 权重
sft_dir = Path("sft_checkpoints")
cps = sorted(sft_dir.glob("sft_final_*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
if not cps:
    raise SystemExit("没有 SFT 权重，先跑 sft.py")
model = GPT().to(device)
ck = torch.load(cps[-1], map_location=device, weights_only=False)
model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck.get("model", ck).items()})
model.eval()
print(f"加载 SFT 权重: {cps[-1]}", flush=True)


@torch.no_grad()
def generate(q, max_new=None):
    max_new = max_new or args.max_new
    ids = tok.encode(q).ids[: MAX_SEQ_LEN // 2]
    x = torch.tensor([[BOS] + ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=max_new, temperature=0.9, top_k=50)
    gen = out[0, x.size(1):].tolist()
    # 截到第一个 EOS
    if EOS in gen:
        gen = gen[:gen.index(EOS)]
    return tok.decode(gen).strip()


def quality(text):
    """启发式打分：长度适中、不重复、中文占比高、无乱码。"""
    if not text or len(text) < 10:
        return -1e9
    n = len(text)
    score = min(n, 200) * 0.01                      # 太短扣分
    uniq = len(set(text)) / max(n, 1)
    score += uniq * 5                                # 重复内容扣分
    zh = sum('\u4e00' <= c <= '\u9fff' for c in text) / max(n, 1)
    score += zh * 5                                  # 中文占比
    if '\ufffd' in text:
        score -= 10                                  # 乱码
    for bad in ("作为人工智能", "我不能", "抱歉，我无法"):
        if text.startswith(bad):
            score -= 3
    return score

# 1) 生成候选并筛选
best = []
t0 = time.time()
for i, q in enumerate(prompts):
    cands = [generate(q) for _ in range(args.samples)]
    cands = [c for c in cands if c]
    if not cands:
        continue
    best.append((q, max(cands, key=quality)))
    if (i + 1) % 100 == 0:
        print(f"[对齐] 生成 {i+1}/{len(prompts)}  elapsed {(time.time()-t0)/60:.1f}min", flush=True)

print(f"筛出 {len(best):,} 条优质回答", flush=True)

# 2) 在筛选后的数据上再微调
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=BETAS, weight_decay=0.0)

def make_example(q, a):
    qids = tok.encode(q).ids[: MAX_SEQ_LEN // 2]
    aids = tok.encode(a).ids[: MAX_SEQ_LEN // 2]
    ids = ([BOS] + qids + [EOS] + aids + [EOS])[:MAX_SEQ_LEN]
    labels = ([-100] * (1 + len(qids) + 1) + aids + [EOS])[:MAX_SEQ_LEN]
    return ids, labels

def collate(batch):
    m = max(len(x[0]) for x in batch)
    ix = torch.full((len(batch), m), PAD, dtype=torch.long)
    lb = torch.full((len(batch), m), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        ix[i, :len(ids)] = torch.tensor(ids)
        lb[i, :len(labels)] = torch.tensor(labels)
    return ix.to(device), lb.to(device)

for step in range(args.steps):
    idxs = random.sample(range(len(best)), min(BATCH_SIZE, len(best)))
    batch = [make_example(*best[i]) for i in idxs]
    x, y = collate(batch)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda" and BF16)):
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()
    if step % LOG_EVERY == 0:
        print(f"[对齐] step {step}/{args.steps} loss {loss.item():.4f}", flush=True)

# 保存
align_dir = Path("align_checkpoints")
align_dir.mkdir(exist_ok=True)
sp = align_dir / f"align_final_{args.steps}.pt"
sd = {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()}
torch.save({"model": sd, "step": args.steps}, sp)
print(f"对齐完成，权重: {sp}", flush=True)

if not args.no_sync:
    try:
        from sync import WeightSync
        s = WeightSync(".")
        s.queue_weights(sp)
        print(s.summary(), flush=True)
    except Exception as e:
        print(f"回传跳过: {e}", flush=True)
