"""验货：用最新权重生成对话，检验「会不会说话」。

用法：
    python sample.py                          # 自动找最新权重（对齐 > SFT > 预训练）
    python sample.py --ckpt 路径/权重.pt       # 指定权重
    python sample.py --prompt "你是谁？"       # 指定问题
"""
import argparse
from pathlib import Path
import torch
from tokenizers import Tokenizer
from config import *
from model import GPT

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=None)
p.add_argument("--prompt", default="你好，你是谁？")
p.add_argument("--max-new", type=int, default=150)
args = p.parse_args()

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
BOS, EOS = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")


def find_latest():
    candidates = []
    for d, pat, pri in [("align_checkpoints", "align_final_*.pt", 2),
                       ("sft_checkpoints", "sft_final_*.pt", 1),
                       (CKPT_DIR, "step_*.pt", 0)]:
        for f in Path(d).glob(pat):
            try:
                step = int(''.join(c for c in f.stem.split('_')[-1] if c.isdigit()) or 0)
            except Exception:
                step = 0
            candidates.append((pri, step, f))
    if not candidates:
        return None
    return sorted(candidates)[-1][2]


ckpt = Path(args.ckpt) if args.ckpt else find_latest()
if not ckpt or not ckpt.exists():
    raise SystemExit("没有找到权重，先训练")
print(f"加载 {ckpt}", flush=True)

ck = torch.load(ckpt, map_location="cpu", weights_only=False)
model = GPT()
model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck.get("model", ck).items()})
model.eval().cuda()

qids = tok.encode(args.prompt).ids[: MAX_SEQ_LEN // 2]
x = torch.tensor([[BOS] + qids], dtype=torch.long, device="cuda")
with torch.no_grad():
    out = model.generate(x, max_new_tokens=args.max_new)
gen = out[0, x.size(1):].tolist()
if EOS in gen:
    gen = gen[:gen.index(EOS)]
print(f"\n问: {args.prompt}")
print(f"答: {tok.decode(gen)}\n")
