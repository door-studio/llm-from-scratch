"""从最新 checkpoint 生成一段文本，验货用。"""
import torch
from pathlib import Path
from tokenizers import Tokenizer
from config import *
from model import GPT

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
cps = sorted(Path(CKPT_DIR).glob("step_*.pt"))
if not cps:
    raise SystemExit("没有 checkpoint")
ck = torch.load(cps[-1], map_location="cpu", weights_only=False)
print(f"加载 {cps[-1]} (step {ck['step']})")

model = GPT()
model.load_state_dict(ck["model"])
model.eval().cuda()

prompt = "从前有座山"
ids = torch.tensor([[tok.token_to_id("<bos>")] + tok.encode(prompt).ids], dtype=torch.long).cuda()
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=200)
print(tok.decode(out[0].tolist()))
