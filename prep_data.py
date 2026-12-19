"""把 data/raw/ 下的 .txt 训练成 BPE tokenizer，并编码成 data/train.bin。

用法：把语料 .txt 放进 data/raw/ 后，python prep_data.py
"""
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

RAW = Path("data/raw")
TOK_DIR = Path("tokenizer")
OUT = Path("data/train.bin")
VOCAB = 32000

files = sorted(RAW.glob("*.txt"))
if not files:
    raise SystemExit(f"{RAW} 里没有 .txt，先把语料放进去")

texts = []
for f in files:
    texts.append(f.read_text(encoding="utf-8", errors="ignore"))
print(f"读到 {len(texts)} 个文件，{sum(len(t) for t in texts):,} 字符")

tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB,
    special_tokens=["<unk>", "<bos>", "<eos>", "<pad>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
tok.train_from_iterator(texts, trainer=trainer)
TOK_DIR.mkdir(parents=True, exist_ok=True)
tok.save(str(TOK_DIR / "tokenizer.json"))
print(f"tokenizer 已保存，词表 {tok.get_vocab_size()}")

eos = tok.token_to_id("<eos>")
ids = []
for t in texts:
    ids.extend(tok.encode(t).ids)
    ids.append(eos)
arr = np.array(ids, dtype=np.uint32)
OUT.parent.mkdir(parents=True, exist_ok=True)
arr.tofile(OUT)
print(f"编码完成：{len(arr):,} tokens -> {OUT} ({arr.nbytes/1e9:.2f} GB)")
