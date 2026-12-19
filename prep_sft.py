"""把对话语料（Belle JSON / jsonl）转成统一的 sft_data.jsonl。

统一格式：每行 {"conversations":[{"from":"human","value":"..."},{"from":"gpt","value":"..."}]}
"""
import json
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/sft_data.jsonl")

count = [0]
with OUT.open("w", encoding="utf-8") as fo:
    files = list(RAW.glob("*dialogue*.json")) + list(RAW.glob("*dialogue*.jsonl")) + list(RAW.glob("*sft*.json"))
    def emit(obj):
        if not isinstance(obj, dict):
            return 0
        conv = obj.get("conversations")
        if conv and len(conv) >= 2:
            fo.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
            count[0] += 1
            return 1
        if obj.get("instruction"):
            q = obj["instruction"]
            inp = obj.get("input", "")
            if inp:
                q = q + "\n" + inp
            a = obj.get("output", "")
            if q and a:
                conv = [{"from": "human", "value": q}, {"from": "gpt", "value": a}]
                fo.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
                count[0] += 1
                return 1
        return 0

    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore").strip()
        # 优先按行解析（jsonl 风格，如 Belle）
        line_ok = 0
        for line in text.splitlines():
            line = line.strip().rstrip(",")
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if emit(obj):
                line_ok += 1
        if line_ok:
            continue
        # 退路：整体当一个 JSON 数组，流式逐个解析（可能被 Range 截断）
        if text.startswith("["):
            text = text[1:]
        decoder = json.JSONDecoder()
        pos = 0
        while pos < len(text):
            while pos < len(text) and text[pos] in " \n\r\t,":
                pos += 1
            if pos >= len(text):
                break
            try:
                obj, end = decoder.raw_decode(text, pos)
            except ValueError:
                break
            pos = end
            emit(obj)

print(f"写出 {count[0]:,} 条对话 -> {OUT}")
