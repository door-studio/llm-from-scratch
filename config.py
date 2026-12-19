"""配置：自动检测 GPU，有卡用 1B，纯 CPU/核显自动切小模型。

三档：
  1B       —— 完整 GPU（如 48G W7900D），默认
  SMALL=1  —— 短时 GPU（如 4090 免费 2 小时），0.11B + GPU 全加速
  CPU_MODE=1 —— 无 GPU，0.04B 小模型，fp32

用法：SMALL=1 python setup_cloud.py
      CPU_MODE=1 python setup_cloud.py
      CPU_MODE=0 python setup_cloud.py（强制大模型，即使没卡）
"""
import os

# ===== 自动检测运行模式 =====
CPU_MODE = os.environ.get("CPU_MODE", "").lower() in ("1", "true", "yes")
SMALL_GPU = os.environ.get("SMALL", "").lower() in ("1", "true", "yes")  # 短时 GPU 用：0.1B + GPU 全加速
if not CPU_MODE and os.environ.get("CPU_MODE", "").lower() not in ("0", "false", "no"):
    try:
        import torch
        CPU_MODE = not torch.cuda.is_available()
    except ImportError:
        CPU_MODE = True

if SMALL_GPU:
    # 短时 GPU 模式（如 4090 免费 2 小时）：0.1B + GPU 全加速，三阶段 2 小时内跑完
    VOCAB_SIZE = 32000
    D_MODEL = 768
    N_LAYERS = 12
    N_HEADS = 8
    N_KV_HEADS = 2              # 8/2=4
    FFN_SIZE = 2048
    MAX_SEQ_LEN = 512
    BATCH_SIZE = 32
    GRAD_ACCUM = 1
    MAX_STEPS = 2500            # 2500*32*512 ≈ 4100 万 token
    LEARNING_RATE = 3e-4
    MIN_LR = 3e-5
    WARMUP_STEPS = 150
    WEIGHT_DECAY = 0.1
    BETAS = (0.9, 0.95)
    GRAD_CLIP = 1.0
    BF16 = True
    GRAD_CHECKPOINT = False
    COMPILE = True
    FUSED_ADAM = True
    GPU_DATA = True
    NATIVE_GQA = True
    SAVE_EVERY = 500
    print("[config] 短时 GPU 模式：约 0.11B 模型 + GPU 全加速", flush=True)
elif CPU_MODE:
    # CPU / 核显模式：约 0.04B 参数，几小时内能跑通三阶段
    VOCAB_SIZE = 32000          # 必须与 tokenizer 一致，不能改
    D_MODEL = 512
    N_LAYERS = 8
    N_HEADS = 8
    N_KV_HEADS = 2              # 8/2=4
    FFN_SIZE = 1024
    MAX_SEQ_LEN = 256           # CPU 上 attention 再砍一半
    BATCH_SIZE = 8
    GRAD_ACCUM = 1
    MAX_STEPS = 2000            # 2000*8*256 ≈ 410 万 token
    LEARNING_RATE = 3e-4
    MIN_LR = 3e-5
    WARMUP_STEPS = 100
    WEIGHT_DECAY = 0.1
    BETAS = (0.9, 0.95)
    GRAD_CLIP = 1.0
    BF16 = False                # CPU 上用 fp32
    GRAD_CHECKPOINT = False
    COMPILE = False             # CPU 上 compile 没意义
    FUSED_ADAM = False          # CPU 不支持 fused
    GPU_DATA = False
    NATIVE_GQA = False          # CPU 的 SDPA 可能不支持 enable_gqa，走降级
    SAVE_EVERY = 400
    print("[config] CPU/核显模式：约 0.04B 小模型（有 GPU 会自动切回 1B）", flush=True)
else:
    # GPU 模式（AMD W7900D 48G / ROCm）：约 1.01B 参数
    VOCAB_SIZE = 32000
    D_MODEL = 1792
    N_LAYERS = 28
    N_HEADS = 16
    N_KV_HEADS = 4
    FFN_SIZE = 4864
    MAX_SEQ_LEN = 512
    BATCH_SIZE = 64
    GRAD_ACCUM = 1
    MAX_STEPS = 3000
    LEARNING_RATE = 3e-4
    MIN_LR = 3e-5
    WARMUP_STEPS = 200
    WEIGHT_DECAY = 0.1
    BETAS = (0.9, 0.95)
    GRAD_CLIP = 1.0
    BF16 = True
    GRAD_CHECKPOINT = False
    COMPILE = True
    FUSED_ADAM = True
    GPU_DATA = True
    NATIVE_GQA = True
    SAVE_EVERY = 500
    print("[config] GPU 模式：约 1.01B 模型", flush=True)

# 对齐阶段负载：CPU 极小，短时 GPU 中等，完整 GPU 全量
if CPU_MODE:
    ALIGN_SAMPLES = 2
    ALIGN_PROMPTS = 200
    ALIGN_NEW = 80
    ALIGN_STEPS = 150
elif SMALL_GPU:
    ALIGN_SAMPLES = 3
    ALIGN_PROMPTS = 600
    ALIGN_NEW = 100
    ALIGN_STEPS = 250
else:
    ALIGN_SAMPLES = 4
    ALIGN_PROMPTS = 3000
    ALIGN_NEW = 160
    ALIGN_STEPS = 400

CLIP_EVERY = 10

# ===== 权重回传 =====
SYNC_EVERY = 100
STATUS_EVERY = 10
GH_TOKEN = ""
SYNC_REPO = "door-studio/llm-from-scratch"
SYNC_BRANCH = "weights"

# 路径
DATA_DIR = "data"
TOKENIZER_DIR = "tokenizer"
CKPT_DIR = "checkpoints"
LOG_DIR = "logs"
SAMPLE_DIR = "samples"

LOG_EVERY = 10
SEED = 42
