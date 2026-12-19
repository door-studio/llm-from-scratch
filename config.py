"""1B 模型从零训练配置 —— AMD Radeon PRO W7900D 48G / ROCm"""

# 模型架构（约 1.01B 参数）
VOCAB_SIZE = 32000
D_MODEL = 1792
N_LAYERS = 28
N_HEADS = 16             # 必须能被 N_KV_HEADS 整除
N_KV_HEADS = 4           # GQA：KV 头数，显存和速度都省（16/4=4）
FFN_SIZE = 4864          # SwiGLU 中间维度
MAX_SEQ_LEN = 512         # attention 是 O(T^2)，砍一半快 4 倍；token/step 用 batch 补回
ROPE_THETA = 10000.0
TIE_EMBEDDINGS = True

# 训练超参
BATCH_SIZE = 64          # 64*512 = 32768 token/步，token 数不变但 attention 快 4 倍
GRAD_ACCUM = 1           # 之前是 16*2，现在等价但少一半 kernel launch
LEARNING_RATE = 3e-4
MIN_LR = 3e-5
WARMUP_STEPS = 200
MAX_STEPS = 3000
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0

# 精度与显存
BF16 = True
GRAD_CHECKPOINT = False

# ===== 速度优化 =====
COMPILE = True           # torch.compile，通常快 1.5-2x；ROCm 报错就改 False
FUSED_ADAM = True        # 融合 AdamW，明显更快；不支持会自动回退
GPU_DATA = True          # 整个语料常驻显存，去掉每步 CPU->GPU 拷贝（最大提速点）
NATIVE_GQA = True        # 用 SDPA 原生 GQA，不复制 KV 头
CLIP_EVERY = 10          # 梯度裁剪每 10 步一次（每步做全参 reduce 很贵）

# ===== 权重回传（非阻塞，失败不影响训练）=====
SYNC_EVERY = 100         # 每隔多少步回传一次模型权重；设 1 = 每步都尝试（带宽吃紧，会自动合并为最新）
STATUS_EVERY = 10        # 每隔多少步回传一次状态（几 KB）
GH_TOKEN = ""            # 留空则读环境变量 GH_TOKEN
SYNC_REPO = "door-studio/llm-from-scratch"
SYNC_BRANCH = "weights"  # 权重放独立分支，不污染主分支

# 路径
DATA_DIR = "data"
TOKENIZER_DIR = "tokenizer"
CKPT_DIR = "checkpoints"
LOG_DIR = "logs"
SAMPLE_DIR = "samples"

# 日志
LOG_EVERY = 10
SAVE_EVERY = 500
SEED = 42
