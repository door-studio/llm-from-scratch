# 从零训练 1B 语言模型

从零（随机初始化）训练一个约 1B 参数的 decoder-only Transformer。
面向 AMD Radeon PRO W7900D 48G / ROCm 环境，但代码跨平台，Linux / Windows 均可。

## 短时 GPU 模式（4090 免费 2 小时这类）

有 GPU 但时间有限时，用 `SMALL=1` 切到 **0.11B + GPU 全加速**——三阶段 2 小时内跑完：

```bash
export SMALL=1       # Windows: set SMALL=1
python setup_cloud.py --fetch
python setup_cloud.py
```

- 模型 0.11B（12 层、512 维、上下文 512），bf16 + compile + fused AdamW 全开
- 预训练 2500 步（约 4100 万 token），SFT 和对齐也按短时降载
- 比 0.04B CPU 版强得多，2 小时的 4090 跑得完

## CPU / 核显模式（无 GPU 时自动启用）

代码**自动检测 GPU**：有 AMD/NVIDIA 卡 → 1B 模型；只有 CPU/核显 → 自动切 **0.04B 小模型**（8 层、上下文 256）。

- 本机 i5 跑 0.04B：预训练约几小时，SFT 几十分钟，对齐阶段已自动降载
- 小模型是"能对话、很笨"的水平——用来跑通三阶段流程、看清每一步在干什么
- 强制切换：`CPU_MODE=1 python setup_cloud.py`（强制小）/ `CPU_MODE=0`（强制大）
- 词表固定 32000（tokenizer 已按此训练），所以 embedding 占一半参数，这是下限

## 三阶段训练（关键）

**只做预训练 = 模型只会续写新闻，不会对话。** 必须三阶段齐全：

| 阶段 | 脚本 | 数据 | 作用 |
|---|---|---|---|
| 1. 预训练 | `train.py` | 文档语料（新闻/书籍） | 学语言规律 |
| 2. SFT | `sft.py` | 中文对话（Belle 4万条） | 学会「提问→回答」 |
| 3. 对齐 | `align.py` | 模型自己生成的优质回答 | 挑好答案再训，减少胡说 |

SFT 的关键：只在**助手回答**上算 loss，prompt 部分 mask 掉——否则模型学不会按指令说话。
对齐用的是拒绝采样微调（RFT），不是 DPO/PPO——1B 小模型上那俩容易训崩。

## 一键启动

```bash
python setup_cloud.py --fetch    # 下载语料（预训练 + 对话）
python setup_cloud.py            # 三阶段全跑：预训练 -> SFT -> 对齐 -> 验货
python setup_cloud.py --stage sft   # 只跑 SFT（已有预训练权重时）
python setup_cloud.py --stage align # 只跑对齐
python setup_cloud.py --check    # 只检查环境
```

脚本纯 Python，Linux / Windows 通吃。`torch.cuda` 在 ROCm 上就是 AMD 显卡。

## 语料

**仓库不保证自带语料**（GitHub 单文件 100MB 限制）。用 `--fetch` 从 HuggingFace 下载：

- 预训练：SkyPile 中文新闻（`fetch_data.py` 取前 60MB）
- 对话：Belle 1M 中文指令（`fetch_data.py` 取前 20MB，约 4 万条）

也可以自己往 `data/raw/` 放 `.txt`（纯文本）或 `.jsonl`（含 `text`/`content` 字段）。
改语料后删掉 `data/train.bin` 重新 prep。

数据越多越好。当前这批够跑通三阶段全流程，要出像样的模型得加量。

## 分步执行（可选）

```bash
pip install -r requirements.txt
python prep_data.py      # 训练 BPE tokenizer + 编码成 data/train.bin
python train.py          # 训练，每 500 步存 checkpoint
python train.py --resume # 续训
python sample.py         # 用最新 checkpoint 生成文本验货
```

## 模型架构

| 项 | 值 |
|---|---|
| 参数量 | 约 1.01B |
| d_model | 1792 |
| 层数 | 28 |
| 注意力 | 16 Q 头 / 4 KV 头（GQA） |
| FFN | 4864，SwiGLU |
| 位置编码 | RoPE |
| 归一化 | RMSNorm（pre-norm） |
| 词表 | 32000，BPE，输入输出嵌入绑定 |
| 上下文 | 512 |

配置都在 `config.py`，可直接改。

## 权重回传（训练时自动送到本地电脑）

云端训练时权重会自动回传到本仓库的 `weights` 分支，你在自己电脑上拉下来即可。

**云端设置一次**（启动训练前）：

```bash
export GH_TOKEN=你的GitHubToken   # 需要 repo 写权限
python setup_cloud.py
```

不设 token 也能训练，只是不回传——训练本身完全不受影响。

**本地拉取**：

```bash
python pull_weights.py --status  # 只看训练进度（step / loss / 速度）
python pull_weights.py           # 拉最新权重，拼成 weights_step_N.pt
```

回传机制：

- 状态（几 KB）每 10 步推一次，随时能看到进度
- 权重（约 2GB，切 80MB 片绕开 GitHub 单文件限制）每 500 步推一次；把 `config.py` 的 `SYNC_EVERY=1` 可改成每 10 步推一次
- 全程后台线程，**推送失败只记 `sync.log`，训练一步不停**
- 网络慢时自动合并任务，只推最新权重，不会堆积落后版本

## 速度优化（极速档）

为有时限的云实例压到最快，做了这些：

- 上下文 1024 → 512，batch 32 → 64（token/step 仍是 32768，但 attention 是 O(T²)，快 4 倍）
- 语料常驻显存，零 CPU→GPU 拷贝
- SDPA 原生 GQA（`enable_gqa`），不复制 KV 头（不支持自动降级）
- **去掉每步 `loss.item()` 的 GPU→CPU 同步**——这是隐形大瓶颈，现在只每 10 步同步一次
- 梯度裁剪从每步改成每 10 步一次
- checkpoint 分离：训练用全量（含优化器），回传用纯权重（不含优化器），省掉每次 10GB 的无效磁盘 IO
- fused AdamW + `torch.compile` + TF32 / bf16 低精度规约

显存吃紧就改 `config.py`：`GRAD_CHECKPOINT=True`。ROCm 上 compile 报错就 `COMPILE=False`、`NATIVE_GQA=False`。

## 重要提示

- **持久化**：AMD 云实例 24 小时销毁，临时区数据会删。把所有东西放 `/workspace`，代码、数据、checkpoint 都在那里。
- **续训**：`train.py --resume` 从最新 `checkpoints/step_*.pt` 接着训。积分每天可兑换，用它续训。
- **bf16 报错**：把 `config.py` 里 `BF16 = False`。
- **显存不够**：把 `config.py` 里 `GRAD_CHECKPOINT = True`（拿速度换显存）。
- **GitHub 仓库大小限制**：语料别塞太多，单文件上限 100MB。大规模语料建议在云机上直接下载到 `data/raw/`。
