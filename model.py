"""Decoder-only Transformer，GQA + RoPE + SwiGLU + RMSNorm，~1.02B。"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import *


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Rotary(nn.Module):
    """标准 RoPE，预计算 cos/sin 表。"""
    def __init__(self, head_dim, max_seq_len, theta=10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q, k):
        def rotate(x):
            x1, x2 = x[..., ::2], x[..., 1::2]
            return torch.stack((-x2, x1), dim=-1).flatten(-2)
        c, s = self.cos[:, :, :q.size(2)], self.sin[:, :, :q.size(2)]
        q = q * c + rotate(q) * s
        k = k * c + rotate(k) * s
        return q, k


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim = D_MODEL // N_HEADS
        self.n_rep = N_HEADS // N_KV_HEADS
        self.q = nn.Linear(D_MODEL, N_HEADS * self.head_dim, bias=False)
        self.k = nn.Linear(D_MODEL, N_KV_HEADS * self.head_dim, bias=False)
        self.v = nn.Linear(D_MODEL, N_KV_HEADS * self.head_dim, bias=False)
        self.o = nn.Linear(N_HEADS * self.head_dim, D_MODEL, bias=False)
        self.rope = Rotary(self.head_dim, MAX_SEQ_LEN, ROPE_THETA)
        # SDPA 原生 GQA 支持检测（PyTorch 2.5+），不支持就走复制降级
        import inspect
        self._native_gqa = NATIVE_GQA and "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, N_HEADS, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, N_KV_HEADS, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, N_KV_HEADS, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        if self._native_gqa:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(out.transpose(1, 2).contiguous().view(B, T, -1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm(D_MODEL)
        self.attn = Attention()
        self.norm2 = RMSNorm(D_MODEL)
        self.w1 = nn.Linear(D_MODEL, FFN_SIZE, bias=False)
        self.w3 = nn.Linear(D_MODEL, FFN_SIZE, bias=False)
        self.w2 = nn.Linear(FFN_SIZE, D_MODEL, bias=False)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        h = self.norm2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        if TIE_EMBEDDINGS:
            self.head.weight = self.embed.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        x = self.embed(idx)
        for b in self.blocks:
            if GRAD_CHECKPOINT and self.training:
                x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False)
            else:
                x = b(x)
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.9, top_k=50):
        for _ in range(max_new_tokens):
            idx_crop = idx[:, -MAX_SEQ_LEN:]
            logits = self(idx_crop)[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
