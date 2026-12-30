"""Model architecture copied from sciencegpt_v2.ipynb; no training runs on import."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 512
    n_embd: int = 384
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2

class ByteBPE:
    SPECIALS = (
        "BOS", "EOS", "PAD", "SYSTEM", "USER",
        "ASSISTANT", "TOOL_CALL", "TOOL_RESULT"
    )

    def __init__(self, backend):
        self.backend = backend
        self.vocab_size = backend.get_vocab_size()

        self.special = {
            name: backend.token_to_id(f"<|{name}|>")
            for name in self.SPECIALS
        }

        self.special_by_id = {
            i: name for name, i in self.special.items()
        }

    @classmethod
    def train(cls, text, vocab_target):

        backend = Tokenizer(models.BPE())

        backend.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )

        backend.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_target,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[
                f"<|{name}|>" for name in cls.SPECIALS
            ]
        )

        backend.train_from_iterator(
            [text],
            trainer=trainer
        )

        return cls(backend)

    def encode(self, text):
        return self.backend.encode(
            text, add_special_tokens=False
        ).ids

    def decode(self, ids):
        return self.backend.decode(
            [int(i) for i in ids],
            skip_special_tokens=True
        )

    def state_dict(self):
        return {"tokenizer_json": self.backend.to_str()}

    @classmethod
    def from_state_dict(cls, state):
        return cls(
            Tokenizer.from_str(state["tokenizer_json"])
        )

class RMSNorm(nn.Module):
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(C))
        self.eps = eps
    def forward(self, x):
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight.to(x.dtype)

class SwiGLU(nn.Module):
    def __init__(self, C):
        super().__init__()
        hidden = 16 * math.ceil((8*C/3)/16)
        self.gate = nn.Linear(C, hidden, bias=False)
        self.up = nn.Linear(C, hidden, bias=False)
        self.down = nn.Linear(hidden, C, bias=False)
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, base=10_000):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, positions):
        # x: (B, H, T, D); angles: (T, D/2)
        angles = positions.float()[:, None] * self.inv_freq.float()[None, :]
        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even*cos - odd*sin, even*sin + odd*cos), dim=-1).flatten(-2)

class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.H = cfg.n_heads
        self.Hkv = cfg.n_kv_heads
        self.D = cfg.n_embd // cfg.n_heads
        self.groups = self.H // self.Hkv
        self.q_proj = nn.Linear(cfg.n_embd, self.H*self.D, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, self.Hkv*self.D, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, self.Hkv*self.D, bias=False)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.rope = RotaryEmbedding(self.D)

    def forward(self, x, positions, cache=None, use_cache=False):
        B, T, C = x.shape
        q = self.q_proj(x).view(B,T,self.H,self.D).transpose(1,2)
        k = self.k_proj(x).view(B,T,self.Hkv,self.D).transpose(1,2)
        v = self.v_proj(x).view(B,T,self.Hkv,self.D).transpose(1,2)
        q = self.rope(q, positions)
        k = self.rope(k, positions)
        if cache is not None:
            if T != 1:
                raise ValueError("Cached decoding expects exactly one new token")
            old_k, old_v = cache
            k = torch.cat((old_k,k), dim=-2)
            v = torch.cat((old_v,v), dim=-2)
        new_cache = (k, v) if use_cache else None
        k_attn = k.repeat_interleave(self.groups, dim=1)
        v_attn = v.repeat_interleave(self.groups, dim=1)
        out = F.scaled_dot_product_attention(q, k_attn, v_attn, dropout_p=0.0, is_causal=(cache is None))
        out = out.transpose(1,2).contiguous().view(B,T,C)
        return self.out_proj(out), new_cache

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = GroupedQueryAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.ffn = SwiGLU(cfg.n_embd)
    def forward(self, x, positions, cache=None, use_cache=False):
        a, new_cache = self.attn(self.ln1(x), positions, cache, use_cache)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, new_cache

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, past_kv=None, use_cache=False):
        B,T = idx.shape
        if T == 0:
            raise ValueError("Input must contain at least one token")
        if past_kv is not None and (not use_cache or targets is not None or T != 1):
            raise ValueError("Cache is for one-token inference, not training")
        past_len = 0 if past_kv is None else past_kv[0][0].shape[-2]
        if past_len + T > self.cfg.block_size:
            raise ValueError("Context length exceeded")
        positions = torch.arange(past_len, past_len+T, device=idx.device)
        x = self.token_embedding(idx)
        caches = []
        for i, block in enumerate(self.blocks):
            old = None if past_kv is None else past_kv[i]
            x, new = block(x, positions, old, use_cache)
            if use_cache:
                caches.append(new)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1), ignore_index=-100)
        return logits, loss, tuple(caches) if use_cache else None
