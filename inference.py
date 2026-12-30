"""Load the notebook checkpoint and generate with its original KV cache."""

from pathlib import Path
import threading

import torch
import torch.nn.functional as F

from model import ByteBPE, GPT, ModelConfig


class DemoEngine:
    def __init__(self, path):
        saved = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not all(key in saved for key in ("model", "config", "tokenizer")):
            raise ValueError("Checkpoint needs model, config and tokenizer entries.")
        self.cfg = ModelConfig(**saved["config"])
        cfg = self.cfg
        if not (cfg.n_embd > 0 and cfg.n_layers > 0 and cfg.n_heads > 0
                and cfg.n_kv_heads > 0 and cfg.block_size >= 4):
            raise ValueError("Invalid model dimensions in checkpoint.")
        if cfg.n_embd % cfg.n_heads or cfg.n_heads % cfg.n_kv_heads:
            raise ValueError("Checkpoint attention dimensions are incompatible.")
        if (cfg.n_embd // cfg.n_heads) % 2:
            raise ValueError("Rotary embeddings require an even head dimension.")
        self.tokenizer = ByteBPE.from_state_dict(saved["tokenizer"])
        if self.tokenizer.vocab_size != cfg.vocab_size:
            raise ValueError("Tokenizer vocabulary does not match model config.")
        if any(value is None for value in self.tokenizer.special.values()):
            raise ValueError("Checkpoint tokenizer is missing expected special tokens.")
        self.model = GPT(cfg)
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.eval()
        self.step = saved.get("step", "unknown")
        self.lock = threading.Lock()

    def prepare_prompt(self, prompt, max_new_tokens):
        if not prompt.strip():
            raise ValueError("Enter a prompt first.")
        if not 1 <= max_new_tokens < self.cfg.block_size:
            raise ValueError("Response length must fit inside the context window.")
        encoded = self.tokenizer.encode(prompt)
        keep = self.cfg.block_size - max_new_tokens - 1
        if keep < 1:
            raise ValueError("Leave room for at least one prompt token.")
        truncated = len(encoded) > keep
        ids = [self.tokenizer.special["BOS"]] + encoded[-keep:]
        return ids, truncated

    def stream(self, ids, max_new_tokens=96, temperature=0.8, top_k=40):
        if temperature <= 0 or not 1 <= max_new_tokens:
            raise ValueError("Temperature and response length must be positive.")
        if len(ids) + max_new_tokens > self.cfg.block_size:
            raise ValueError("Prompt and response exceed the context window.")
        # The shared model is read-only. Serialize generation to avoid CPU overload.
        with self.lock, torch.inference_mode():
            idx = torch.tensor([ids], dtype=torch.long)
            logits, _, cache = self.model(idx, use_cache=True)
            blocked = [i for name, i in self.tokenizer.special.items() if name != "EOS"]
            generated, emitted = [], ""
            for step in range(max_new_tokens):
                scores = logits[:, -1, :].float() / temperature
                scores[:, blocked] = float("-inf")
                k = max(1, min(int(top_k), scores.shape[-1]))
                cutoff = torch.topk(scores, k, dim=-1).values[:, -1:]
                scores = scores.masked_fill(scores < cutoff, float("-inf"))
                next_id = torch.multinomial(F.softmax(scores, dim=-1), 1)
                token = next_id.item()
                if token == self.tokenizer.special["EOS"]:
                    break
                generated.append(token)
                text = self.tokenizer.decode(generated)
                # Byte BPE can split UTF-8 characters across tokens. Wait until
                # their bytes form complete text instead of emitting replacement chars.
                if not text.endswith("\ufffd") and text.startswith(emitted):
                    chunk = text[len(emitted):]
                    if chunk:
                        yield chunk
                        emitted = text
                if step + 1 < max_new_tokens:
                    logits, _, cache = self.model(next_id, past_kv=cache, use_cache=True)
            # An incomplete final UTF-8 sequence is omitted from the visible output.
            text = self.tokenizer.decode(generated).rstrip("\ufffd")
            if text.startswith(emitted) and len(text) > len(emitted):
                yield text[len(emitted):]


def conversation_prompt(messages):
    """A plain-text experiment; the base model has not been chat fine-tuned."""
    recent = messages[-12:]
    parts = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in recent]
    return "\n".join(parts) + "\nAssistant:"
