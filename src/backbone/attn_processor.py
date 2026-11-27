"""Upgraded FLUX-Makeup Attention Processor supporting:
1. Exact reference condition injection strength control (alpha via attention logit bias + optional value scale),
   matching pretrained FLUX-Makeup bit-for-bit at alpha=1.0.
2. Zero-initialized residual post-training LoRA adapters for GRPO & ReFL with instant reference-policy toggle
   (post_lora_scale=0.0 -> reference policy, 1.0 -> adapted policy) at zero extra backbone VRAM.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.normalization import RMSNorm


class ImageProjModel(nn.Module):
    """Reference latent projection matching 360CVGroup/FLUX-Makeup checkpoint.pt."""

    def __init__(self, in_channels: int = 64, inner_dim: int = 3072):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, inner_dim),
        )
        self.norm = nn.LayerNorm(inner_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(hidden_states))


class ControllableMakeupFluxAttnProcessor(nn.Module):
    """Drop-in replacement for MakeupFluxAttnProcessor with strength perturbation & residual post-training LoRA."""

    def __init__(self, inner_dim: int = 3072, base_rank: int = 1024, post_lora_rank: int = 0):
        super().__init__()
        self.inner_dim = inner_dim
        self.base_rank = base_rank

        # Pretrained FLUX-Makeup RefLoRAInjector weights (names MUST match checkpoint.pt)
        self.ref_to_k_lora_down = nn.Linear(inner_dim, base_rank, bias=False)
        self.ref_to_k_lora_up = nn.Linear(base_rank, inner_dim, bias=False)
        self.ref_to_v_lora_down = nn.Linear(inner_dim, base_rank, bias=False)
        self.ref_to_v_lora_up = nn.Linear(base_rank, inner_dim, bias=False)
        nn.init.kaiming_uniform_(self.ref_to_k_lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.ref_to_k_lora_up.weight)
        nn.init.kaiming_uniform_(self.ref_to_v_lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.ref_to_v_lora_up.weight)
        self.ref_norm_k = RMSNorm(128, eps=1e-5, elementwise_affine=False)

        # Runtime control knobs (stored on module so they survive gradient_checkpointing cleanly)
        self.ref_strength: float = 1.0
        self.ref_strength_mode: str = "attn_bias"  # "attn_bias" | "value_scale" | "both"
        self.post_lora_scale: float = 1.0
        self.post_lora_rank: int = 0

        # Residual post-training LoRA (optional, attached via attach_post_lora)
        self.post_ref_k_down: Optional[nn.Linear] = None
        self.post_ref_k_up: Optional[nn.Linear] = None
        self.post_ref_v_down: Optional[nn.Linear] = None
        self.post_ref_v_up: Optional[nn.Linear] = None
        self.post_q_down: Optional[nn.Linear] = None
        self.post_q_up: Optional[nn.Linear] = None
        self.post_lora_alpha: float = 1.0

        if post_lora_rank > 0:
            self.attach_post_lora(rank=post_lora_rank, alpha=float(post_lora_rank))

    def attach_post_lora(
        self,
        rank: int = 16,
        alpha: float = 16.0,
        adapt_query: bool = True,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Attach zero-initialized residual LoRA layers for GRPO / ReFL fine-tuning."""
        dev = device or self.ref_to_k_lora_down.weight.device
        self.post_lora_rank = rank
        self.post_lora_alpha = alpha / float(rank)

        def _make_pair():
            down = nn.Linear(self.inner_dim, rank, bias=False, device=dev, dtype=dtype)
            up = nn.Linear(rank, self.inner_dim, bias=False, device=dev, dtype=dtype)
            nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5))
            nn.init.zeros_(up.weight)
            return down, up

        self.post_ref_k_down, self.post_ref_k_up = _make_pair()
        self.post_ref_v_down, self.post_ref_v_up = _make_pair()
        if adapt_query:
            self.post_q_down, self.post_q_up = _make_pair()
        else:
            self.post_q_down, self.post_q_up = None, None
        self.post_lora_scale = 1.0

    def post_lora_parameters(self):
        for mod in (
            self.post_ref_k_down,
            self.post_ref_k_up,
            self.post_ref_v_down,
            self.post_ref_v_up,
            self.post_q_down,
            self.post_q_up,
        ):
            if mod is not None:
                yield from mod.parameters()

    def post_lora_state_dict(self) -> dict[str, torch.Tensor]:
        names = (
            "post_ref_k_down",
            "post_ref_k_up",
            "post_ref_v_down",
            "post_ref_v_up",
            "post_q_down",
            "post_q_up",
        )
        sd = {}
        for n in names:
            mod = getattr(self, n, None)
            if mod is not None:
                sd[f"{n}.weight"] = mod.weight.detach().cpu()
        return sd

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        cond_image_rotary_emb: Optional[torch.Tensor] = None,
        ref_hidden_states: Optional[torch.Tensor] = None,
    ) -> torch.FloatTensor:
        batch_size = hidden_states.shape[0] if encoder_hidden_states is None else encoder_hidden_states.shape[0]

        query = attn.to_q(hidden_states)
        if self.post_q_down is not None and self.post_lora_scale != 0.0:
            delta_q = self.post_q_up(self.post_q_down(hidden_states.to(self.post_q_down.weight.dtype)))
            query = query + (self.post_lora_alpha * self.post_lora_scale) * delta_q.to(query.dtype)

        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if encoder_hidden_states is not None:
            enc_q = attn.add_q_proj(encoder_hidden_states)
            enc_k = attn.add_k_proj(encoder_hidden_states)
            enc_v = attn.add_v_proj(encoder_hidden_states)

            enc_q = enc_q.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            enc_k = enc_k.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            enc_v = enc_v.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if attn.norm_added_q is not None:
                enc_q = attn.norm_added_q(enc_q)
            if attn.norm_added_k is not None:
                enc_k = attn.norm_added_k(enc_k)

            query = torch.cat([enc_q, query], dim=2)
            key = torch.cat([enc_k, key], dim=2)
            value = torch.cat([enc_v, value], dim=2)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb)
            key = apply_rotary_emb(key, image_rotary_emb)

        sdpa_mask = attention_mask
        is_batch_alpha = isinstance(self.ref_strength, (list, tuple))
        has_ref = False
        if ref_hidden_states is not None:
            if is_batch_alpha:
                has_ref = any(float(a) > 1e-6 for a in self.ref_strength)
            else:
                has_ref = float(self.ref_strength) > 1e-6

        if has_ref:
            ref_in = ref_hidden_states.to(self.ref_to_k_lora_down.weight.dtype)
            ref_k = self.ref_to_k_lora_up(self.ref_to_k_lora_down(ref_in))
            ref_v = self.ref_to_v_lora_up(self.ref_to_v_lora_down(ref_in))

            if self.post_ref_k_down is not None and self.post_lora_scale != 0.0:
                scale = self.post_lora_alpha * self.post_lora_scale
                ref_k = ref_k + scale * self.post_ref_k_up(self.post_ref_k_down(ref_in))
                ref_v = ref_v + scale * self.post_ref_v_up(self.post_ref_v_down(ref_in))

            if self.ref_strength_mode in ("value_scale", "both"):
                if is_batch_alpha:
                    a_vec = torch.tensor(
                        [float(a) for a in self.ref_strength], device=ref_v.device, dtype=ref_v.dtype
                    ).view(batch_size, 1, 1)
                    ref_v = ref_v * a_vec
                elif float(self.ref_strength) != 1.0:
                    ref_v = ref_v * float(self.ref_strength)

            ref_k = ref_k.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            ref_v = ref_v.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if self.ref_norm_k is not None:
                ref_k = self.ref_norm_k(ref_k)
            if cond_image_rotary_emb is not None:
                ref_k = apply_rotary_emb(ref_k, cond_image_rotary_emb[0])

            base_kv_len = key.shape[2]
            ref_len = ref_k.shape[2]
            key = torch.cat([key, ref_k.to(key.dtype)], dim=2)
            value = torch.cat([value, ref_v.to(value.dtype)], dim=2)

            if self.ref_strength_mode in ("attn_bias", "both"):
                if is_batch_alpha:
                    b_vals = [
                        math.log(float(a)) if float(a) > 1e-6 else -1e4 for a in self.ref_strength
                    ]
                    bias = torch.zeros((batch_size, 1, 1, base_kv_len + ref_len), device=query.device, dtype=query.dtype)
                    bias[..., base_kv_len:] = torch.tensor(b_vals, device=query.device, dtype=query.dtype).view(batch_size, 1, 1, 1)
                    sdpa_mask = bias if sdpa_mask is None else (sdpa_mask + bias)
                elif abs(float(self.ref_strength) - 1.0) > 1e-6:
                    bias_val = math.log(float(self.ref_strength))
                    bias = torch.zeros((1, 1, 1, base_kv_len + ref_len), device=query.device, dtype=query.dtype)
                    bias[..., base_kv_len:] = bias_val
                    sdpa_mask = bias if sdpa_mask is None else (sdpa_mask + bias)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False
        )

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            enc_len = encoder_hidden_states.shape[1]
            encoder_hidden_states, hidden_states = hidden_states[:, :enc_len], hidden_states[:, enc_len:]
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
            return hidden_states, encoder_hidden_states
        return hidden_states
