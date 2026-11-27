"""Two-GPU Quantized FLUX-Makeup Engine for:
1. Deterministic baseline inference & reference condition strength (alpha) Pareto sweep.
2. Flow-GRPO SDE rollout sampling & exact step log-probability evaluation (with instant ref-policy toggle).
3. Rectified-Flow single-step x0_hat differentiable ReFL forward through checkpointed VAE on GPU 1.
"""

from __future__ import annotations

import gc
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt_utils
from diffusers import AutoencoderKL, BitsAndBytesConfig, FlowMatchEulerDiscreteScheduler
from einops import rearrange, repeat
from PIL import Image
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

from src.backbone.attn_processor import ControllableMakeupFluxAttnProcessor, ImageProjModel
from src.backbone.face_parser import FaceParser
from src.backbone.transformer_flux_patched import MakeupFluxTransformer2DModel


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def build_shifted_sigmas(num_steps: int, image_seq_len: int, device: torch.device) -> torch.Tensor:
    """Match FLUX FlowMatchEulerDiscreteScheduler shifted sigma schedule (from ~1.0 down to 0.0)."""
    mu = calculate_shift(image_seq_len)
    t = torch.linspace(1.0, 1.0 / num_steps, num_steps, dtype=torch.float64)
    # Flux time shift: exp(mu) / (exp(mu) + (1/t - 1)^1)
    sigmas = math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0))
    sigmas = torch.cat([sigmas, torch.zeros(1, dtype=torch.float64)], dim=0)
    return sigmas.to(device=device, dtype=torch.float32)


class FluxMakeupEngine:
    """Memory-efficient 2-GPU FLUX-Makeup engine (GPU 0: NF4 DiT + RefLoRA; GPU 1: VAE + FaceParser)."""

    def __init__(
        self,
        flux_kontext_dir: str | Path,
        flux_makeup_dir: str | Path,
        prompt_cache_path: str | Path,
        dit_device: str = "cuda:0",
        aux_device: str = "cuda:1",
        quantization: str = "nf4",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.flux_kontext_dir = Path(flux_kontext_dir)
        self.flux_makeup_dir = Path(flux_makeup_dir)
        self.prompt_cache_path = Path(prompt_cache_path)
        self.dit_device = torch.device(dit_device)
        self.aux_device = torch.device(aux_device)
        self.quantization = quantization
        self.dtype = dtype

        # 1. Load or precompute cached "makeup." text embeddings so T5-XXL never stays in VRAM
        self.prompt_embeds, self.pooled_prompt_embeds, self.text_ids = self._load_or_cache_prompt_embeds()

        # 2. Load VAE and FaceParser on aux_device (GPU 1)
        self.vae = AutoencoderKL.from_pretrained(
            str(self.flux_kontext_dir),
            subfolder="vae",
            torch_dtype=self.dtype,
        ).to(self.aux_device)
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad_(False)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)  # 8

        self.face_parser = FaceParser(self.flux_makeup_dir / "79999_iter.pth", device=self.aux_device)

        # 3. Load FLUX.1-Kontext-dev DiT on dit_device (GPU 0) with NF4 quantization
        quant_cfg = None
        if quantization == "nf4":
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif quantization == "int8":
            quant_cfg = BitsAndBytesConfig(load_in_8bit=True)

        load_kwargs = dict(subfolder="transformer", torch_dtype=self.dtype)
        if quant_cfg is not None:
            load_kwargs["quantization_config"] = quant_cfg
            load_kwargs["device_map"] = {"": self.dit_device.index or 0}

        self.transformer = MakeupFluxTransformer2DModel.from_pretrained(
            str(self.flux_kontext_dir), **load_kwargs
        )
        if quant_cfg is None:
            self.transformer.to(self.dit_device)

        # Freeze entire DiT backbone
        for p in self.transformer.parameters():
            p.requires_grad_(False)

        # 4. Install ControllableMakeupFluxAttnProcessor on all 57 attention blocks
        self.processors: Dict[str, ControllableMakeupFluxAttnProcessor] = {}
        for name in self.transformer.attn_processors.keys():
            if name.startswith("transformer_blocks") or name.startswith("single_transformer_blocks"):
                self.processors[name] = ControllableMakeupFluxAttnProcessor(inner_dim=3072, base_rank=1024).to(
                    device=self.dit_device, dtype=self.dtype
                )
        self.transformer.set_attn_processor(self.processors)

        # 5. Load FLUX-Makeup checkpoint.pt (RefLoRAInjector + ImageProjModel)
        self.ref_image_proj_model = ImageProjModel(in_channels=64, inner_dim=3072).to(
            device=self.dit_device, dtype=self.dtype
        )
        ckpt_path = self.flux_makeup_dir / "checkpoint.pt"
        state_dict = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        tr_sd = {k.replace("transformer.", ""): v for k, v in state_dict.items() if k.startswith("transformer.")}
        missing_tr, unexpected_tr = self.transformer.load_state_dict(tr_sd, strict=False)
        ref_sd = {
            k.replace("ref_image_proj_model.", ""): v
            for k, v in state_dict.items()
            if k.startswith("ref_image_proj_model.")
        }
        missing_ref, unexpected_ref = self.ref_image_proj_model.load_state_dict(ref_sd, strict=True)
        del state_dict, tr_sd, ref_sd
        gc.collect()

        # Freeze pretrained FLUX-Makeup weights by default (only residual post-LoRA will be trained)
        for proc in self.processors.values():
            for p in proc.parameters():
                p.requires_grad_(False)
        for p in self.ref_image_proj_model.parameters():
            p.requires_grad_(False)

        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(self.flux_kontext_dir), subfolder="scheduler"
        )
        self._img_tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
        self.post_lora_attached = False
        print(
            f"[FluxMakeupEngine] Ready | quant={quantization} | dit={self.dit_device} | aux={self.aux_device} "
            f"| processors={len(self.processors)} | ref_proj_missing={len(missing_ref)}",
            flush=True,
        )

    def _load_or_cache_prompt_embeds(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.prompt_cache_path.exists():
            cached = torch.load(str(self.prompt_cache_path), map_location="cpu", weights_only=True)
            return (
                cached["prompt_embeds"].to(self.dit_device, dtype=self.dtype),
                cached["pooled_prompt_embeds"].to(self.dit_device, dtype=self.dtype),
                cached["text_ids"].to(self.dit_device, dtype=self.dtype),
            )

        print("[FluxMakeupEngine] Caching text embeddings for prompt='makeup.' (one-time)...", flush=True)
        prompt = "makeup."
        tok1 = CLIPTokenizer.from_pretrained(str(self.flux_kontext_dir), subfolder="tokenizer")
        te1 = CLIPTextModel.from_pretrained(
            str(self.flux_kontext_dir), subfolder="text_encoder", torch_dtype=self.dtype
        ).to(self.aux_device)
        tok2 = T5TokenizerFast.from_pretrained(str(self.flux_kontext_dir), subfolder="tokenizer_2")
        te2 = T5EncoderModel.from_pretrained(
            str(self.flux_kontext_dir), subfolder="text_encoder_2", torch_dtype=self.dtype
        ).to(self.aux_device)

        with torch.no_grad():
            ids1 = tok1(
                [prompt], padding="max_length", max_length=tok1.model_max_length, truncation=True, return_tensors="pt"
            ).input_ids.to(self.aux_device)
            pooled = te1(ids1, output_hidden_states=False).pooler_output.to(dtype=self.dtype).cpu()

            ids2 = tok2(
                [prompt], padding="max_length", max_length=512, truncation=True, return_tensors="pt"
            ).input_ids.to(self.aux_device)
            embeds = te2(ids2, output_hidden_states=False)[0].to(dtype=self.dtype).cpu()
            text_ids = torch.zeros(embeds.shape[1], 3, dtype=self.dtype)

        self.prompt_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"prompt_embeds": embeds, "pooled_prompt_embeds": pooled, "text_ids": text_ids, "prompt": prompt},
            str(self.prompt_cache_path),
        )
        del te1, te2, tok1, tok2
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[FluxMakeupEngine] Cached prompt embeddings -> {self.prompt_cache_path}", flush=True)
        return (
            embeds.to(self.dit_device, dtype=self.dtype),
            pooled.to(self.dit_device, dtype=self.dtype),
            text_ids.to(self.dit_device, dtype=self.dtype),
        )

    # ---------- Control knobs & Post-Training LoRA management ----------

    def set_ref_strength(self, alpha: float | List[float] | Tuple[float, ...], mode: str = "attn_bias") -> None:
        val = [float(a) for a in alpha] if isinstance(alpha, (list, tuple)) else float(alpha)
        for proc in self.processors.values():
            proc.ref_strength = val
            proc.ref_strength_mode = mode

    def set_post_lora_scale(self, scale: float) -> None:
        for proc in self.processors.values():
            proc.post_lora_scale = float(scale)

    @contextmanager
    def reference_policy(self):
        """Temporarily disable residual post-LoRA to evaluate exact pretrained FLUX-Makeup reference policy."""
        prev = next(iter(self.processors.values())).post_lora_scale
        self.set_post_lora_scale(0.0)
        try:
            yield
        finally:
            self.set_post_lora_scale(prev)

    def attach_post_lora(self, rank: int = 16, alpha: float = 16.0, adapt_query: bool = True) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for proc in self.processors.values():
            proc.attach_post_lora(
                rank=rank, alpha=alpha, adapt_query=adapt_query, device=self.dit_device, dtype=self.dtype
            )
            for p in proc.post_lora_parameters():
                p.requires_grad_(True)
                params.append(p)
        self.post_lora_attached = True
        self.transformer.gradient_checkpointing = True
        print(
            f"[FluxMakeupEngine] Attached residual post-LoRA: rank={rank}, adapt_query={adapt_query}, "
            f"trainable_params={sum(p.numel() for p in params):,}",
            flush=True,
        )
        return params

    def save_post_lora(self, save_path: str | Path, metadata: Optional[dict] = None) -> None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        state = {name: proc.post_lora_state_dict() for name, proc in self.processors.items()}
        payload = {"post_lora": state, "metadata": metadata or {}}
        torch.save(payload, str(save_path))

    def load_post_lora(self, ckpt_path: str | Path) -> dict:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state = payload["post_lora"]
        first_proc_sd = next(iter(state.values()))
        rank = first_proc_sd["post_ref_k_down.weight"].shape[0]
        adapt_query = "post_q_down.weight" in first_proc_sd
        meta = payload.get("metadata", {})
        if not self.post_lora_attached:
            self.attach_post_lora(rank=rank, alpha=float(meta.get("lora_alpha", rank)), adapt_query=adapt_query)
        with torch.no_grad():
            for name, proc_sd in state.items():
                proc = self.processors[name]
                for k, v in proc_sd.items():
                    attr = k.replace(".weight", "")
                    getattr(proc, attr).weight.copy_(v.to(device=self.dit_device, dtype=self.dtype))
        self.set_post_lora_scale(1.0)
        return meta

    # ---------- Latent encoding / decoding helpers ----------

    @staticmethod
    def _prepare_latent_ids(h_half: int, w_half: int, first_col: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ids = torch.zeros(h_half, w_half, 3, dtype=torch.float32)
        ids[..., 0] = first_col
        ids[..., 1] = torch.arange(h_half)[:, None]
        ids[..., 2] = torch.arange(w_half)[None, :]
        return ids.reshape(h_half * w_half, 3).to(device=device, dtype=dtype)

    @staticmethod
    def _pack_latents(lat: torch.Tensor) -> torch.Tensor:
        return rearrange(lat, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)

    @staticmethod
    def _unpack_latents(lat: torch.Tensor, height: int, width: int, vae_scale_factor: int = 8) -> torch.Tensor:
        lh = 2 * (height // (vae_scale_factor * 2))
        lw = 2 * (width // (vae_scale_factor * 2))
        b, _, ch = lat.shape
        lat = lat.view(b, lh // 2, lw // 2, ch // 4, 2, 2)
        lat = lat.permute(0, 3, 1, 4, 2, 5).reshape(b, ch // 4, lh, lw)
        return lat

    @torch.no_grad()
    def encode_conditions(
        self,
        src_pil: Image.Image,
        ref_pil: Image.Image,
        height: int = 512,
        width: int = 512,
        mask_ref: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Encode source and BiSeNet-masked reference image into packed DiT conditioning tensors on dit_device."""
        src_resized = src_pil.convert("RGB").resize((width, height), Image.BICUBIC)
        ref_resized = ref_pil.convert("RGB").resize((width, height), Image.BICUBIC)
        if mask_ref:
            _, ref_masked = self.face_parser.mask_ref_for_flux_makeup(ref_resized)
        else:
            ref_masked = ref_resized

        src_t = self._img_tfm(src_resized).unsqueeze(0).to(self.aux_device, dtype=self.dtype)
        ref_t = self._img_tfm(ref_masked).unsqueeze(0).to(self.aux_device, dtype=self.dtype)

        src_lat = self.vae.encode(src_t).latent_dist.mode()
        src_lat = (src_lat - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        _, _, sh, sw = src_lat.shape
        src_packed = self._pack_latents(src_lat).to(self.dit_device, dtype=self.dtype)

        ref_lat = self.vae.encode(ref_t).latent_dist.mode()
        ref_lat = (ref_lat - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        _, _, rh, rw = ref_lat.shape
        ref_packed = self._pack_latents(ref_lat).to(self.dit_device, dtype=self.dtype)
        ref_proj = self.ref_image_proj_model(ref_packed)

        latent_ids = self._prepare_latent_ids(sh // 2, sw // 2, 0.0, self.dit_device, self.dtype)
        src_ids = self._prepare_latent_ids(sh // 2, sw // 2, 1.0, self.dit_device, self.dtype)
        ref_ids = self._prepare_latent_ids(rh // 2, rw // 2, 2.0, self.dit_device, self.dtype)
        ref_ids[:, 2] -= width // 16

        return {
            "src_hidden_states": src_packed,
            "ref_hidden_states": ref_proj,
            "img_ids": torch.cat([latent_ids, src_ids], dim=0),
            "ref_ids": ref_ids,
            "height": height,
            "width": width,
        }

    def decode_latents_to_tensor(self, latents: torch.Tensor, height: int, width: int, checkpointed: bool = False) -> torch.Tensor:
        """Decode packed latents on aux_device to float32 [0, 1] tensor (B, 3, H, W). Differentiable if grad enabled."""
        lat = self._unpack_latents(latents, height, width, self.vae_scale_factor).to(self.aux_device, dtype=self.dtype)
        lat = (lat / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        if checkpointed and torch.is_grad_enabled():
            img = ckpt_utils.checkpoint(lambda z: self.vae.decode(z, return_dict=False)[0], lat, use_reentrant=False)
        else:
            img = self.vae.decode(lat, return_dict=False)[0]
        return ((img.float() + 1.0) * 0.5).clamp(0.0, 1.0)

    @staticmethod
    def tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
        arr = (img_tensor[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr)

    def predict_velocity(
        self,
        latents: torch.Tensor,
        sigma: float | torch.Tensor,
        cond: Dict[str, torch.Tensor],
        guidance_scale: float = 2.5,
    ) -> torch.Tensor:
        """Single DiT forward returning predicted velocity v_theta on target latent tokens."""
        bsz = latents.shape[0]
        src_hs = cond["src_hidden_states"].expand(bsz, -1, -1)
        ref_hs = cond["ref_hidden_states"].expand(bsz, -1, -1)
        prompt_embeds = self.prompt_embeds.expand(bsz, -1, -1)
        pooled = self.pooled_prompt_embeds.expand(bsz, -1)

        model_in = torch.cat([latents, src_hs], dim=1)
        if not isinstance(sigma, torch.Tensor):
            t_in = torch.full((bsz,), float(sigma), device=self.dit_device, dtype=latents.dtype)
        else:
            t_in = sigma.to(device=self.dit_device, dtype=latents.dtype).expand(bsz)
        guidance = torch.full((bsz,), float(guidance_scale), device=self.dit_device, dtype=torch.float32)

        v_full = self.transformer(
            hidden_states=model_in,
            timestep=t_in,
            guidance=guidance,
            pooled_projections=pooled,
            encoder_hidden_states=prompt_embeds,
            txt_ids=self.text_ids,
            img_ids=cond["img_ids"],
            return_dict=False,
            ref_hidden_states=ref_hs,
            cond_img_ids=[cond["ref_ids"]],
        )[0]
        return v_full[:, : latents.size(1)]

    # ---------- Mode 1: Deterministic ODE Inference ----------

    @torch.no_grad()
    def infer(
        self,
        src_pil: Image.Image,
        ref_pil: Image.Image,
        ref_strength: float = 1.0,
        ref_strength_mode: str = "attn_bias",
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 20,
        guidance_scale: float = 2.5,
        seed: int = 42,
        cond: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Image.Image:
        self.set_ref_strength(ref_strength, mode=ref_strength_mode)
        if cond is None:
            cond = self.encode_conditions(src_pil, ref_pil, height=height, width=width)

        lh, lw = 2 * (height // 16), 2 * (width // 16)
        gen = torch.Generator(device=self.dit_device).manual_seed(seed)
        lat = torch.randn((1, 16, lh, lw), generator=gen, device=self.dit_device, dtype=self.dtype)
        lat = self._pack_latents(lat)

        sigmas = build_shifted_sigmas(num_inference_steps, lat.shape[1], self.dit_device)
        for i in range(num_inference_steps):
            s_cur, s_nxt = float(sigmas[i]), float(sigmas[i + 1])
            v = self.predict_velocity(lat, s_cur, cond, guidance_scale=guidance_scale)
            lat = (lat.float() + (s_nxt - s_cur) * v.float()).to(self.dtype)

        img_t = self.decode_latents_to_tensor(lat, height, width, checkpointed=False)
        return self.tensor_to_pil(img_t)

    @torch.no_grad()
    def infer_batch_alphas(
        self,
        src_pil: Image.Image,
        ref_pil: Image.Image,
        alphas: List[float],
        ref_strength_mode: str = "attn_bias",
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 20,
        guidance_scale: float = 2.5,
        seeds: Optional[List[int]] = None,
        cond: Optional[Dict[str, torch.Tensor]] = None,
        max_batch_size: int = 4,
    ) -> List[Image.Image]:
        """Fast batched multi-alpha inference sharing NF4 DiT weight reads across up to max_batch_size alphas."""
        if cond is None:
            cond = self.encode_conditions(src_pil, ref_pil, height=height, width=width)
        if seeds is None:
            seeds = [42] * len(alphas)

        lh, lw = 2 * (height // 16), 2 * (width // 16)
        outputs: List[Image.Image] = []
        for start in range(0, len(alphas), max_batch_size):
            chunk_a = alphas[start : start + max_batch_size]
            chunk_s = seeds[start : start + max_batch_size]
            bsz = len(chunk_a)
            self.set_ref_strength(chunk_a, mode=ref_strength_mode)

            lat_list = []
            for sd in chunk_s:
                gen = torch.Generator(device=self.dit_device).manual_seed(int(sd))
                lat_list.append(torch.randn((1, 16, lh, lw), generator=gen, device=self.dit_device, dtype=self.dtype))
            lat = self._pack_latents(torch.cat(lat_list, dim=0))

            sigmas = build_shifted_sigmas(num_inference_steps, lat.shape[1], self.dit_device)
            for i in range(num_inference_steps):
                s_cur, s_nxt = float(sigmas[i]), float(sigmas[i + 1])
                v = self.predict_velocity(lat, s_cur, cond, guidance_scale=guidance_scale)
                lat = (lat.float() + (s_nxt - s_cur) * v.float()).to(self.dtype)

            for b in range(bsz):
                img_t = self.decode_latents_to_tensor(lat[b : b + 1], height, width, checkpointed=False)
                outputs.append(self.tensor_to_pil(img_t))
        return outputs

    @torch.no_grad()
    def infer_batch_sources(
        self,
        src_pils: List[Image.Image],
        ref_pil: Image.Image,
        ref_strength: float = 1.0,
        ref_strength_mode: str = "attn_bias",
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 12,
        guidance_scale: float = 2.5,
        seeds: Optional[List[int]] = None,
        max_batch_size: int = 3,
    ) -> List[Image.Image]:
        """Transfer one reference makeup onto multiple distinct bare source IDs in a single batched NF4 DiT pass."""
        if seeds is None:
            seeds = [42 + i for i in range(len(src_pils))]
        self.set_ref_strength(ref_strength, mode=ref_strength_mode)

        # Encode reference once
        ref_cond0 = self.encode_conditions(src_pils[0], ref_pil, height=height, width=width)
        ref_hs = ref_cond0["ref_hidden_states"]
        img_ids = ref_cond0["img_ids"]
        ref_ids = ref_cond0["ref_ids"]

        # Encode all sources via VAE on GPU 1
        src_packed_list = [ref_cond0["src_hidden_states"]]
        for sp in src_pils[1:]:
            src_resized = sp.convert("RGB").resize((width, height), Image.BICUBIC)
            src_t = self._img_tfm(src_resized).unsqueeze(0).to(self.aux_device, dtype=self.dtype)
            src_lat = self.vae.encode(src_t).latent_dist.mode()
            src_lat = (src_lat - self.vae.config.shift_factor) * self.vae.config.scaling_factor
            src_packed_list.append(self._pack_latents(src_lat).to(self.dit_device, dtype=self.dtype))

        lh, lw = 2 * (height // 16), 2 * (width // 16)
        outputs: List[Image.Image] = []
        for start in range(0, len(src_pils), max_batch_size):
            chunk_src = torch.cat(src_packed_list[start : start + max_batch_size], dim=0)
            chunk_seeds = seeds[start : start + max_batch_size]
            bsz = len(chunk_seeds)
            cond = {
                "src_hidden_states": chunk_src,
                "ref_hidden_states": ref_hs.expand(bsz, -1, -1),
                "img_ids": img_ids,
                "ref_ids": ref_ids,
                "height": height,
                "width": width,
            }
            lat_list = []
            for sd in chunk_seeds:
                gen = torch.Generator(device=self.dit_device).manual_seed(int(sd))
                lat_list.append(torch.randn((1, 16, lh, lw), generator=gen, device=self.dit_device, dtype=self.dtype))
            lat = self._pack_latents(torch.cat(lat_list, dim=0))

            sigmas = build_shifted_sigmas(num_inference_steps, lat.shape[1], self.dit_device)
            for i in range(num_inference_steps):
                s_cur, s_nxt = float(sigmas[i]), float(sigmas[i + 1])
                v = self.predict_velocity(lat, s_cur, cond, guidance_scale=guidance_scale)
                lat = (lat.float() + (s_nxt - s_cur) * v.float()).to(self.dtype)

            for b in range(bsz):
                img_t = self.decode_latents_to_tensor(lat[b : b + 1], height, width, checkpointed=False)
                outputs.append(self.tensor_to_pil(img_t))
        return outputs

    # ---------- Mode 2: Flow-GRPO SDE Rollout & Exact Log-Prob ----------

    @staticmethod
    def _sde_step_mean_std(
        latents: torch.Tensor,
        velocity: torch.Tensor,
        sigma_t: float,
        sigma_next: float,
        sde_noise_scale: float = 0.7,
    ) -> Tuple[torch.Tensor, float]:
        """Flow-GRPO (arXiv:2505.05470) SDE discretization for Rectified Flow.
        Given x_t and velocity v = x_1 - x_0:
          dt = sigma_next - sigma_t < 0
          sigma_safe = min(sigma_t, 0.995)
          g_t = sde_noise_scale * sqrt(sigma_safe / (1 - sigma_safe))
          drift_sde = v + (g_t^2 / (2 * sigma_safe)) * (x_t + (1 - sigma_safe) * v)
          mean_next = x_t + drift_sde * dt
          std_next  = g_t * sqrt(|dt|)
        """
        dt = sigma_next - sigma_t  # negative
        abs_dt = max(abs(dt), 1e-6)
        if sigma_next <= 1e-5 or sde_noise_scale <= 0.0:
            mean = latents.float() + dt * velocity.float()
            return mean, 0.0

        s_safe = min(max(sigma_t, 1e-4), 0.985)
        g_t = sde_noise_scale * math.sqrt(s_safe / max(1.0 - s_safe, 1e-4))
        # Clamp g_t for numerical stability at very high sigma
        g_t = min(g_t, 2.5)
        drift = velocity.float() + (g_t * g_t / (2.0 * s_safe)) * (latents.float() + (1.0 - s_safe) * velocity.float())
        mean = latents.float() + drift * dt
        std = g_t * math.sqrt(abs_dt)
        return mean, std

    @staticmethod
    def _gaussian_logprob(x_next: torch.Tensor, mean: torch.Tensor, std: float, scale: float = 1024.0) -> torch.Tensor:
        """Scaled Gaussian log-probability (true sum over 65,536 dims divided by 64 = mean * 1024).

        Unscaled mean() over 65,536 latent elements shrinks policy gradients by ~65,536x (gnorm ~ 1e-4);
        scaling by 1024 restores O(0.1-1.0) gradient norms while keeping exp(lp_new - lp_old) numerically stable.
        """
        var = std * std
        lp = -0.5 * (((x_next.float() - mean.float()) ** 2) / var + math.log(2.0 * math.pi * var))
        return lp.mean(dim=(1, 2)) * scale  # shape (B,)

    @torch.no_grad()
    def sample_grpo_rollout(
        self,
        cond: Dict[str, torch.Tensor],
        ref_strength: float = 1.0,
        ref_strength_mode: str = "attn_bias",
        num_steps: int = 12,
        guidance_scale: float = 2.5,
        sde_noise_scale: float = 0.7,
        seed: int = 42,
        init_latents: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Run one Flow-GRPO SDE rollout and store compact CPU trajectory for exact log-prob re-evaluation."""
        self.set_ref_strength(ref_strength, mode=ref_strength_mode)
        height, width = int(cond["height"]), int(cond["width"])
        lh, lw = 2 * (height // 16), 2 * (width // 16)

        gen = torch.Generator(device=self.dit_device).manual_seed(seed)
        if init_latents is None:
            lat = self._pack_latents(torch.randn((1, 16, lh, lw), generator=gen, device=self.dit_device, dtype=self.dtype))
        else:
            lat = init_latents.to(self.dit_device, dtype=self.dtype).clone()

        sigmas = build_shifted_sigmas(num_steps, lat.shape[1], self.dit_device)
        traj_x = [lat.detach().cpu()]
        old_logprobs: List[float] = []
        ref_logprobs: List[float] = []

        for i in range(num_steps):
            s_cur, s_nxt = float(sigmas[i]), float(sigmas[i + 1])
            v = self.predict_velocity(lat, s_cur, cond, guidance_scale=guidance_scale)
            mean, std = self._sde_step_mean_std(lat, v, s_cur, s_nxt, sde_noise_scale=sde_noise_scale)
            if std > 0.0:
                noise = torch.randn(lat.shape, generator=gen, device=self.dit_device, dtype=torch.float32)
                x_next = (mean + std * noise).to(self.dtype)
                lp_old = float(self._gaussian_logprob(x_next, mean, std).item())
                with self.reference_policy():
                    v_ref = self.predict_velocity(lat, s_cur, cond, guidance_scale=guidance_scale)
                    mean_ref, _ = self._sde_step_mean_std(lat, v_ref, s_cur, s_nxt, sde_noise_scale=sde_noise_scale)
                    lp_ref = float(self._gaussian_logprob(x_next, mean_ref, std).item())
            else:
                x_next = mean.to(self.dtype)
                lp_old = 0.0
                lp_ref = 0.0

            old_logprobs.append(lp_old)
            ref_logprobs.append(lp_ref)
            lat = x_next
            traj_x.append(lat.detach().cpu())

        img_t = self.decode_latents_to_tensor(lat, height, width, checkpointed=False)
        pil_img = self.tensor_to_pil(img_t)
        return {
            "pil": pil_img,
            "image_tensor": img_t.detach().cpu(),
            "traj_x": traj_x,
            "sigmas": sigmas.detach().cpu().tolist(),
            "old_logprobs": old_logprobs,
            "ref_logprobs": ref_logprobs,
            "ref_strength": float(ref_strength),
        }

    @torch.no_grad()
    def sample_grpo_rollout_group(
        self,
        cond: Dict[str, torch.Tensor],
        alphas: List[float],
        ref_strength_mode: str = "attn_bias",
        num_steps: int = 12,
        guidance_scale: float = 2.5,
        sde_noise_scale: float = 0.7,
        seeds: Optional[List[int]] = None,
        init_latents: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, object]]:
        """Batched Flow-GRPO SDE rollout for G group members simultaneously (~4-5x faster on NF4 DiT)."""
        g_size = len(alphas)
        if seeds is None:
            seeds = [42 + i for i in range(g_size)]
        self.set_ref_strength(alphas, mode=ref_strength_mode)
        height, width = int(cond["height"]), int(cond["width"])
        lh, lw = 2 * (height // 16), 2 * (width // 16)

        gens = [torch.Generator(device=self.dit_device).manual_seed(int(sd)) for sd in seeds]
        if init_latents is None:
            lat = self._pack_latents(
                torch.cat(
                    [torch.randn((1, 16, lh, lw), generator=gen, device=self.dit_device, dtype=self.dtype) for gen in gens],
                    dim=0,
                )
            )
        else:
            lat = init_latents.to(self.dit_device, dtype=self.dtype).expand(g_size, -1, -1).clone()

        sigmas = build_shifted_sigmas(num_steps, lat.shape[1], self.dit_device)
        per_member_traj: List[List[torch.Tensor]] = [[lat[g : g + 1].detach().cpu()] for g in range(g_size)]
        per_member_old_lp: List[List[float]] = [[] for _ in range(g_size)]

        for i in range(num_steps):
            s_cur, s_nxt = float(sigmas[i]), float(sigmas[i + 1])
            v = self.predict_velocity(lat, s_cur, cond, guidance_scale=guidance_scale)
            mean, std = self._sde_step_mean_std(lat, v, s_cur, s_nxt, sde_noise_scale=sde_noise_scale)
            if std > 0.0:
                noise = torch.cat(
                    [torch.randn((1, lat.shape[1], lat.shape[2]), generator=gen, device=self.dit_device, dtype=torch.float32) for gen in gens],
                    dim=0,
                )
                x_next = (mean + std * noise).to(self.dtype)
                lp_old = self._gaussian_logprob(x_next, mean, std).detach().cpu().tolist()
            else:
                x_next = mean.to(self.dtype)
                lp_old = [0.0] * g_size

            lat = x_next
            for g in range(g_size):
                per_member_traj[g].append(lat[g : g + 1].detach().cpu())
                per_member_old_lp[g].append(float(lp_old[g]))

        sigmas_list = sigmas.detach().cpu().tolist()
        results: List[Dict[str, object]] = []
        for g in range(g_size):
            img_t = self.decode_latents_to_tensor(lat[g : g + 1], height, width, checkpointed=False)
            results.append(
                {
                    "pil": self.tensor_to_pil(img_t),
                    "image_tensor": img_t.detach().cpu(),
                    "traj_x": per_member_traj[g],
                    "sigmas": sigmas_list,
                    "old_logprobs": per_member_old_lp[g],
                    "ref_strength": float(alphas[g]),
                }
            )
        return results

    def eval_grpo_step_logprob(
        self,
        cond: Dict[str, torch.Tensor],
        x_t: torch.Tensor,
        x_next: torch.Tensor,
        sigma_t: float,
        sigma_next: float,
        ref_strength: float = 1.0,
        ref_strength_mode: str = "attn_bias",
        guidance_scale: float = 2.5,
        sde_noise_scale: float = 0.7,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable step log-prob log pi_theta(x_next | x_t) and velocity MSE anchor vs reference policy."""
        self.set_ref_strength(ref_strength, mode=ref_strength_mode)
        x_t_dev = x_t.to(self.dit_device, dtype=self.dtype)
        x_next_dev = x_next.to(self.dit_device, dtype=self.dtype)
        v = self.predict_velocity(x_t_dev, sigma_t, cond, guidance_scale=guidance_scale)
        mean, std = self._sde_step_mean_std(x_t_dev, v, sigma_t, sigma_next, sde_noise_scale=sde_noise_scale)
        lp = self._gaussian_logprob(x_next_dev, mean, std)

        with torch.no_grad(), self.reference_policy():
            v_ref = self.predict_velocity(x_t_dev, sigma_t, cond, guidance_scale=guidance_scale)
        kl_vel = ((v.float() - v_ref.float()) ** 2).mean()
        return lp.squeeze(0), kl_vel

    # ---------- Mode 3: Rectified-Flow Single-Step x0_hat Differentiable ReFL ----------

    def refl_forward_x0_image(
        self,
        cond: Dict[str, torch.Tensor],
        step_idx: int,
        num_steps: int = 12,
        ref_strength: float = 1.0,
        ref_strength_mode: str = "attn_bias",
        guidance_scale: float = 2.5,
        seed: int = 42,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Run no_grad ODE up to step_idx, then 1 differentiable DiT velocity step -> x0_hat -> checkpointed VAE decode.

        Returns:
            pred_img: (1, 3, H, W) float32 [0, 1] on aux_device WITH grad_fn connected to GPU 0 post-LoRA!
            anchor_loss: scalar velocity L2 distance to frozen reference FLUX-Makeup policy on dit_device.
            sigma_t: sampled sigma value at step_idx.
        """
        self.set_ref_strength(ref_strength, mode=ref_strength_mode)
        height, width = int(cond["height"]), int(cond["width"])
        lh, lw = 2 * (height // 16), 2 * (width // 16)

        gen = torch.Generator(device=self.dit_device).manual_seed(seed)
        lat = self._pack_latents(torch.randn((1, 16, lh, lw), generator=gen, device=self.dit_device, dtype=self.dtype))
        sigmas = build_shifted_sigmas(num_steps, lat.shape[1], self.dit_device)

        with torch.no_grad():
            for i in range(step_idx):
                s_cur, s_nxt = float(sigmas[i]), float(sigmas[i + 1])
                v = self.predict_velocity(lat, s_cur, cond, guidance_scale=guidance_scale)
                lat = (lat.float() + (s_nxt - s_cur) * v.float()).to(self.dtype)

        # Differentiable single-step x0_hat prediction at sigma_t
        sigma_t = float(sigmas[step_idx])
        lat_in = lat.detach()
        v_theta = self.predict_velocity(lat_in, sigma_t, cond, guidance_scale=guidance_scale)

        # Anchor regularization against frozen reference FLUX-Makeup velocity
        with torch.no_grad(), self.reference_policy():
            v_ref = self.predict_velocity(lat_in, sigma_t, cond, guidance_scale=guidance_scale)
        anchor_loss = ((v_theta.float() - v_ref.float()) ** 2).mean()

        # Rectified Flow linear path: x_t = (1 - t) * x_0 + t * x_1, v = x_1 - x_0 => x_0 = x_t - t * v
        x0_hat = lat_in.float() - sigma_t * v_theta.float()
        pred_img = self.decode_latents_to_tensor(x0_hat, height, width, checkpointed=True)
        return pred_img, anchor_loss, sigma_t
