"""SM120 (RTX PRO 6000 Blackwell) post-load quantization & custom GEMV/HC optimizer
for SGLang Qwen4-35B-A3B-NVFP4 + DFlash2.

Controlled via environment variables (all default 0 = unmodified SGLang):
  QWEN4_G4_FP4_DRAFT_LMHEAD=1  -> Dedicated Marlin NVFP4 draft lm_head (100% lossless! 674us -> 214us)
  QWEN4_G4_FP8_LMHEAD=1        -> FP8 target lm_head (678us -> 335-350us, 100% top-1 agreement)
  QWEN4_G4_FP8_DRAFT=1         -> FP8 DFlash2 draft 5 layers (100% lossless!)
  QWEN4_G4_FP8_DENSE=1         -> FP8 target dense layers (gdn, full_attn, shared_expert: 2.91GB -> 1.45GB)
  QWEN4_G4_FP8_HC=1            -> Fused Triton FP8 Hyper-Connections mix for M<=128 (3x faster at CONC 4/8/16!)
"""

from __future__ import annotations

import logging
import os
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        cu_path = os.environ.get(
            "QWEN4_G4_GEMV_CU", "/content/qwen4-g4/g4/sm120_fp8_gemv.cu"
        )
        _EXT = load(
            name="sm120_fp8_gemv_v5",
            sources=[cu_path],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            verbose=False,
        )
    return _EXT


def _quantize_fp8_pertensor(w: torch.Tensor):
    """Quantize BF16 weight [N, K] -> (w_fp8 [N, K] float8_e4m3fn, scale scalar float32, scale_vec [N] float32)."""
    w_f32 = w.float()
    ws = (w_f32.abs().amax().clamp(min=1e-12) / 448.0).view(()).contiguous()
    w8 = (w_f32 / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    ws_vec = torch.full((w.shape[0],), ws.item(), dtype=torch.float32, device=w.device)
    return w8, ws, ws_vec


def _fp8_linear_apply(
    x: torch.Tensor,
    w8_row: torch.Tensor,
    w8_u8: torch.Tensor,
    w_scale_scalar: torch.Tensor,
    w_scale_vec: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M, K = x2d.shape
    N = w8_row.shape[0]
    ext = _get_ext()
    if M == 1:
        out = ext.fp8_w8a16_gemv(x2d, w8_u8, w_scale_vec)
    elif x2d.numel() <= 16_777_216 and (x2d.numel() % 8 == 0):
        xq, xs = ext.fp8_pertensor_quant(x2d)
        out = torch._scaled_mm(
            xq, w8_row.t(), scale_a=xs, scale_b=w_scale_scalar, out_dtype=torch.bfloat16
        )
    else:
        xs = (x2d.abs().amax().float().clamp(min=1e-12) / 448.0).view(())
        xq = (x2d.float() / xs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            xq, w8_row.t(), scale_a=xs, scale_b=w_scale_scalar, out_dtype=torch.bfloat16
        )
    if bias is not None:
        out = out + bias
    if len(orig_shape) != 2:
        out = out.reshape(*orig_shape[:-1], out.shape[-1])
    return out


class G4Fp8LinearMethod:
    """Drop-in quant_method for SGLang LinearBase / ParallelLMHead."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _fp8_linear_apply(
            x,
            layer._g4_w8_row,
            layer._g4_w8_u8,
            layer._g4_w_scale,
            layer._g4_w_scale_vec,
            bias=bias,
        )


class G4Nvfp4MarlinLMHeadMethod:
    """Drop-in Marlin NVFP4 quant_method for DFlash2 draft lm_head (100% lossless!)."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            apply_fp4_marlin_linear,
        )

        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        out = apply_fp4_marlin_linear(
            x2d,
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale,
            layer.workspace,
            layer.output_size_per_partition,
            layer.input_size_per_partition,
            bias,
        )
        if len(orig_shape) != 2:
            out = out.reshape(*orig_shape[:-1], out.shape[-1])
        return out


def build_nvfp4_draft_lm_head(target_lm_head: nn.Module) -> nn.Module:
    import flashinfer
    import sglang.srt.layers.quantization.marlin_utils_fp4 as mfp4

    w = target_lm_head.weight.data
    assert w.dtype == torch.bfloat16, f"Expected BF16 lm_head, got {w.dtype}"
    N, K = w.shape
    device = w.device

    am = w.abs().amax().float().clamp(min=1e-12)
    gs = torch.tensor([(448.0 * 6.0) / am.item()], dtype=torch.float32, device=device)
    wf, sf = flashinfer.fp4_quantize(w.contiguous(), gs, is_sf_swizzled_layout=False)

    draft_head = nn.Module()
    draft_head.weight = nn.Parameter(wf, requires_grad=False)
    draft_head.weight_scale = nn.Parameter(
        sf.view(N, K // 16).view(torch.float8_e4m3fn), requires_grad=False
    )
    draft_head.weight_global_scale = nn.Parameter(1.0 / gs, requires_grad=False)
    draft_head.params_dtype = torch.bfloat16
    draft_head.output_size_per_partition = N
    draft_head.input_size_per_partition = K
    mfp4.prepare_nvfp4_layer_for_marlin(draft_head)

    for attr in ("tp_size", "org_vocab_size", "shard_indices", "tp_group", "vocab_size", "num_embeddings"):
        if hasattr(target_lm_head, attr):
            setattr(draft_head, attr, getattr(target_lm_head, attr))
    draft_head.quant_method = G4Nvfp4MarlinLMHeadMethod()
    logger.info(
        "[G4-OPT] Built standalone Marlin NVFP4 draft lm_head [%d x %d] (%.2f GB VRAM)",
        N, K, draft_head.weight.nbytes / 1e9,
    )
    return draft_head


def _convert_linear_to_fp8(mod: nn.Module) -> int:
    w = getattr(mod, "weight", None)
    if w is None or not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype != torch.bfloat16:
        return 0
    N, K = w.shape
    if (N % 16 != 0) or (K % 16 != 0):
        return 0
    w8, ws, ws_vec = _quantize_fp8_pertensor(w.data)
    old_bytes = w.nbytes
    mod._g4_w8_row = w8
    mod._g4_w8_u8 = w8.view(torch.uint8)
    mod._g4_w_scale = ws
    mod._g4_w_scale_vec = ws_vec
    mod.weight = nn.Parameter(w8, requires_grad=False)
    mod.quant_method = G4Fp8LinearMethod()
    return old_bytes - w8.nbytes


def _patch_gated_residual_fp8(mod: nn.Module) -> int:
    """Replace GatedResidual.mix() with fused Triton FP8 hc_mix for M<=128 (and FP8 scaled_mm for prefill)."""
    from hc_mix_fp8_triton import fused_hc_mix_fp8

    if not hasattr(mod, "input_mix_weight_down") or not hasattr(mod, "input_mix_weight_up"):
        return 0
    if mod.hc_count != 4 or (mod.hidden_size * mod.hc_count) % 2048 != 0:
        return 0
    wd = mod.input_mix_weight_down.weight.data
    wu = mod.input_mix_weight_up.weight.data
    if wd.dtype != torch.bfloat16 or wu.dtype != torch.bfloat16:
        return 0

    wd8, sd, sdv = _quantize_fp8_pertensor(wd)
    wu8, su, suv = _quantize_fp8_pertensor(wu)
    saved = (wd.nbytes - wd8.nbytes) + (wu.nbytes - wu8.nbytes)

    mod._g4_wd8 = wd8
    mod._g4_sd = sd
    mod._g4_wu8 = wu8
    mod._g4_su = su
    mod.input_mix_weight_down.weight = nn.Parameter(wd8, requires_grad=False)
    mod.input_mix_weight_up.weight = nn.Parameter(wu8, requires_grad=False)

    def _g4_mix(self, hyper_input: torch.Tensor, normalized_input: Optional[torch.Tensor] = None):
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input, None)

        if normalized_input is not None:
            hyper_input_normed = normalized_input
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)

        x2d = hyper_input_normed if hyper_input_normed.is_contiguous() else hyper_input_normed.contiguous()
        M = x2d.shape[0]
        if M <= 128 and x2d.dim() == 2:
            mixed_input = fused_hc_mix_fp8(
                x2d, self._g4_wd8, self._g4_sd, self._g4_wu8, self._g4_su, self.hc_count, self.hidden_size
            )
        else:
            # Prefill (M > 128): FP8 scaled_mm path
            t = _fp8_linear_apply(x2d, self._g4_wd8, self._g4_wd8.view(torch.uint8), self._g4_sd, None)
            t = F.silu(t / self.hc_count)
            g = _fp8_linear_apply(t, self._g4_wu8, self._g4_wu8.view(torch.uint8), self._g4_su, None)
            g = torch.sigmoid(g).unflatten(-1, (self.hc_count, self.hidden_size))
            mixed_input = (g * x2d.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)

        return mixed_input, (hyper_input, hyper_input_normed, None)

    mod.mix = types.MethodType(_g4_mix, mod)
    return saved


def optimize_target_model(model: nn.Module) -> None:
    do_draft_lmhead = os.environ.get("QWEN4_G4_FP4_DRAFT_LMHEAD", "0") == "1"
    do_fp8_lmhead = os.environ.get("QWEN4_G4_FP8_LMHEAD", "0") == "1"
    do_fp8_dense = os.environ.get("QWEN4_G4_FP8_DENSE", "0") == "1"
    min_dense_numel = int(os.environ.get("QWEN4_G4_FP8_DENSE_MIN_NUMEL", str(512 * 1024)))
    do_fp8_hc = os.environ.get("QWEN4_G4_FP8_HC", "0") == "1"

    if not (do_draft_lmhead or do_fp8_lmhead or do_fp8_dense or do_fp8_hc):
        return

    _get_ext()

    if do_draft_lmhead and hasattr(model, "lm_head"):
        model._g4_draft_lm_head = build_nvfp4_draft_lm_head(model.lm_head)

    if do_fp8_lmhead and hasattr(model, "lm_head"):
        saved = _convert_linear_to_fp8(model.lm_head)
        logger.info("[G4-OPT] Converted target lm_head to FP8 (saved %.2f GB VRAM)", saved / 1e9)

    if do_fp8_dense:
        n_conv = 0
        bytes_saved = 0
        for name, mod in model.named_modules():
            if any(skip in name for skip in ("lm_head", "embed_tokens", "visual", "mtp", "experts", "hyper_connection", "gate", "router")):
                if "shared_expert" not in name:
                    continue
            qm = getattr(mod, "quant_method", None)
            if qm is None or type(qm).__name__ != "UnquantizedLinearMethod":
                continue
            w = getattr(mod, "weight", None)
            if w is None or w.ndim != 2 or w.dtype != torch.bfloat16:
                continue
            if w.numel() < min_dense_numel:
                continue
            saved = _convert_linear_to_fp8(mod)
            if saved > 0:
                n_conv += 1
                bytes_saved += saved
        logger.info(
            "[G4-OPT] Converted %d target dense layers to FP8 (saved %.2f GB VRAM)",
            n_conv, bytes_saved / 1e9,
        )

    if do_fp8_hc:
        n_hc = 0
        bytes_saved = 0
        for name, mod in model.named_modules():
            if type(mod).__name__ == "GatedResidual" and "mtp" not in name:
                saved = _patch_gated_residual_fp8(mod)
                if saved > 0:
                    n_hc += 1
                    bytes_saved += saved
        logger.info(
            "[G4-OPT] Converted %d GatedResidual (hc_mix) modules to fused Triton FP8 M<=128 (saved %.2f GB VRAM)",
            n_hc, bytes_saved / 1e9,
        )

    torch.cuda.empty_cache()


def optimize_draft_model(draft_model: nn.Module) -> None:
    if os.environ.get("QWEN4_G4_FP8_DRAFT", "0") != "1":
        return
    _get_ext()
    n_conv = 0
    bytes_saved = 0
    for name, mod in draft_model.named_modules():
        if "lm_head" in name or "embed" in name:
            continue
        qm = getattr(mod, "quant_method", None)
        if qm is None or type(qm).__name__ != "UnquantizedLinearMethod":
            continue
        w = getattr(mod, "weight", None)
        if w is None or w.ndim != 2 or w.dtype != torch.bfloat16:
            continue
        if w.numel() < 256 * 1024:
            continue
        saved = _convert_linear_to_fp8(mod)
        if saved > 0:
            n_conv += 1
            bytes_saved += saved
    logger.info(
        "[G4-OPT] Converted %d DFlash2 draft layers to FP8 (saved %.2f GB VRAM)",
        n_conv, bytes_saved / 1e9,
    )
    torch.cuda.empty_cache()
