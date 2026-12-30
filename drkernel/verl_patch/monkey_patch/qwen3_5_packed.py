# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3.5 packed-sequence support backported from VERL v0.9.0.

The legacy DrKernel worker packs multiple samples into one batch row. Qwen3.5
contains causal convolutions and recurrent GatedDeltaNet layers, so those
operations must receive the original sample boundaries. This module patches
only Qwen3.5 packed forwards; ordinary padded forwards keep using the installed
Transformers implementation.
"""

from importlib import import_module
from functools import lru_cache
from inspect import signature
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from verl.utils.ulysses import (
    get_ulysses_sequence_parallel_group,
    get_ulysses_sequence_parallel_world_size,
)


_ORIGINAL_DECODER_FORWARDS = {}
_ORIGINAL_GDN_FORWARDS = {}


def _lookup_original_forward(registry: dict, instance):
    for cls in type(instance).__mro__:
        if cls in registry:
            return registry[cls]
    raise KeyError(f"No original forward registered for {type(instance)!r}")


def _call_accepts_kwarg(fn, name: str) -> bool:
    params = signature(fn).parameters
    return name in params or any(param.kind == param.VAR_KEYWORD for param in params.values())


def _cpu_offsets(cu_seqlens: torch.LongTensor, cu_seqlens_cpu: Optional[torch.LongTensor]) -> list[int]:
    offsets = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu()
    return offsets.tolist()


def _split_packed_args(
    cu_seqlens: torch.LongTensor,
    tensors: tuple[torch.Tensor, ...],
    cu_seqlens_cpu: Optional[torch.LongTensor] = None,
    dim: int = 1,
):
    offsets = _cpu_offsets(cu_seqlens, cu_seqlens_cpu)
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        if end < start:
            raise ValueError(f"Packed sequence offsets must be nondecreasing, got {start} -> {end}.")
        if end == start:
            continue
        chunks = []
        for tensor in tensors:
            split_dim = dim if dim >= 0 else tensor.ndim + dim
            slices = [slice(None)] * tensor.ndim
            slices[split_dim] = slice(start, end)
            chunks.append(tensor[tuple(slices)])
        yield tuple(chunks)


def _prepare_packed_seq_idx(cu_seqlens: torch.LongTensor, cu_seqlens_cpu: Optional[torch.LongTensor]):
    try:
        from fla.ops.utils import prepare_sequence_ids

        return prepare_sequence_ids(cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu).to(torch.int32).unsqueeze(0)
    except Exception:
        offsets = _cpu_offsets(cu_seqlens, cu_seqlens_cpu)
        seq_idx = [
            torch.full((end - start,), i, device=cu_seqlens.device, dtype=torch.int32)
            for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))
        ]
        return torch.cat(seq_idx, dim=0).unsqueeze(0)


class _ConvPrefixExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tails: torch.Tensor, group: dist.ProcessGroup):
        from fla.ops.cp.comm import conv_cp_send_recv_fwd

        ctx.group = group
        return conv_cp_send_recv_fwd(tails.contiguous(), group)

    @staticmethod
    def backward(ctx, grad_prefix: torch.Tensor):
        from fla.ops.cp.comm import conv_cp_send_recv_bwd

        return conv_cp_send_recv_bwd(grad_prefix.contiguous(), ctx.group), None


def _build_fla_cp_context(
    cu_seqlens: torch.LongTensor,
    cu_seqlens_cpu: Optional[torch.LongTensor],
    conv_kernel_size: int,
):
    group = get_ulysses_sequence_parallel_group()
    if group is None:
        return None
    from fla.ops.cp.context import build_cp_context

    return build_cp_context(
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        group=group,
        conv1d_kernel_size=conv_kernel_size,
    )


def _prepend_cp_conv_prefix(mixed_qkv: torch.Tensor, cp_context) -> tuple[torch.Tensor, int]:
    prefix_len = max(int(cp_context.conv1d_kernel_size or 0) - 1, 0)
    if prefix_len == 0:
        return mixed_qkv, 0

    if mixed_qkv.shape[-1] >= prefix_len:
        tails = mixed_qkv[..., -prefix_len:]
    else:
        tails = F.pad(mixed_qkv, (prefix_len - mixed_qkv.shape[-1], 0))

    prefix = _ConvPrefixExchange.apply(tails, cp_context.group)
    valid_prefix_len = min(prefix_len, int(cp_context.pre_num_conv_tokens or 0))
    if valid_prefix_len < prefix_len:
        prefix = prefix.clone()
        prefix[..., : prefix_len - valid_prefix_len] = 0
    return torch.cat((prefix, mixed_qkv), dim=-1), prefix_len


def _as_channel_last_conv1d_input(x: torch.Tensor) -> torch.Tensor:
    if x.stride(1) == 1:
        return x
    return x.transpose(1, 2).contiguous().transpose(1, 2)


def _prepare_cp_conv_seq_idx(
    cu_seqlens: torch.LongTensor,
    cu_seqlens_cpu: Optional[torch.LongTensor],
    prefix_len: int,
):
    seq_idx = _prepare_packed_seq_idx(cu_seqlens, cu_seqlens_cpu)
    if prefix_len == 0:
        return seq_idx
    prefix_idx = seq_idx[:, :1].expand(seq_idx.shape[0], prefix_len)
    return torch.cat((prefix_idx, seq_idx), dim=1)


def _packed_causal_conv1d_fallback(
    self,
    mixed_qkv: torch.Tensor,
    cu_seqlens: torch.LongTensor,
    cu_seqlens_cpu: Optional[torch.LongTensor] = None,
):
    module = import_module(self.__class__.__module__)
    activation = module.ACT2FN[self.activation]
    outputs = []
    for (segment,) in _split_packed_args(cu_seqlens, (mixed_qkv,), cu_seqlens_cpu=cu_seqlens_cpu, dim=2):
        outputs.append(activation(self.conv1d(segment)[:, :, : segment.shape[-1]]))
    return torch.cat(outputs, dim=-1)


@lru_cache(maxsize=1)
def _external_causal_conv1d():
    try:
        from causal_conv1d import causal_conv1d_fn

        if _call_accepts_kwarg(causal_conv1d_fn, "seq_idx"):
            return causal_conv1d_fn
    except (ImportError, TypeError, ValueError):
        pass
    return None


@lru_cache(maxsize=None)
def _fla_chunk_gated_delta_rule_supports(name: str) -> bool:
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        return _call_accepts_kwarg(chunk_gated_delta_rule, name)
    except (ImportError, TypeError, ValueError):
        return False


def _packed_chunk_gated_delta_rule(
    self,
    query,
    key,
    value,
    g,
    beta,
    cu_seqlens,
    cu_seqlens_cpu,
    cp_context=None,
):
    module = import_module(self.__class__.__module__)
    chunk_gated_delta_rule = module.torch_chunk_gated_delta_rule
    kwargs = {
        "g": g,
        "beta": beta,
        "initial_state": None,
        "output_final_state": False,
        "use_qk_l2norm_in_kernel": True,
    }

    if cp_context is not None:
        if not _fla_chunk_gated_delta_rule_supports("cp_context"):
            raise NotImplementedError("Qwen3.5 Ulysses SP requires FLA cp_context support.")
        kwargs["cp_context"] = cp_context
        return chunk_gated_delta_rule(query, key, value, **kwargs)

    if _fla_chunk_gated_delta_rule_supports("cu_seqlens"):
        kwargs["cu_seqlens"] = cu_seqlens
        if _fla_chunk_gated_delta_rule_supports("cu_seqlens_cpu"):
            kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu
        return chunk_gated_delta_rule(query, key, value, **kwargs)

    outputs = []
    for q_i, k_i, v_i, g_i, beta_i in _split_packed_args(
        cu_seqlens, (query, key, value, g, beta), cu_seqlens_cpu=cu_seqlens_cpu
    ):
        split_kwargs = dict(kwargs)
        split_kwargs["g"] = g_i
        split_kwargs["beta"] = beta_i
        out_i, _ = chunk_gated_delta_rule(q_i, k_i, v_i, **split_kwargs)
        outputs.append(out_i)
    return torch.cat(outputs, dim=1), None


def qwen3_5_gated_delta_net_forward(
    self,
    hidden_states: torch.Tensor,
    cache_params=None,
    attention_mask: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    cu_seqlens_cpu: Optional[torch.LongTensor] = None,
    **kwargs,
):
    original_forward = _lookup_original_forward(_ORIGINAL_GDN_FORWARDS, self)
    if cu_seqlens is None:
        return original_forward(
            self,
            hidden_states=hidden_states,
            cache_params=cache_params,
            attention_mask=attention_mask,
            **kwargs,
        )
    if cache_params is not None:
        raise NotImplementedError("Packed Qwen3.5 linear attention does not support cached forward.")

    module = import_module(self.__class__.__module__)
    hidden_states = module.apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape
    if batch_size != 1:
        raise ValueError("Packed Qwen3.5 linear attention expects batch size 1.")

    cp_context = None
    model_cu_seqlens = cu_seqlens
    model_cu_seqlens_cpu = cu_seqlens_cpu
    total_seq_len = int(cu_seqlens[-1].item())
    ulysses_sp_size = get_ulysses_sequence_parallel_world_size()
    if total_seq_len != seq_len:
        if ulysses_sp_size <= 1 or total_seq_len % ulysses_sp_size != 0 or seq_len != total_seq_len // ulysses_sp_size:
            raise ValueError(f"Packed cu_seqlens end {total_seq_len} does not match seq_len {seq_len}.")
        cp_context = _build_fla_cp_context(cu_seqlens, cu_seqlens_cpu, self.conv_kernel_size)
        model_cu_seqlens = cp_context.cu_seqlens
        model_cu_seqlens_cpu = cp_context.cu_seqlens_cpu

    mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
    z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    causal_conv1d_fn = _external_causal_conv1d()
    if causal_conv1d_fn is not None:
        conv_prefix_len = 0
        conv_input = mixed_qkv
        if cp_context is not None:
            conv_input, conv_prefix_len = _prepend_cp_conv_prefix(mixed_qkv, cp_context)
        conv_input = _as_channel_last_conv1d_input(conv_input)
        seq_idx = _prepare_cp_conv_seq_idx(model_cu_seqlens, model_cu_seqlens_cpu, conv_prefix_len)
        conv_output = causal_conv1d_fn(
            x=conv_input,
            weight=self.conv1d.weight.squeeze(1),
            bias=self.conv1d.bias,
            activation=self.activation,
            seq_idx=seq_idx,
        )
        mixed_qkv = conv_output[..., conv_prefix_len:] if conv_prefix_len else conv_output
    elif cp_context is not None:
        mixed_qkv, conv_prefix_len = _prepend_cp_conv_prefix(mixed_qkv, cp_context)
        conv_cu_seqlens = model_cu_seqlens + conv_prefix_len
        conv_cu_seqlens[0] = 0
        conv_cu_seqlens_cpu = None
        if model_cu_seqlens_cpu is not None:
            conv_cu_seqlens_cpu = model_cu_seqlens_cpu + conv_prefix_len
            conv_cu_seqlens_cpu[0] = 0
        mixed_qkv = _packed_causal_conv1d_fallback(
            self, mixed_qkv, conv_cu_seqlens, conv_cu_seqlens_cpu
        )[..., conv_prefix_len:]
    else:
        mixed_qkv = _packed_causal_conv1d_fallback(
            self, mixed_qkv, model_cu_seqlens, model_cu_seqlens_cpu
        )

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

    core_attn_out, _ = _packed_chunk_gated_delta_rule(
        self,
        query,
        key,
        value,
        g,
        beta,
        model_cu_seqlens,
        model_cu_seqlens_cpu,
        cp_context,
    )
    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    core_attn_out = self.norm(core_attn_out, z).reshape(batch_size, seq_len, -1)
    return self.out_proj(core_attn_out)


def qwen3_5_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values=None,
    **kwargs,
):
    cu_seqlens = kwargs.pop("cu_seqlens", None)
    cu_seqlens_cpu = kwargs.pop("cu_seqlens_cpu", None)
    original_forward = _lookup_original_forward(_ORIGINAL_DECODER_FORWARDS, self)
    if cu_seqlens is None:
        return original_forward(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )

    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    layer_type = getattr(self, "block_type", getattr(self, "layer_type", None))
    if layer_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
    elif layer_type == "full_attention":
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            **kwargs,
        )
    else:
        raise ValueError(f"Unsupported Qwen3.5 layer type: {layer_type!r}")

    hidden_states = residual + hidden_states
    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    if isinstance(hidden_states, tuple):
        hidden_states = hidden_states[0]
    return residual + hidden_states


_QWEN3_5_CLASS_SPECS = {
    "qwen3_5_text": (
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "Qwen3_5DecoderLayer",
        "Qwen3_5GatedDeltaNet",
    ),
    "qwen3_5": (
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "Qwen3_5DecoderLayer",
        "Qwen3_5GatedDeltaNet",
    ),
    "qwen3_5_moe_text": (
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        "Qwen3_5MoeDecoderLayer",
        "Qwen3_5MoeGatedDeltaNet",
    ),
    "qwen3_5_moe": (
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        "Qwen3_5MoeDecoderLayer",
        "Qwen3_5MoeGatedDeltaNet",
    ),
}

# Model types whose packed (remove-padding) forward MUST receive cu_seqlens.
QWEN3_5_PACKED_MODEL_TYPES = frozenset(_QWEN3_5_CLASS_SPECS)


def has_recurrent_packed_layers(model) -> bool:
    """True if the module tree contains a GatedDeltaNet (recurrent + causal conv) layer.

    Such layers leak recurrent/conv state across samples when several samples are
    packed into one row without explicit boundaries.
    """
    modules = model.modules() if hasattr(model, "modules") else ()
    return any(type(m).__name__.endswith("GatedDeltaNet") for m in modules)


def requires_packed_cu_seqlens(model) -> bool:
    """Single source of truth for whether packed forwards must pass cu_seqlens."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    return model_type in QWEN3_5_PACKED_MODEL_TYPES or has_recurrent_packed_layers(model)


def apply_qwen3_5_packed_patch(model) -> bool:
    """Patch Qwen3.5 classes and return whether a supported model was patched."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    spec = _QWEN3_5_CLASS_SPECS.get(model_type)
    if spec is None:
        return False

    module = import_module(spec[0])
    decoder_class = getattr(module, spec[1])
    gdn_class = getattr(module, spec[2])
    if decoder_class not in _ORIGINAL_DECODER_FORWARDS:
        _ORIGINAL_DECODER_FORWARDS[decoder_class] = decoder_class.forward
        decoder_class.forward = qwen3_5_decoder_layer_forward
    if gdn_class not in _ORIGINAL_GDN_FORWARDS:
        _ORIGINAL_GDN_FORWARDS[gdn_class] = gdn_class.forward
        gdn_class.forward = qwen3_5_gated_delta_net_forward
    return True
