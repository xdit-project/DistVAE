from typing import Any

import torch
import torch.nn as nn

from distvae.modules.adapters.diffusers_blocks import (
    HUNYUAN_VIDEO_15,
    QWEN_IMAGE,
    WAN,
    block,
    resolved,
)
from distvae.modules.adapters.layers.norm_adapters import GroupNormAdapter
from distvae.modules.patch_utils import gather_patches
from distvae.utils import ParallelContext, normalize_patch_dim

WanAttentionBlock = block(WAN, "WanAttentionBlock")
QwenImageAttentionBlock = block(QWEN_IMAGE, "QwenImageAttentionBlock")
HunyuanVideo15AttnBlock = block(HUNYUAN_VIDEO_15, "HunyuanVideo15AttnBlock")

# The most fp32 attention scores band_attention holds at once, per batch element. A band's
# queries against a 2048x2048 image's keys would otherwise take 2 GiB, and the softmax as much
# again.
_SCORE_BYTES = 256 * 2**20
# torch.mm(..., out_dtype=torch.float32) multiplies half-precision inputs with fp32 output, as
# flash attention keeps its scores. Releases before it, and CPUs, upcast the inputs instead.
_MM_OUT_DTYPE = "out_dtype" in (torch.mm.__doc__ or "")


def _scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    if q.dtype == torch.float32:
        return torch.mm(q, k.t())
    if _MM_OUT_DTYPE and q.is_cuda:
        return torch.mm(q, k.t(), out_dtype=torch.float32)
    return torch.mm(q.float(), k.float().t())


def band_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, frames: int = 1
) -> torch.Tensor:
    """softmax(q k^T / sqrt(d)) v for one head, scores in fp32, a block of query rows at a time

    q is [batch, queries, d] and k, v are [batch, keys, d]. With frames > 1 both sequences hold
    that many frames one after another, and a query sees its own frame and the ones before it,
    the causal mask HunyuanVideo's attention builds. Each frame's queries are multiplied by the
    keys they may see only, so the masked half is never computed and no mask exists.

    Flash attention parallelises over blocks of queries, so on the one head a VAE has, its time
    hardly falls when a rank brings only its own band's queries. Two GEMMs do fall with them.
    """
    batch, queries, dim = q.shape
    keys = k.shape[1]
    if queries % frames or keys % frames:
        raise ValueError(f"{queries} queries and {keys} keys do not split into {frames} frames")
    per_frame, keys_per_frame = queries // frames, keys // frames
    scale = dim**-0.5
    out = torch.empty_like(q)
    for b in range(batch):
        for frame in range(frames):
            seen = keys if frames == 1 else (frame + 1) * keys_per_frame
            rows = max(1, _SCORE_BYTES // (4 * seen))
            start = frame * per_frame
            for first in range(start, start + per_frame, rows):
                last = min(first + rows, start + per_frame)
                scores = _scores(q[b, first:last], k[b, :seen]).mul_(scale)
                weights = torch.softmax(scores, dim=-1).to(q.dtype)
                torch.mm(weights, v[b, :seen], out=out[b, first:last])
    return out


class _BandAttentionAdapter(nn.Module):
    """A single-head attention block run on this rank's band, gathering only keys and values

    GatheredAttentionAdapter hands the wrapped block the whole image, so every rank computes
    every position's output and keeps its own. Where a block's norm and projections each read
    one position, a band can compute its own queries, keys and values. Only the keys and values
    need gathering, and each rank computes only its band's output. Subclasses know the layout of
    the block they wrap.
    """

    def __init__(self, module: nn.Module, parallel_context: ParallelContext = None) -> None:
        super().__init__()
        if not isinstance(parallel_context, ParallelContext):
            raise TypeError(f"{type(self).__name__} requires a ParallelContext")
        self.module = module
        self.parallel_context = parallel_context

    def _gather(self, keys_values: torch.Tensor) -> torch.Tensor:
        """Every rank's keys and values, [N, 2C, ..., H, W], from this rank's band of them"""
        patch_dim = keys_values.ndim + normalize_patch_dim(
            self.parallel_context.patch_dim, keys_values.ndim, spatial_only=True
        )
        patches, _ = gather_patches(keys_values.contiguous(), self.parallel_context)
        return torch.cat(patches, dim=patch_dim)

    @staticmethod
    def _sequences(band: torch.Tensor, whole: torch.Tensor, channels: int):
        """Queries from [N, C, ...] and keys and values from [N, 2C, ...] as [N, positions, C]"""
        q = band.flatten(2).transpose(1, 2).contiguous()
        kv = whole.flatten(2).transpose(1, 2)
        return q, kv[..., :channels].contiguous(), kv[..., channels:].contiguous()


class WanAttentionBandAdapter(_BandAttentionAdapter):
    """Wan's and Qwen-Image's attention block: one head per frame, RMS norm, 1x1 projections"""

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        m = self.module
        batch, channels, frames, height, width = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        qkv = m.to_qkv(m.norm(y))
        q, k, v = self._sequences(qkv[:, :channels], self._gather(qkv[:, channels:]), channels)
        y = band_attention(q, k, v).transpose(1, 2).reshape(batch * frames, channels, height, width)
        y = m.proj(y).view(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)
        return y + x


class HunyuanVideo15AttentionBandAdapter(_BandAttentionAdapter):
    """HunyuanVideo 1.5's attention block: one head over every frame, each seeing its own and earlier ones"""

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        m = self.module
        y = m.norm(x)
        q = m.to_q(y)
        channels, frames = q.shape[1], q.shape[2]
        q, k, v = self._sequences(q, self._gather(torch.cat([m.to_k(y), m.to_v(y)], dim=1)), channels)
        y = band_attention(q, k, v, frames=frames).transpose(1, 2).reshape(x.shape)
        return m.proj_out(y) + x


class DiffusersAttentionBandAdapter(_BandAttentionAdapter):
    """diffusers' `Attention` as VAE mid blocks build it: GroupNorm, one head, a residual

    Takes [B, C, H, W], or [B, C, F, H, W] with `causal_frames`, where a position sees its own
    frame and the ones before it, as HunyuanVideo's mid block masks it. The GroupNorm's
    statistics are summed across ranks.
    """

    def __init__(
        self,
        module: nn.Module,
        parallel_context: ParallelContext = None,
        causal_frames: bool = False,
    ) -> None:
        super().__init__(module, parallel_context=parallel_context)
        if not self.supports(module):
            raise ValueError(
                f"{type(self).__name__} takes a single-head self-attention with a GroupNorm, a "
                f"residual and diffusers' own processor"
            )
        self.group_norm = GroupNormAdapter(module.group_norm, parallel_context=parallel_context)
        self.causal_frames = causal_frames

    @staticmethod
    def supports(module: nn.Module) -> bool:
        """Whether the band computes what `module`'s own processor would"""
        return (
            type(getattr(module, "processor", None)).__name__ in ("AttnProcessor", "AttnProcessor2_0")
            and module.heads == 1
            and module.scale_qk
            and module.residual_connection
            and not module.is_cross_attention
            and isinstance(module.group_norm, nn.GroupNorm)
            and module.spatial_norm is None
            and getattr(module, "norm_q", None) is None
            and getattr(module, "norm_k", None) is None
            and module.to_q.out_features == module.to_q.in_features
        )

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        m = self.module
        batch, channels = x.shape[:2]
        sequence = self.group_norm(x).flatten(2).transpose(1, 2)
        q = m.to_q(sequence).contiguous()
        kv = torch.cat([m.to_k(sequence), m.to_v(sequence)], dim=-1)
        kv = self._gather(kv.transpose(1, 2).reshape(batch, 2 * channels, *x.shape[2:]))
        kv = kv.flatten(2).transpose(1, 2)
        k, v = kv[..., :channels].contiguous(), kv[..., channels:].contiguous()
        frames = x.shape[2] if self.causal_frames else 1
        y = band_attention(q, k, v, frames=frames)
        y = m.to_out[1](m.to_out[0](y)).transpose(1, 2).reshape(x.shape)
        return (y + x) / m.rescale_output_factor


_BAND_ADAPTERS = (
    (resolved(WanAttentionBlock, QwenImageAttentionBlock), WanAttentionBandAdapter),
    (resolved(HunyuanVideo15AttnBlock), HunyuanVideo15AttentionBandAdapter),
)


def attention_adapter(module: nn.Module, parallel_context: ParallelContext = None) -> nn.Module:
    """Shard an attention block: on the band where its layout is known, else by gathering its input"""
    for supported, adapter in _BAND_ADAPTERS:
        if supported and isinstance(module, supported):
            return adapter(module, parallel_context=parallel_context)
    return GatheredAttentionAdapter(module, parallel_context=parallel_context)


class GatheredAttentionAdapter(torch.nn.Module):
    """Runs attention on the full sequence by gathering along the patch dim, then narrows back to the local patch.

    Attention is the one layer in a VAE that relates every position to every other, so unlike a
    convolution it cannot be satisfied with a halo. Nothing here reads the wrapped module, only
    calls it, so this covers whichever attention block a family happens to use.

    Patches need not be the same size across ranks: the gather below pads for transport only.
    """

    def __init__(
        self,
        module: nn.Module,
        parallel_context: ParallelContext = None,
    ) -> None:
        super().__init__()
        if not isinstance(parallel_context, ParallelContext):
            raise TypeError("GatheredAttentionAdapter requires a ParallelContext")
        self.module = module
        self.parallel_context = parallel_context
        self.patch_dim = parallel_context.patch_dim

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        patch_dim = hidden_states.ndim + normalize_patch_dim(
            self.patch_dim, hidden_states.ndim, spatial_only=True
        )
        rank = self.parallel_context.rank

        patches, sizes = gather_patches(hidden_states, self.parallel_context)
        whole = self.module(torch.cat(patches, dim=patch_dim), *args, **kwargs)
        return torch.narrow(whole, patch_dim, sum(sizes[:rank]), sizes[rank])


# The name this was introduced under, before other families turned out to need the same thing.
WanAttentionBlockAdapter = GatheredAttentionAdapter
