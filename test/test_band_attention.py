"""Attention on a rank's band of rows, gathering only keys and values.

band_attention against softmax attention, on one process; the band adapters against the blocks
they wrap, run on the whole image, over gloo on CPU.

Run from repo root:
  pytest test/test_band_attention.py -v
"""

import pytest
import torch
import torch.distributed as dist

from distvae.modules.adapters.layers import attn_adapters
from distvae.modules.adapters.layers.attn_adapters import (
    GatheredAttentionAdapter,
    HunyuanVideo15AttentionBandAdapter,
    WanAttentionBandAdapter,
    attention_adapter,
    band_attention,
)
from distvae.modules.patch_utils import gather_patches

from distributed_harness import (
    assert_matches_reference,
    init_gloo,
    make_parallel_context,
    run_distributed,
)

diffusers = pytest.importorskip("diffusers")
autoencoder_kl_wan = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_wan")


def reference_attention(q, k, v, frames=1):
    scores = q @ k.transpose(1, 2) * q.shape[-1] ** -0.5
    if frames > 1:
        query_frame = torch.arange(frames).repeat_interleave(q.shape[1] // frames)
        key_frame = torch.arange(frames).repeat_interleave(k.shape[1] // frames)
        scores = scores.masked_fill(key_frame[None, :] > query_frame[:, None], float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


@pytest.mark.parametrize("frames", [1, 3])
@pytest.mark.parametrize("score_bytes", [None, 4 * 30 * 5])
def test_band_attention_matches_softmax_attention(monkeypatch, frames, score_bytes):
    # A small score budget splits each frame's queries into blocks of 5 rows or fewer.
    if score_bytes is not None:
        monkeypatch.setattr(attn_adapters, "_SCORE_BYTES", score_bytes)
    torch.manual_seed(0)
    q = torch.randn(2, 4 * frames, 8)
    k = torch.randn(2, 10 * frames, 8)
    v = torch.randn(2, 10 * frames, 8)
    actual = band_attention(q, k, v, frames=frames)
    torch.testing.assert_close(actual, reference_attention(q, k, v, frames))


def test_band_attention_rejects_sequences_that_are_not_whole_frames():
    with pytest.raises(ValueError, match="do not split into 3 frames"):
        band_attention(torch.zeros(1, 4, 8), torch.zeros(1, 6, 8), torch.zeros(1, 6, 8), frames=3)


def _hunyuan_video_15_block(channels):
    module = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15")
    return module.HunyuanVideo15AttnBlock(channels)


def test_attention_adapter_picks_band_adapters_for_known_blocks():
    context = make_parallel_context()
    wan = autoencoder_kl_wan.WanAttentionBlock(8)
    assert isinstance(attention_adapter(wan, context), WanAttentionBandAdapter)
    if hasattr(diffusers, "AutoencoderKLHunyuanVideo15"):
        block = _hunyuan_video_15_block(8)
        assert isinstance(attention_adapter(block, context), HunyuanVideo15AttentionBandAdapter)
    other = torch.nn.Identity()
    assert isinstance(attention_adapter(other, context), GatheredAttentionAdapter)


def _band(whole, patch_dim, rank, world_size):
    """Rank's rows of `whole`, the first ranks taking one extra where they do not divide"""
    size = whole.shape[patch_dim]
    band, remainder = divmod(size, world_size)
    start = rank * band + min(rank, remainder)
    return whole.narrow(patch_dim, start, band + (1 if rank < remainder else 0))


def worker(rank, world_size, family, frames, height, width, patch_dim, master_port):
    init_gloo(rank, world_size, master_port)
    try:
        torch.manual_seed(0)
        channels = 16
        if family == "wan":
            block = autoencoder_kl_wan.WanAttentionBlock(channels).eval()
        else:
            block = _hunyuan_video_15_block(channels).eval()
        # Random norm scales and biases, so a band adapter that skipped them would not pass.
        with torch.no_grad():
            for parameter in block.parameters():
                parameter.copy_(torch.randn_like(parameter) * 0.5)
        x = torch.randn(1, channels, frames, height, width)
        context = make_parallel_context(patch_dim)
        adapter = attention_adapter(block, context)
        with torch.no_grad():
            expected = block(x) if rank == 0 else None
            band = adapter(_band(x, patch_dim, rank, world_size).contiguous())
            patches, _ = gather_patches(band, context)
            actual = torch.cat(patches, dim=patch_dim)
        assert_matches_reference(rank, actual, expected, type(adapter).__name__)
    finally:
        dist.destroy_process_group()


@pytest.mark.gloo
@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.parametrize("patch_dim", [-2, -1])
def test_wan_band_adapter_matches_the_whole_block(master_port, world_size, patch_dim):
    # 7 rows and columns do not divide by either rank count; each frame attends on its own.
    run_distributed(worker, world_size, ("wan", 2, 7, 7, patch_dim), master_port)


@pytest.mark.gloo
@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.parametrize("patch_dim", [-2, -1])
def test_hunyuan_video_15_band_adapter_matches_the_whole_block(master_port, world_size, patch_dim):
    if not hasattr(diffusers, "AutoencoderKLHunyuanVideo15"):
        pytest.skip("installed diffusers has no AutoencoderKLHunyuanVideo15")
    # Three frames, so the causal mask across frames is exercised.
    run_distributed(worker, world_size, ("hunyuan_video_15", 3, 7, 7, patch_dim), master_port)
