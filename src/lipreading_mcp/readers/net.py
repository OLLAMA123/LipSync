"""Visual speech recognisers, reduced to what inference needs.

3D-conv + ResNet-18 front end, Conformer (Auto-AVSR) or Transformer (RAVEn, BRAVEn) encoder,
Transformer decoder, CTC head, plus the subword language models. Module names mirror the
published checkpoints so weights load as is.

Derived from ESPnet and Auto-AVSR (Apache-2.0, Shigeki Karita, Pingchuan Ma et al.) and from
RAVEn (MIT, Alexandros Haliassos et al.).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _block(a: int, b: int, stride: int) -> nn.Module:
    return BasicBlock(a, b, stride)


class BasicBlock(nn.Module):
    def __init__(self, a: int, b: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(a, b, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(b)
        self.conv2 = nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(b)
        self.downsample = (
            nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b)) if stride != 1 or a != b else None
        )

    def forward(self, x: Tensor) -> Tensor:
        y = self.bn2(self.conv2(F.silu(self.bn1(self.conv1(x)))))
        return F.silu(y + (self.downsample(x) if self.downsample else x))


class ResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dims = (64, 64, 128, 256, 512)
        for n in range(1, 5):
            a, b = dims[n - 1], dims[n]
            setattr(self, f"layer{n}", nn.Sequential(_block(a, b, 1 if n == 1 else 2), _block(b, b, 1)))

    def forward(self, x: Tensor) -> Tensor:
        return self.layer4(self.layer3(self.layer2(self.layer1(x)))).mean((2, 3))


class Frontend(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = ResNet()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.SiLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
        )

    def forward(self, x: Tensor) -> Tensor:  # (B, 1, T, 88, 88) -> (B, T, 512)
        b = x.shape[0]
        x = self.frontend3D(x).transpose(1, 2)
        return self.trunk(x.flatten(0, 1)).view(b, -1, 512)


class Attention(nn.Module):
    def __init__(self, heads: int, dim: int):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(dim, dim) for _ in range(4))

    def split(self, x: Tensor) -> Tensor:
        return x.view(x.shape[0], -1, self.h, self.d).transpose(1, 2)

    def kv(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.split(self.linear_k(x)), self.split(self.linear_v(x))

    def forward(self, q: Tensor, k: Tensor, v: Tensor, causal: bool = False) -> Tensor:
        y = F.scaled_dot_product_attention(self.split(self.linear_q(q)), k, v, is_causal=causal)
        return self.linear_out(y.transpose(1, 2).flatten(2))


class RelAttention(Attention):
    """Transformer-XL style relative attention, in both the old and current ESPnet layout."""

    def __init__(self, heads: int, dim: int, legacy: bool):
        super().__init__(heads, dim)
        self.legacy = legacy
        self.linear_pos = nn.Linear(dim, dim, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(heads, self.d))
        self.pos_bias_v = nn.Parameter(torch.zeros(heads, self.d))

    def forward(self, x: Tensor, pos: Tensor) -> Tensor:
        q, (k, v), p = self.split(self.linear_q(x)), self.kv(x), self.split(self.linear_pos(pos))
        ac = (q + self.pos_bias_u[:, None]) @ k.transpose(-2, -1)
        bd = (q + self.pos_bias_v[:, None]) @ p.transpose(-2, -1)
        b, h, t, n = bd.shape
        bd = F.pad(bd, (1, 0)).view(b, h, n + 1, t)[:, :, 1:].reshape(b, h, t, n)
        if not self.legacy:
            bd = bd[..., : n // 2 + 1]
        y = torch.softmax((ac + bd) / math.sqrt(self.d), -1) @ v
        return self.linear_out(y.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_2(F.relu(self.w_1(x)))


class ConvModule(nn.Module):
    def __init__(self, dim: int, kernel: int):
        super().__init__()
        self.pointwise_cov1 = nn.Conv1d(dim, 2 * dim, 1)
        self.depthwise_conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.BatchNorm1d(dim)
        self.pointwise_cov2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.glu(self.pointwise_cov1(x.transpose(1, 2)), 1)
        return self.pointwise_cov2(F.silu(self.norm(self.depthwise_conv(x)))).transpose(1, 2)


def _norm(dim: int) -> nn.LayerNorm:
    return nn.LayerNorm(dim, eps=1e-12)


class ConformerLayer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int, kernel: int, legacy: bool):
        super().__init__()
        self.self_attn = RelAttention(heads, dim, legacy)
        self.feed_forward, self.feed_forward_macaron = FeedForward(dim, hidden), FeedForward(dim, hidden)
        self.conv_module = ConvModule(dim, kernel)
        self.norm_ff, self.norm_mha, self.norm_ff_macaron = _norm(dim), _norm(dim), _norm(dim)
        self.norm_conv, self.norm_final = _norm(dim), _norm(dim)

    def forward(self, x: Tensor, pos: Tensor) -> Tensor:
        x = x + 0.5 * self.feed_forward_macaron(self.norm_ff_macaron(x))
        x = x + self.self_attn(self.norm_mha(x), pos)
        x = x + self.conv_module(self.norm_conv(x))
        x = x + 0.5 * self.feed_forward(self.norm_ff(x))
        return self.norm_final(x)


class TransformerLayer(nn.Module):
    """The RAVEn encoder layer: batch norm before the feed-forward part, a learned scale on both."""

    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.self_attn, self.feed_forward = RelAttention(heads, dim, legacy=False), FeedForward(dim, hidden)
        self.norm_mha, self.norm_ff = _norm(dim), nn.BatchNorm1d(dim)
        self.gamma_mha, self.gamma_ff = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor, pos: Tensor) -> Tensor:
        x = x + self.gamma_mha * self.self_attn(self.norm_mha(x), pos)
        return x + self.gamma_ff * self.feed_forward(self.norm_ff(x.transpose(1, 2)).transpose(1, 2))


def sinusoid(position: Tensor, dim: int) -> Tensor:
    """(T,) positions -> (1, T, dim) sinusoidal encoding."""
    freq = torch.exp(torch.arange(0, dim, 2, device=position.device).float() * -(math.log(10000.0) / dim))
    angle = position.float()[:, None] * freq
    return torch.stack([angle.sin(), angle.cos()], -1).flatten(1)[None]


class Encoder(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int, layers: int, kernel: int, legacy: bool):
        """`kernel` 0 means no convolution: a plain Transformer instead of a Conformer."""
        super().__init__()
        self.dim, self.legacy = dim, legacy
        self.frontend = Frontend()
        self.embed = nn.Sequential(nn.Linear(512, dim))
        self.encoders = nn.ModuleList(
            ConformerLayer(dim, heads, hidden, kernel, legacy) if kernel else TransformerLayer(dim, heads, hidden)
            for _ in range(layers)
        )
        self.after_norm = _norm(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.embed(self.frontend(x)) * math.sqrt(self.dim)
        t = x.shape[1]
        # The legacy layout counted down from a fixed 4999. The weights were trained that way.
        a, b = (4999, 4999 - t) if self.legacy else (t - 1, -t)
        pos = sinusoid(torch.arange(a, b, -1, device=x.device), self.dim).to(x.dtype)
        for layer in self.encoders:
            x = layer(x, pos)
        return self.after_norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.self_attn, self.src_attn = Attention(heads, dim), Attention(heads, dim)
        self.feed_forward = FeedForward(dim, hidden)
        self.norm1, self.norm2, self.norm3 = _norm(dim), _norm(dim), _norm(dim)

    def forward(self, x: Tensor, memory: tuple[Tensor, Tensor], past: tuple[Tensor, Tensor] | None):
        y = self.norm1(x)
        k, v = self.self_attn.kv(y)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        x = x + self.self_attn(y, k, v, causal=y.shape[1] > 1)
        x = x + self.src_attn(self.norm2(x), *memory)
        return x + self.feed_forward(self.norm3(x)), (k, v)


class Decoder(nn.Module):
    def __init__(self, vocab: int, dim: int, heads: int, hidden: int, layers: int):
        super().__init__()
        self.dim = dim
        self.embed = nn.Sequential(nn.Embedding(vocab, dim))
        self.decoders = nn.ModuleList(DecoderLayer(dim, heads, hidden) for _ in range(layers))
        self.after_norm = _norm(dim)
        self.output_layer = nn.Linear(dim, vocab)

    def memory(self, enc: Tensor) -> list[tuple[Tensor, Tensor]]:
        return [d.src_attn.kv(enc) for d in self.decoders]

    def forward(self, ids: Tensor, memory: list, past: list | None = None) -> tuple[Tensor, list]:
        """Next-token log-probs for every position in `ids`, plus the updated cache."""
        at = past[0][0].shape[2] if past else 0
        pos = sinusoid(torch.arange(at, at + ids.shape[1], device=ids.device), self.dim)
        x = self.embed(ids) * math.sqrt(self.dim) + pos.to(self.after_norm.weight.dtype)
        cache = []
        for n, layer in enumerate(self.decoders):
            mk, mv = memory[n]
            mem = (mk.expand(len(ids), -1, -1, -1), mv.expand(len(ids), -1, -1, -1))
            x, kv = layer(x, mem, past[n] if past else None)
            cache.append(kv)
        return self.output_layer(self.after_norm(x)).log_softmax(-1), cache


class LMLayer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.self_attn, self.feed_forward = Attention(heads, dim), FeedForward(dim, hidden)
        self.norm_ff, self.norm_mha = _norm(dim), _norm(dim)

    def forward(self, x: Tensor, past: tuple[Tensor, Tensor] | None):
        y = self.norm_mha(x)
        k, v = self.self_attn.kv(y)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        x = x + self.self_attn(y, k, v, causal=y.shape[1] > 1)
        return x + self.feed_forward(self.norm_ff(x)), (k, v)


class _LMEncoder(nn.Module):
    def __init__(self, inp: int, dim: int, heads: int, hidden: int, layers: int):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(inp, dim), nn.LayerNorm(dim))
        self.encoders = nn.ModuleList(LMLayer(dim, heads, hidden) for _ in range(layers))
        self.after_norm = _norm(dim)


class LanguageModel(nn.Module):
    def __init__(self, vocab: int, embed: int, dim: int, heads: int, hidden: int, layers: int, positions: bool):
        super().__init__()
        self.dim, self.positions = dim, positions
        self.embed = nn.Embedding(vocab, embed)
        self.encoder = _LMEncoder(embed, dim, heads, hidden, layers)
        self.decoder = nn.Linear(dim, vocab)

    def forward(self, ids: Tensor, past: list | None = None) -> tuple[Tensor, list]:
        x = F.relu(self.encoder.embed(self.embed(ids)))
        if self.positions:
            at = past[0][0].shape[2] if past else 0
            pos = sinusoid(torch.arange(at, at + ids.shape[1], device=ids.device), self.dim)
            x = x * math.sqrt(self.dim) + pos.to(x.dtype)
        cache = []
        for n, layer in enumerate(self.encoder.encoders):
            x, kv = layer(x, past[n] if past else None)
            cache.append(kv)
        return self.decoder(self.encoder.after_norm(x)).log_softmax(-1), cache


class _CTC(nn.Module):
    def __init__(self, dim: int, vocab: int):
        super().__init__()
        self.ctc_lo = nn.Linear(dim, vocab)


class VSR(nn.Module):
    def __init__(
        self,
        vocab: int = 5049,
        dim: int = 768,
        heads: int = 12,
        hidden: int = 3072,
        layers: int = 12,
        dec_dim: int | None = None,
        dec_heads: int | None = None,
        dec_hidden: int = 3072,
        dec_layers: int = 6,
        kernel: int = 31,
        legacy: bool = False,
    ):
        super().__init__()
        self.encoder = Encoder(dim, heads, hidden, layers, kernel, legacy)
        self.decoder = Decoder(vocab, dec_dim or dim, dec_heads or heads, dec_hidden, dec_layers)
        self.ctc = _CTC(dim, vocab)

    def encode(self, video: Tensor) -> tuple[Tensor, Tensor]:
        """(B, 1, T, 88, 88) normalised grey mouth crops -> features, CTC log-probs."""
        x = self.encoder(video)
        return x, self.ctc.ctc_lo(x).float().log_softmax(-1)


def rename(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Accept both published layouts: Auto-AVSR training repo and the multi-language release."""
    out = {}
    for k, v in state.items():
        k = k.removeprefix("model.")
        if k.startswith("frontend."):
            k = "encoder." + k
        elif k.startswith("proj_encoder."):
            k = k.replace("proj_encoder.", "encoder.embed.0.")
        if k.endswith((".pe", "num_batches_tracked")) or k.startswith("criterion."):
            continue
        out[k] = v
    return out


def _count(state: dict, prefix: str) -> int:
    return 1 + max(int(k[len(prefix) :].split(".")[0]) for k in state if k.startswith(prefix))


def load_vsr(state: dict[str, Tensor], legacy: bool) -> VSR:
    """Build the network from the checkpoint's own tensor shapes."""
    s = rename(state)
    bias = s["encoder.encoders.0.self_attn.pos_bias_u"]
    vocab, dim = s["ctc.ctc_lo.weight"].shape
    conv = s.get("encoder.encoders.0.conv_module.depthwise_conv.weight")
    model = VSR(
        vocab=vocab,
        dim=dim,
        heads=bias.shape[0],
        hidden=s["encoder.encoders.0.feed_forward.w_1.weight"].shape[0],
        layers=_count(s, "encoder.encoders."),
        dec_hidden=s["decoder.decoders.0.feed_forward.w_1.weight"].shape[0],
        dec_layers=_count(s, "decoder.decoders."),
        kernel=0 if conv is None else conv.shape[-1],
        legacy=legacy,
    )
    _load(model, s)
    return model.eval()


def load_lm(state: dict[str, Tensor], heads: int, positions: bool) -> LanguageModel:
    s = {k.removeprefix("model."): v for k, v in state.items() if not k.endswith(".pe")}
    vocab, embed = s["embed.weight"].shape
    model = LanguageModel(
        vocab,
        embed,
        dim=s["decoder.weight"].shape[1],
        heads=heads,
        hidden=s["encoder.encoders.0.feed_forward.w_1.weight"].shape[0],
        layers=_count(s, "encoder.encoders."),
        positions=positions,
    )
    _load(model, s)
    return model.eval()


def _load(model: nn.Module, state: dict[str, Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise ValueError(f"Checkpoint does not fit: missing {missing[:3]}, unexpected {unexpected[:3]}")
