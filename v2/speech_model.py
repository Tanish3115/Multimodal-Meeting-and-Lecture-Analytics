"""Random-initialized Conformer-CTC, log-Mel frontend and CTC decoders."""
import math
from functools import lru_cache
from itertools import groupby

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PRESETS = {"light": (64, 3, 4, 256, 15), "standard": (256, 12, 4, 1024, 31),
           "advanced": (384, 16, 6, 1536, 31)}


@lru_cache(maxsize=1)
def filters():
    edges = 700 * (10 ** (np.linspace(0, 2595*np.log10(1+8000/700), 82)/2595) - 1)
    hz = np.linspace(0, 8000, 257)
    left = (hz - edges[:-2, None]) / np.diff(edges)[:-1, None]
    right = (edges[2:, None] - hz) / np.diff(edges)[1:, None]
    return torch.from_numpy(np.maximum(0, np.minimum(left, right)).astype("float32")), torch.hann_window(400)


def features(samples, augment=False, rng=None, denoise=False):
    x = np.asarray(samples, dtype="float32")
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid waveform")
    x = x - x.mean()
    x /= max(0.01, np.abs(x).max())
    if augment:
        speed = rng.choice([0.95, 1.0, 1.05])
        x = np.interp(np.arange(0, len(x), speed), np.arange(len(x)), x).astype("float32")
        # Short delayed reflections and bandwidth attenuation approximate a distant microphone.
        delay = int(rng.uniform(.008, .045)*16000)
        if len(x) > delay:
            x[delay:] += rng.uniform(0, .28)*x[:-delay]
        x[1:] = .85*x[1:] + .15*x[:-1]
        noise = rng.normal(0, max(.0001, x.std())*rng.uniform(0, .08), len(x))
        x = np.clip(x*rng.uniform(.65, 1.2)+noise, -.95, .95).astype("float32")
    bank, window = filters()
    signal = torch.from_numpy(x)
    signal = F.pad(signal, (0, max(0, 512-len(x))))
    power = torch.stft(signal, 512, 160, 400, window, return_complex=True, pad_mode="constant").abs().square()
    mel = bank @ power
    if denoise:
        mel = (mel - .5*mel.quantile(.1, dim=1, keepdim=True)).clamp_min(0)
    mel = mel.clamp_min(1e-9).log().T
    mel = (mel-mel.mean(0))/mel.std(0, unbiased=False).clamp_min(.1)
    if augment:
        for axis, limit in [(0, min(18, len(mel)//10)), (1, 8)]:
            width = int(rng.integers(limit+1))
            start = int(rng.integers(mel.shape[axis]-width+1))
            mel.narrow(axis, start, width).zero_()
    return mel


def feedforward(dim, hidden, drop):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.SiLU(), nn.Dropout(drop),
                         nn.Linear(hidden, dim), nn.Dropout(drop))


class Block(nn.Module):
    def __init__(self, dim, heads, hidden, kernel, drop):
        super().__init__()
        self.ff1 = feedforward(dim, hidden, drop)
        self.ff2 = feedforward(dim, hidden, drop)
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.conv_norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim, 2*dim), nn.GLU())
        self.depth = nn.Conv1d(dim, dim, kernel, padding=kernel//2, groups=dim)
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim), nn.Dropout(drop))
        self.out = nn.LayerNorm(dim)

    def forward(self, x, mask):
        x = x + .5*self.ff1(x)
        q = self.norm(x)
        x = x + self.attention(q, q, q, key_padding_mask=mask, need_weights=False)[0]
        y = self.gate(self.conv_norm(x)).masked_fill(mask.unsqueeze(-1), 0)
        x = x + self.project(self.depth(y.transpose(1, 2)).transpose(1, 2))
        return self.out(x + .5*self.ff2(x)).masked_fill(mask.unsqueeze(-1), 0)


class Conformer(nn.Module):
    def __init__(self, vocab, preset="light", dropout=.1):
        super().__init__()
        d, depth, heads, hidden, kernel = PRESETS[preset]
        self.conv1 = nn.Conv1d(80, d, 3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        self.blocks = nn.ModuleList(Block(d, heads, hidden, kernel, dropout) for _ in range(depth))
        self.head = nn.Linear(d, vocab)
        self.register_buffer("frequency", torch.exp(torch.arange(0,d,2)*(-math.log(10000)/d)))

    def forward(self, features, lengths):
        x = F.silu(self.conv1(features.transpose(1,2)))
        half = (lengths+1)//2
        x = x.masked_fill(torch.arange(x.size(2), device=x.device)[None,None,:] >= half[:,None,None], 0)
        x = F.silu(self.conv2(x)).transpose(1,2)
        lengths = (half+1)//2
        pos = torch.arange(x.size(1), device=x.device)
        phase = pos[:,None]*self.frequency
        x = x + torch.stack((phase.sin(), phase.cos()), -1).flatten(1)
        mask = pos[None,:] >= lengths[:,None]
        for block in self.blocks:
            x = block(x, mask)
        return self.head(x).float().log_softmax(-1), lengths


def decode(logp, tokenizer, beam=1):
    if beam == 1:
        ids = [key for key, _ in groupby(logp.argmax(-1).tolist()) if key]
    else:
        # Prefix scores for paths ending with blank and nonblank respectively.
        scores = {(): (0., -np.inf)}
        for frame in logp.detach().cpu().numpy():
            symbols = set(np.argsort(frame)[-max(8, beam*2):].tolist()) | {0}
            nxt = {}
            def add(prefix, end, value):
                pair = nxt.setdefault(prefix, [-np.inf, -np.inf])
                pair[end] = np.logaddexp(pair[end], value)
            for prefix, (blank, token) in scores.items():
                total = np.logaddexp(blank, token)
                add(prefix, 0, total+frame[0])
                for c in symbols-{0}:
                    repeat = bool(prefix and c == prefix[-1])
                    if repeat:
                        add(prefix, 1, token+frame[c])
                    add(prefix+(c,), 1, (blank if repeat else total)+frame[c])
            scores = dict(sorted(nxt.items(), key=lambda p: -np.logaddexp(*p[1]))[:beam])
        ids = list(max(scores, key=lambda p: np.logaddexp(*scores[p])))
    return tokenizer.decode([i for i in ids if i != tokenizer.unk_id()]).strip()
