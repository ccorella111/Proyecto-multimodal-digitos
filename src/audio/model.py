"""Extractor de características y modelo acústico CNN + BiGRU entrenado con CTC
(arquitectura reducida al estilo DeepSpeech2)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torchaudio

from src.audio.text import VOCAB

SR = 16000


class LogMel(nn.Module):
    """Espectrograma log-Mel (80 bandas, ventana 25 ms, salto 10 ms) normalizado
    por enunciado (media 0, varianza 1 por banda)."""

    def __init__(self, n_mels: int = 80, sr: int = SR):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=512, win_length=400, hop_length=160, n_mels=n_mels,
            f_min=20, f_max=sr // 2)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:  # (B, T) -> (B, n_mels, frames)
        x = torch.log(self.mel(wav) + 1e-6)
        return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)


def n_frames(n_samples: int, hop: int = 160) -> int:
    return n_samples // hop + 1


class SpecAugment(nn.Module):
    def __init__(self, freq_mask=15, time_mask=20, n_freq=2, n_time=2):
        super().__init__()
        self.f = nn.ModuleList([torchaudio.transforms.FrequencyMasking(freq_mask)
                                for _ in range(n_freq)])
        self.t = nn.ModuleList([torchaudio.transforms.TimeMasking(time_mask, p=0.2)
                                for _ in range(n_time)])

    def forward(self, x):
        for m in [*self.f, *self.t]:
            x = m(x)
        return x


class CTCModel(nn.Module):
    """2 capas convolucionales 2D (submuestreo x2 en el tiempo) + BiGRU + lineal."""

    def __init__(self, n_mels=80, conv_ch=32, rnn_hidden=192, rnn_layers=2,
                 dropout=0.2, n_classes=len(VOCAB)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, conv_ch, (41, 11), stride=(2, 2), padding=(20, 5), bias=False),
            nn.BatchNorm2d(conv_ch), nn.Hardtanh(0, 20, inplace=True),
            nn.Conv2d(conv_ch, conv_ch, (21, 11), stride=(2, 1), padding=(10, 5), bias=False),
            nn.BatchNorm2d(conv_ch), nn.Hardtanh(0, 20, inplace=True),
        )
        f = (n_mels + 1) // 2
        f = (f + 1) // 2
        self.rnn = nn.GRU(conv_ch * f, rnn_hidden, num_layers=rnn_layers,
                          batch_first=True, bidirectional=True,
                          dropout=dropout if rnn_layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * rnn_hidden, n_classes)
        self.config = dict(n_mels=n_mels, conv_ch=conv_ch, rnn_hidden=rnn_hidden,
                           rnn_layers=rnn_layers, dropout=dropout, n_classes=n_classes)

    @staticmethod
    def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
        return (lengths + 2 * 5 - 11) // 2 + 1  # solo la 1ª conv reduce el tiempo

    def forward(self, feats, lengths):  # feats: (B, n_mels, T)
        x = self.conv(feats.unsqueeze(1))           # (B, C, F', T')
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        out_len = self.out_lengths(lengths).clamp(max=t)
        x = nn.utils.rnn.pack_padded_sequence(x, out_len.cpu(), batch_first=True,
                                              enforce_sorted=False)
        x, _ = self.rnn(x)
        x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=t)
        return self.fc(self.drop(x)).log_softmax(-1), out_len  # (B, T', V)


def augment_wave(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aumento en la forma de onda: ganancia, ruido gaussiano (SNR 10-40 dB) y
    perturbación de velocidad (0.9-1.1) por remuestreo."""
    if rng.random() < 0.5:
        rate = rng.uniform(0.9, 1.1)
        idx = np.arange(0, len(w) - 1, rate)
        w = np.interp(idx, np.arange(len(w)), w).astype(np.float32)
    w = w * rng.uniform(0.5, 1.2)
    if rng.random() < 0.6:
        snr = rng.uniform(10, 40)
        p = np.mean(w ** 2) + 1e-10
        w = w + rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(w)).astype(np.float32)
    return w.astype(np.float32)
