"""Entrena el modelo CNN+BiGRU con pérdida CTC sobre data/audio.

Evalúa WER y CER en validación (nunca vista en el entrenamiento) en cada época
y guarda el mejor modelo según CER. Aumento de datos: perturbación de
velocidad, ganancia, ruido y SpecAugment (desactivable con --no-augment).

Uso:
    python -m src.audio.train_ctc --epochs 30
    python -m src.audio.train_ctc --max-train 100 --tag n100   # experimento con 100 audios
"""
from __future__ import annotations

import argparse
import time

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.common import AUDIO_DIR, MODELS_DIR, RESULTS_DIR, env_info, get_device, save_json, set_seed
from src.audio.model import CTCModel, LogMel, SpecAugment, augment_wave, n_frames
from src.audio.text import encode, greedy_decode


class SpeechDS(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool):
        self.files = [AUDIO_DIR / f for f in df.file]
        self.texts = list(df.text)
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        w, _ = sf.read(self.files[i], dtype="float32")
        if self.augment:
            # semilla derivada del RNG de torch: distinta en cada worker y época
            w = augment_wave(w, np.random.default_rng(int(torch.randint(1 << 31, (1,)))))
        return torch.from_numpy(w), torch.tensor(encode(self.texts[i])), self.texts[i]


def collate(batch):
    waves, labels, texts = zip(*batch)
    wl = torch.tensor([len(w) for w in waves])
    W = nn.utils.rnn.pad_sequence(waves, batch_first=True)
    ll = torch.tensor([len(l) for l in labels])
    return W, wl, torch.cat(labels), ll, list(texts)


def evaluate(model, feat, loader, device):
    model.eval()
    hyps, refs, tot, n = [], [], 0.0, 0
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    with torch.no_grad():
        for W, wl, y, yl, texts in loader:
            W = W.to(device)
            x = feat(W)
            fl = torch.tensor([n_frames(int(l)) for l in wl])
            lp, ol = model(x, fl.to(device))
            tot += ctc(lp.transpose(0, 1), y.to(device), ol.cpu(), yl).item() * len(texts)
            n += len(texts)
            for seq, L in zip(lp.argmax(-1).cpu(), ol.cpu()):
                hyps.append(greedy_decode(seq[:L]))
            refs += texts
    hyps_safe = [h if h else "<vacío>" for h in hyps]
    return (tot / n, jiwer.wer(refs, hyps_safe), jiwer.cer(refs, hyps_safe), refs, hyps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train", type=int, default=0, help="usar solo N audios (0=todos)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--rnn-hidden", type=int, default=192)
    ap.add_argument("--rnn-layers", type=int, default=2)
    ap.add_argument("--tag", default="", help="sufijo para el nombre del modelo/resultados")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    if device.type == "mps":  # CTC no está implementado en MPS
        device = torch.device("cpu")

    meta = pd.read_csv(AUDIO_DIR / "metadata.csv")
    tr = meta[meta.split == "train"]
    if args.max_train:
        tr = tr.iloc[: args.max_train]
    va = meta[meta.split == "val"]
    augment = not args.no_augment
    tl = DataLoader(SpeechDS(tr, augment), args.batch_size, shuffle=True,
                    collate_fn=collate, num_workers=args.workers,
                    persistent_workers=args.workers > 0)
    vl = DataLoader(SpeechDS(va, False), args.batch_size, collate_fn=collate)
    print(f"CTC | dispositivo={device} | train={len(tr)} val={len(va)} | aumento={augment}")

    feat = LogMel().to(device)
    specaug = SpecAugment().to(device)
    model = CTCModel(rnn_hidden=args.rnn_hidden, rnn_layers=args.rnn_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parámetros: {n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, pct_start=0.15,
                                                total_steps=args.epochs * len(tl))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    name = "ctc" + (f"_{args.tag}" if args.tag else "")
    ckpt = MODELS_DIR / f"{name}.pt"
    history, best_cer, t0 = [], 9e9, time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        te, tot, n = time.time(), 0.0, 0
        for W, wl, y, yl, texts in tl:
            W = W.to(device)
            x = feat(W)
            if augment:
                x = specaug(x)
            fl = torch.tensor([n_frames(int(l)) for l in wl])
            lp, ol = model(x, fl.to(device))
            loss = ctc(lp.transpose(0, 1), y.to(device), ol.cpu(), yl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += loss.item() * len(texts); n += len(texts)
        vloss, wer, cer, refs, hyps = evaluate(model, feat, vl, device)
        history.append(dict(epoch=ep, train_loss=tot / n, val_loss=vloss, wer=wer, cer=cer,
                            seconds=time.time() - te))
        flag = ""
        if cer < best_cer:
            best_cer = cer
            torch.save({"config": model.config, "state_dict": model.state_dict(),
                        "epoch": ep, "val_wer": wer, "val_cer": cer,
                        "n_train": len(tr), "augment": augment}, ckpt)
            flag = "  *mejor*"
        print(f"época {ep:2d} | train {tot / n:.3f} | val {vloss:.3f} | WER {wer:.3f} "
              f"CER {cer:.3f} | {time.time() - te:.0f}s{flag}")
        print(f"   ej.: '{refs[0]}' -> '{hyps[0]}'")

    save_json({"name": name, "best_val_cer": best_cer, "n_train": len(tr), "n_val": len(va),
               "params": n_params, "train_seconds": time.time() - t0, "env": env_info(device),
               "args": vars(args),
               "history": history}, RESULTS_DIR / "audio" / f"history_{name}.json")
    print(f"Mejor CER de validación: {best_cer:.4f} -> {ckpt}")


if __name__ == "__main__":
    main()
