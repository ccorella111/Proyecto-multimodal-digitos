"""Fine-tuning en dos fases de un modelo preentrenado sobre data/images.

Fase 1 ("cabeza"): se congela todo el backbone y solo se entrena el clasificador
    nuevo con una tasa de aprendizaje alta (1e-3). Así la cabeza aleatoria no
    destruye los pesos preentrenados con gradientes grandes.
Fase 2 ("ajuste fino"): se descongela el último bloque convolucional + cabeza y
    se entrena con una tasa 10 veces menor (1e-4) y decaimiento coseno. Con
    ~1400 imágenes de entrenamiento, descongelar toda la red sobreajusta; los
    bloques finales son los más específicos de ImageNet y los que más ganan al
    adaptarse a manos.

Se guarda el mejor modelo según la exactitud de validación (el conjunto de
prueba no se usa aquí).

Uso:
    python -m src.vision.train_vision --arch resnet18
    python -m src.vision.train_vision --arch mobilenet_v3_large
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from src.common import IMG_DIR, MODELS_DIR, RESULTS_DIR, env_info, get_device, save_json, set_seed
from src.vision.models import (ARCHS, build_model, eval_transform, freeze_bn_of_frozen,
                               head_names, set_trainable, train_transform)


def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None):
    train = optimizer is not None
    model.train(train)
    if train:
        freeze_bn_of_frozen(model)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCHS), default="resnet18")
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-ft", type=int, default=10)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true",
                    help="solo para pruebas sin internet (pesos aleatorios)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    train_ds = datasets.ImageFolder(IMG_DIR / "train", train_transform(args.img_size))
    val_ds = datasets.ImageFolder(IMG_DIR / "val", eval_transform(args.img_size))
    assert train_ds.classes == val_ds.classes
    tl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers)
    vl = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.workers)
    print(f"{args.arch} | dispositivo={device} | train={len(train_ds)} val={len(val_ds)}")

    model = build_model(args.arch, len(train_ds.classes), not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    history, best_acc, epoch = [], -1.0, 0
    ckpt_path = MODELS_DIR / f"vision_{args.arch}.pt"
    t0 = time.time()

    phases = [("cabeza", head_names(args.arch), args.lr_head, args.epochs_head),
              ("ajuste_fino", ARCHS[args.arch][2], args.lr_ft, args.epochs_ft)]
    for phase, prefixes, lr, n_ep in phases:
        if n_ep <= 0:
            continue
        n_train = set_trainable(model, prefixes)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=n_ep * len(tl), pct_start=0.2)
        print(f"Fase {phase}: {n_train:,} parámetros entrenables, lr={lr}")
        for _ in range(n_ep):
            epoch += 1
            te = time.time()
            tr_loss, tr_acc = run_epoch(model, tl, device, criterion, opt, sched)
            va_loss, va_acc = run_epoch(model, vl, device, criterion)
            history.append(dict(epoch=epoch, phase=phase, train_loss=tr_loss,
                                train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc,
                                seconds=time.time() - te))
            flag = ""
            if va_acc > best_acc:
                best_acc = va_acc
                torch.save({"arch": args.arch, "classes": train_ds.classes,
                            "img_size": args.img_size, "state_dict": model.state_dict(),
                            "epoch": epoch, "val_acc": va_acc}, ckpt_path)
                flag = "  *mejor*"
            print(f"  época {epoch:2d} | train {tr_loss:.3f}/{tr_acc:.3f} | "
                  f"val {va_loss:.3f}/{va_acc:.3f} | {time.time() - te:.0f}s{flag}")

    out = {"arch": args.arch, "best_val_acc": best_acc, "train_seconds": time.time() - t0,
           "env": env_info(device), "args": vars(args), "history": history}
    save_json(out, RESULTS_DIR / "vision" / f"history_{args.arch}.json")
    print(f"Mejor exactitud de validación: {best_acc:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
