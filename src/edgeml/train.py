"""Fine-tuning (transfer learning) da MobileNetV3-Small no PlantVillage.

Pensado para rodar no Google Colab (GPU), mas funciona em CPU para testes
rápidos com `--fraction`.

Uso:
    python -m edgeml.train                         # config completo
    python -m edgeml.train --fraction 0.02 --epochs 1 --device cpu   # smoke test

Saídas:
    models/<modelo>.pt                   melhor checkpoint (acurácia de validação)
    results/train_history_<modelo>.csv   loss/acurácia por época
    results/test_metrics_<modelo>_torch.json   métricas no teste (PyTorch FP32)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from edgeml.data import get_dataloaders, load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Backbone do torchvision com pesos ImageNet e cabeça trocada."""
    from torchvision import models

    weights = "DEFAULT" if pretrained else None
    model = models.get_model(name, weights=weights)
    if name.startswith("mobilenet_v3"):
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif hasattr(model, "fc"):  # resnet
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):  # efficientnet
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    else:
        raise ValueError(f"Não sei trocar a cabeça de {name}")
    return model


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[nn.Module, dict]:
    """Recria o modelo a partir de um checkpoint salvo por `train`."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(ckpt["model_name"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device, num_classes: int) -> dict:
    from sklearn.metrics import f1_score

    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, y_true, y_pred = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
        total_loss += loss_fn(logits.float(), y).item()
        y_true.append(y.cpu())
        y_pred.append(logits.argmax(1).cpu())
    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    return {
        "loss": total_loss / len(y_true),
        "accuracy": float((y_true == y_pred).mean()),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=list(range(num_classes)), zero_division=0)),
        "n": int(len(y_true)),
    }


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device) -> dict:
    model.train()
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss = loss_fn(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return {"loss": total_loss / n, "accuracy": correct / n}


def train(
    cfg: dict,
    epochs: int | None = None,
    fraction: float | None = None,
    device: str | None = None,
    num_workers: int = 4,
    models_dir: str = "models",
    results_dir: str = "results",
) -> Path:
    """Treina, salva o melhor checkpoint e retorna o caminho dele."""
    seed = cfg.get("seed", 42)
    set_seed(seed)
    tcfg = cfg["training"]
    model_name = cfg["model"]
    epochs = epochs or tcfg["epochs"]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    loaders, classes = get_dataloaders(cfg, fraction=fraction, num_workers=num_workers)
    print(
        f"Dispositivo: {dev} | modelo: {model_name} | classes: {len(classes)} | "
        f"treino: {len(loaders['train'].dataset)}, val: {len(loaders['val'].dataset)}, "
        f"teste: {len(loaders['test'].dataset)}"
    )

    model = build_model(model_name, len(classes)).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 1e-4))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=tcfg["lr"], total_steps=epochs * len(loaders["train"]), pct_start=0.15
    )
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")

    models_path = Path(models_dir)
    results_path = Path(results_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_path / f"{model_name}.pt"
    history_path = results_path / f"train_history_{model_name}.csv"

    best_acc, history = -1.0, []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, loaders["train"], optimizer, scheduler, scaler, dev)
        va = evaluate(model, loaders["val"], dev, len(classes))
        dt = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "train_loss": round(tr["loss"], 4),
            "train_acc": round(tr["accuracy"], 4),
            "val_loss": round(va["loss"], 4),
            "val_acc": round(va["accuracy"], 4),
            "val_f1_macro": round(va["f1_macro"], 4),
            "seconds": round(dt, 1),
        }
        history.append(row)
        print(
            f"[{epoch}/{epochs}] treino loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
            f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} f1 {row['val_f1_macro']:.4f} | {dt:.0f}s"
        )
        if va["accuracy"] > best_acc:
            best_acc = va["accuracy"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_name": model_name,
                    "class_names": classes,
                    "image_size": cfg["dataset"].get("image_size", 224),
                    "epoch": epoch,
                    "val_accuracy": va["accuracy"],
                    "fraction": fraction if fraction is not None else cfg["dataset"].get("fraction", 1.0),
                },
                ckpt_path,
            )

    with open(history_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    model, _ = load_checkpoint(ckpt_path, map_location=str(dev))
    model.to(dev)
    test = evaluate(model, loaders["test"], dev, len(classes))
    test["checkpoint"] = str(ckpt_path)
    test_path = results_path / f"test_metrics_{model_name}_torch.json"
    test_path.write_text(json.dumps(test, indent=2), encoding="utf-8")
    print(f"Teste (PyTorch FP32): acc {test['accuracy']:.4f} f1 {test['f1_macro']:.4f} -> {test_path}")
    print(f"Checkpoint: {ckpt_path}")
    return ckpt_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--fraction", type=float, help="fração estratificada do dataset (ex.: 0.05)")
    ap.add_argument("--device", choices=["cpu", "cuda"])
    ap.add_argument("--num-workers", type=int, default=4, help="workers por DataLoader; cada um carrega o torch (~0,5 GB)")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    cfg = load_config(args.config)
    train(cfg, args.epochs, args.fraction, args.device, args.num_workers, args.models_dir, args.results_dir)


if __name__ == "__main__":
    main()
