"""
cache_sleep_windows.py로 만들어둔 캐시를 불러와서(윈도우 재생성 없이) 빠르게
재학습한다. 클래스 가중치 강도를 조절할 수 있게 해서, N2 recall이 폭락했던
문제(과도한 역비례 가중치)를 완화해본다.

가중치 power:
  1.0 = 완전 역비례(기존 방식, N2 recall 31%로 붕괴)
  0.5 = 제곱근 역비례(완화)
  0.0 = 가중치 없음(그냥 빈도 그대로)
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "sleep_windows_cache")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

MAP5 = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}
MAP3 = {0: 0, 1: 1, 2: 1, 3: 1, 5: 2}
NAMES5 = ["Wake", "N1", "N2", "N3", "REM"]
NAMES3 = ["Wake", "NREM", "REM"]

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")


class ArrDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class BiGRUClassifier(nn.Module):
    def __init__(self, n_features, n_classes, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def run(mapping, n_classes, names, tag, weight_power, epochs):
    train_npz = np.load(os.path.join(CACHE_DIR, "train.npz"))
    val_npz = np.load(os.path.join(CACHE_DIR, "val.npz"))
    norm = np.load(os.path.join(CACHE_DIR, "norm_stats.npz"), allow_pickle=True)

    X_train, raw_train = train_npz["X"], train_npz["raw_stage"]
    X_val, raw_val = val_npz["X"], val_npz["raw_stage"]
    y_train = np.array([mapping[s] for s in raw_train])
    y_val = np.array([mapping[s] for s in raw_val])

    train_loader = DataLoader(ArrDataset(X_train, y_train), batch_size=1024, shuffle=True)
    val_loader = DataLoader(ArrDataset(X_val, y_val), batch_size=2048, shuffle=False)

    model = BiGRUClassifier(X_train.shape[2], n_classes).to(device)
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    base_w = len(y_train) / (n_classes * np.maximum(counts, 1))
    weights = torch.tensor(base_w ** weight_power, dtype=torch.float32).to(device)
    print(f"[{tag}] 클래스 가중치(power={weight_power}): {dict(zip(names, weights.cpu().numpy().round(2)))}", flush=True)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(y)
        sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in val_loader:
                preds.append(model(x.to(device)).argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="macro")
        print(f"[{tag} epoch {epoch+1}/{epochs}] loss={total_loss/len(y_train):.4f} val_acc={acc:.3f} val_macroF1={f1:.3f}", flush=True)

    print(f"\n=== {tag} (weight_power={weight_power}) 최종 ===", flush=True)
    print(classification_report(y_val, preds, target_names=names, digits=3), flush=True)

    torch.save({
        "state_dict": model.state_dict(), "mean": norm["mean"], "std": norm["std"],
        "features": list(norm["features"]), "window": int(norm["window"]), "names": names,
    }, os.path.join(MODELS_DIR, f"sleep_bigru_{tag}_w{weight_power}.pt"))
    return acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--weights", type=float, nargs="+", default=[1.0, 0.5, 0.0])
    args = parser.parse_args()

    print(f"디바이스: {device}", flush=True)

    results = {}
    for power in args.weights:
        results[("5stage", power)] = run(MAP5, 5, NAMES5, "5stage", power, args.epochs)
    for power in args.weights:
        results[("3stage", power)] = run(MAP3, 3, NAMES3, "3stage", power, args.epochs)

    print("\n" + "=" * 55 + "\n최종 비교\n" + "=" * 55, flush=True)
    for (tag, power), (acc, f1) in results.items():
        print(f"{tag} w={power}: 정확도 {acc:.3f} | macro F1 {f1:.3f}", flush=True)


if __name__ == "__main__":
    main()
