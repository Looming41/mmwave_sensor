"""
BiGRU(최근 20에폭 시계열) + 경과시간(circadian) 조합을 5단계/3단계/2단계에
전부 적용해서 비교한다. Wake/Sleep에서 82%까지 올렸던 방법을 다른 분류
단계에도 그대로 적용.
"""
import os

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

FEATURES = [
    "heart_rate", "respiratory_rate",
    "hr_mean", "hr_sdnn_5", "hr_rmssd_5", "hr_slope_3",
    "rr_mean", "rr_sd_5", "rr_slope_3",
    "hr_rr_ratio", "hr_rr_product",
    "minutes_since_start",
]
WINDOW = 20
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

MAP5 = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}          # Wake,N1,N2,N3,REM
MAP3 = {0: 0, 1: 1, 2: 1, 3: 1, 5: 2}          # Wake,NREM,REM
MAP2 = {0: 0, 1: 1, 2: 1, 3: 1, 5: 1}          # Wake,Sleep
NAMES5 = ["Wake", "N1", "N2", "N3", "REM"]
NAMES3 = ["Wake", "NREM", "REM"]
NAMES2 = ["Wake", "Sleep"]

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")


class WindowDataset(Dataset):
    def __init__(self, df, mapping):
        self.X, self.y = [], []
        for _, g in df.groupby("night_id"):
            g = g.sort_values("time_seconds")
            feats = g[FEATURES].values.astype(np.float32)
            targets = g["sleep_stage"].map(mapping).values.astype(np.int64)
            if len(feats) < WINDOW:
                continue
            for end in range(WINDOW - 1, len(feats)):
                self.X.append(feats[end - WINDOW + 1: end + 1])
                self.y.append(targets[end])
        self.X = np.stack(self.X)
        self.y = np.array(self.y)
        mean, std = self.X.mean(axis=(0, 1)), self.X.std(axis=(0, 1)) + 1e-6
        self.X = (self.X - mean) / std
        self.mean, self.std = mean, std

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


def train_and_eval(train_df, val_df, mapping, n_classes, names, tag):
    train_ds = WindowDataset(train_df, mapping)
    val_ds = WindowDataset(val_df, mapping)
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    model = BiGRUClassifier(len(FEATURES), n_classes).to(device)
    counts = np.bincount(train_ds.y, minlength=n_classes).astype(np.float32)
    weights = torch.tensor(len(train_ds.y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(5):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optim.step()

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in val_loader:
            out = model(x.to(device))
            preds.append(out.argmax(1).cpu().numpy())
            trues.append(y.numpy())
    preds, trues = np.concatenate(preds), np.concatenate(trues)

    acc = accuracy_score(trues, preds)
    f1 = f1_score(trues, preds, average="macro")
    print(f"\n{'='*50}\n{tag}\n{'='*50}")
    print(f"정확도: {acc:.3f} | macro F1: {f1:.3f}")
    print(classification_report(trues, preds, target_names=names, digits=3))

    torch.save({
        "state_dict": model.state_dict(), "mean": train_ds.mean, "std": train_ds.std,
        "features": FEATURES, "window": WINDOW, "names": names,
    }, os.path.join(MODELS_DIR, f"sleep_bigru_{tag}.pt"))
    return acc, f1


def main():
    print(f"디바이스: {device}")
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin(MAP5.keys())]

    train_nights = df[df["split"] == "train"]["night_id"].unique()
    val_nights = df[df["split"] == "val"]["night_id"].unique()
    rng = np.random.RandomState(42)
    train_sample = rng.choice(train_nights, size=min(1500, len(train_nights)), replace=False)
    val_sample = rng.choice(val_nights, size=min(400, len(val_nights)), replace=False)
    train_df = df[df["night_id"].isin(train_sample)]
    val_df = df[df["night_id"].isin(val_sample)]
    print(f"Train {train_df['night_id'].nunique()}밤 / Val {val_df['night_id'].nunique()}밤 (표본)")

    r5 = train_and_eval(train_df, val_df, MAP5, 5, NAMES5, "5stage")
    r3 = train_and_eval(train_df, val_df, MAP3, 3, NAMES3, "3stage")
    r2 = train_and_eval(train_df, val_df, MAP2, 2, NAMES2, "2stage")

    print(f"\n정확도: 5단계 {r5[0]:.3f} | 3단계 {r3[0]:.3f} | 2단계 {r2[0]:.3f}")
    print(f"F1:   5단계 {r5[1]:.3f} | 3단계 {r3[1]:.3f} | 2단계 {r2[1]:.3f}")


if __name__ == "__main__":
    main()
