"""
로그가 유실된 train_sleep_sequence_full.py 결과(5/3/2단계)를 저장된 .pt
모델로 다시 평가해서 복구한다. 검증셋(1,551밤 전체)에 대해 재평가.
"""
import os

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
WINDOW = 20
MAPS = {
    "5stage_full": ({0: 0, 1: 1, 2: 2, 3: 3, 5: 4}, 5),
    "3stage_full": ({0: 0, 1: 1, 2: 1, 3: 1, 5: 2}, 3),
    "2stage_full": ({0: 0, 1: 1, 2: 1, 3: 1, 5: 1}, 2),
}

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")


class BiGRUClassifier(nn.Module):
    def __init__(self, n_features, n_classes, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class ArrDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_val_windows(df, features, mean, std):
    X, raw_stage = [], []
    for _, g in df.groupby("night_id"):
        g = g.sort_values("time_seconds")
        feats = g[features].values.astype(np.float32)
        stages = g["sleep_stage"].values.astype(np.int64)
        if len(feats) < WINDOW:
            continue
        for end in range(WINDOW - 1, len(feats)):
            X.append(feats[end - WINDOW + 1: end + 1])
            raw_stage.append(stages[end])
    X = (np.stack(X) - mean) / std
    return X, np.array(raw_stage)


def main():
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin({0, 1, 2, 3, 5})]
    val_df = df[df["split"] == "val"]
    print(f"검증셋: {val_df['night_id'].nunique()}밤\n")

    cached = {}
    results = {}
    for tag, (mapping, n_classes) in MAPS.items():
        path = os.path.join(MODELS_DIR, f"sleep_bigru_{tag}.pt")
        if not os.path.exists(path):
            print(f"[스킵] {path} 없음")
            continue
        ckpt = torch.load(path, map_location=device, weights_only=False)
        features = ckpt["features"]
        mean, std = ckpt["mean"], ckpt["std"]
        names = ckpt["names"]

        key = tuple(features) + tuple(mean) + tuple(std)
        if key not in cached:
            print(f"[{tag}] 검증 윈도우 생성 중...")
            cached[key] = build_val_windows(val_df, features, mean, std)
        X_val, raw_val = cached[key]
        y_val = np.array([mapping[s] for s in raw_val])

        model = BiGRUClassifier(len(features), n_classes).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        loader = DataLoader(ArrDataset(X_val, y_val), batch_size=2048, shuffle=False)
        preds = []
        with torch.no_grad():
            for x, _ in loader:
                preds.append(model(x.to(device)).argmax(1).cpu().numpy())
        preds = np.concatenate(preds)

        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="macro")
        results[tag] = (acc, f1)
        print(f"\n{'='*50}\n{tag} (전체 데이터로 학습된 모델, 검증 {len(y_val)}개)\n{'='*50}")
        print(f"정확도: {acc:.3f} | macro F1: {f1:.3f}")
        print(classification_report(y_val, preds, target_names=names, digits=3))

    print("\n" + "=" * 50)
    for tag, (acc, f1) in results.items():
        print(f"{tag}: 정확도 {acc:.3f} | F1 {f1:.3f}")


if __name__ == "__main__":
    main()
