"""
저장된 5단계/3단계 BiGRU 모델의 에폭별 예측에 "시간적 스무딩"(슬라이딩 다수결)을
적용해서, 재학습 없이 정확도가 오르는지 확인한다.

v2: 첫 버전은 scipy.stats.mode를 에폭 1,250만 번 따로 호출해서 끝도 없이
느렸음(30분+ 안 끝남). 원핫+컨볼루션으로 벡터화해서 다시 짬 — 밤(night) 개수
(~1,551번)만큼만 파이썬 루프를 돌고, 나머지는 numpy/scipy C 구현으로 처리.
"""
import os

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.signal import convolve
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
WINDOW = 20
SMOOTH_WINDOWS = [3, 5, 7, 9]
MAPS = {
    "5stage_full": ({0: 0, 1: 1, 2: 2, 3: 3, 5: 4}, 5, ["Wake", "N1", "N2", "N3", "REM"]),
    "3stage_full": ({0: 0, 1: 1, 2: 1, 3: 1, 5: 2}, 3, ["Wake", "NREM", "REM"]),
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
    def __init__(self, X):
        self.X = X

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx]


def build_val_windows(df, features, mean, std):
    X, raw_stage, night_ids = [], [], []
    for nid, g in df.groupby("night_id"):
        g = g.sort_values("time_seconds")
        feats = g[features].values.astype(np.float32)
        stages = g["sleep_stage"].values.astype(np.int64)
        if len(feats) < WINDOW:
            continue
        for end in range(WINDOW - 1, len(feats)):
            X.append(feats[end - WINDOW + 1: end + 1])
            raw_stage.append(stages[end])
            night_ids.append(nid)
    X = (np.stack(X) - mean) / std
    return X, np.array(raw_stage), np.array(night_ids)


def smooth_vectorized(preds, night_ids, k, n_classes):
    """원핫 인코딩 + 1D 컨볼루션으로 슬라이딩 다수결. night_ids는 이미
    build_val_windows에서 밤 단위로 묶여 연속 생성되므로, 경계만 찾아서
    밤 개수(~1,551)만큼만 파이썬 루프를 돈다."""
    out = preds.copy()
    boundaries = np.where(np.diff(night_ids) != 0)[0] + 1
    segments = np.split(np.arange(len(night_ids)), boundaries)
    kernel = np.ones(k)

    for idx in segments:
        seq = preds[idx]
        onehot = np.eye(n_classes, dtype=np.float32)[seq]  # (n, n_classes)
        counts = np.stack([
            convolve(onehot[:, c], kernel, mode="same") for c in range(n_classes)
        ], axis=1)
        out[idx] = counts.argmax(axis=1)
    return out


def main():
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin({0, 1, 2, 3, 5})]
    val_df = df[df["split"] == "val"]
    print(f"검증셋: {val_df['night_id'].nunique()}밤\n", flush=True)

    for tag, (mapping, n_classes, names) in MAPS.items():
        path = os.path.join(MODELS_DIR, f"sleep_bigru_{tag}.pt")
        ckpt = torch.load(path, map_location=device, weights_only=False)
        features, mean, std = ckpt["features"], ckpt["mean"], ckpt["std"]

        print(f"[{tag}] 검증 윈도우 생성 중...", flush=True)
        X_val, raw_val, night_ids = build_val_windows(val_df, features, mean, std)
        y_val = np.array([mapping[s] for s in raw_val])

        model = BiGRUClassifier(len(features), n_classes).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        loader = DataLoader(ArrDataset(X_val), batch_size=2048, shuffle=False)
        preds = []
        with torch.no_grad():
            for x in loader:
                preds.append(model(x.to(device)).argmax(1).cpu().numpy())
        preds = np.concatenate(preds)

        acc0 = accuracy_score(y_val, preds)
        f10 = f1_score(y_val, preds, average="macro")
        print(f"\n{'='*55}\n{tag}\n{'='*55}", flush=True)
        print(f"스무딩 없음(원본): 정확도 {acc0:.3f} | macro F1 {f10:.3f}", flush=True)

        best = (acc0, f10, 0)
        for k in SMOOTH_WINDOWS:
            smoothed = smooth_vectorized(preds, night_ids, k, n_classes)
            acc = accuracy_score(y_val, smoothed)
            f1 = f1_score(y_val, smoothed, average="macro")
            print(f"스무딩 k={k}:        정확도 {acc:.3f} | macro F1 {f1:.3f}", flush=True)
            if acc > best[0]:
                best = (acc, f1, k)

        print(f"\n최고: k={best[2]} (0=스무딩 안 함) -> 정확도 {best[0]:.3f} (원본 대비 {best[0]-acc0:+.3f})", flush=True)
        if best[2] > 0:
            final_smoothed = smooth_vectorized(preds, night_ids, best[2], n_classes)
            print(classification_report(y_val, final_smoothed, target_names=names, digits=3), flush=True)


if __name__ == "__main__":
    main()
