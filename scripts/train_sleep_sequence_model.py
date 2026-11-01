"""
TCN-BiGRU류 논문(SHHS, 심박+호흡만으로 AUC 82.2%)에서 아이디어를 따와서,
RandomForest(단일 에폭) 대신 BiGRU(최근 N개 에폭의 시계열 패턴)로 Wake/Sleep을
분류해본다. 수면단계는 한 순간의 심박수보다 "최근 흐름"이 더 중요하다는
가설 — 우리가 71803/apnea 모델에서 롤링 피처를 넣었을 때 항상 중요도가
높게 나온 것과 같은 맥락.

창(window) 방식: 각 에폭 t를 예측할 때 [t-WINDOW+1, t] 구간(과거만, 미래 안 봄)의
피처 시계열을 BiGRU에 넣는다. 실시간 배포 때도 최근 N개 버퍼만 들고 있으면
재현 가능.

GPU(Intel XPU)가 있으면 그걸로, 없으면 CPU로 학습.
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
MAP2 = {0: 0, 1: 1, 2: 1, 3: 1, 5: 1}  # 0=Wake, 1=Sleep
WINDOW = 20  # 최근 20에폭(약 10분) 시계열
MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "sleep_bigru_circadian_classifier.pt"
)

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")


class WindowDataset(Dataset):
    """night별로 그룹화된 시계열에서 길이 WINDOW짜리 슬라이딩 창을 만든다."""

    def __init__(self, df):
        self.X, self.y = [], []
        for _, g in df.groupby("night_id"):
            g = g.sort_values("time_seconds")
            feats = g[FEATURES].values.astype(np.float32)
            targets = g["target"].values.astype(np.int64)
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
    def __init__(self, n_features, hidden=64, n_classes=2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Linear(32, n_classes)
        )

    def forward(self, x):
        out, _ = self.gru(x)
        last = out[:, -1, :]  # 창의 마지막(=현재 시점) 은닉 상태
        return self.head(last)


def train_one_epoch(model, loader, optim, criterion):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optim.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device)
        out = model(x)
        preds.append(out.argmax(1).cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(preds), np.concatenate(trues)


def main():
    print(f"디바이스: {device}")
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin(MAP2.keys())]
    df["target"] = df["sleep_stage"].map(MAP2)

    # 전체 7240/1551밤을 다 쓰면 메모리/시간이 커서, 우선 일부 밤으로 신호 확인
    train_nights = df[df["split"] == "train"]["night_id"].unique()
    val_nights = df[df["split"] == "val"]["night_id"].unique()
    rng = np.random.RandomState(42)
    train_sample = rng.choice(train_nights, size=min(1500, len(train_nights)), replace=False)
    val_sample = rng.choice(val_nights, size=min(400, len(val_nights)), replace=False)

    train_df = df[df["night_id"].isin(train_sample)]
    val_df = df[df["night_id"].isin(val_sample)]
    print(f"Train {train_df['night_id'].nunique()}밤 / Val {val_df['night_id'].nunique()}밤 (표본)")

    train_ds = WindowDataset(train_df)
    val_ds = WindowDataset(val_df)
    print(f"학습 창 {len(train_ds)}개, 검증 창 {len(val_ds)}개")

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False, num_workers=0)

    model = BiGRUClassifier(n_features=len(FEATURES)).to(device)
    class_counts = np.bincount(train_ds.y)
    weights = torch.tensor(len(train_ds.y) / (2 * class_counts), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(5):
        loss = train_one_epoch(model, train_loader, optim, criterion)
        pred, true = evaluate(model, val_loader)
        acc = accuracy_score(true, pred)
        f1 = f1_score(true, pred, average="macro")
        print(f"[epoch {epoch+1}] loss={loss:.4f}  val_acc={acc:.3f}  val_macroF1={f1:.3f}")

    pred, true = evaluate(model, val_loader)
    print("\n=== 최종 검증 리포트 (0=Wake, 1=Sleep) ===")
    print(classification_report(true, pred, digits=3))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "mean": train_ds.mean, "std": train_ds.std,
        "features": FEATURES, "window": WINDOW,
    }, MODEL_PATH)
    print(f"모델 저장: {MODEL_PATH}")


if __name__ == "__main__":
    main()
