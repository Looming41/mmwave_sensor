"""
BiGRU+경과시간을 전체 HF 데이터(7,240/1,551밤)로, 15에폭 돌려서 5/3/2단계
전부 재학습. 윈도우(시계열 슬라이딩) 생성은 한 번만 하고 라벨 매핑만
바꿔가며 재사용해서(이전엔 3번 중복 생성) 시간을 아낀다.
"""
import os
import time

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
EPOCHS = 15
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

MAP5 = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}
MAP3 = {0: 0, 1: 1, 2: 1, 3: 1, 5: 2}
MAP2 = {0: 0, 1: 1, 2: 1, 3: 1, 5: 1}
NAMES5, NAMES3, NAMES2 = ["Wake", "N1", "N2", "N3", "REM"], ["Wake", "NREM", "REM"], ["Wake", "Sleep"]

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")


def build_windows(df, mean=None, std=None):
    """피처 윈도우 + 원본 stage 코드(아직 매핑 전)를 한 번만 만든다.
    mean/std를 안 주면(Train) 자체 통계로 정규화하고 그 통계를 반환,
    주어지면(Val) 그 통계로 정규화한다 — train 기준과 맞추기 위함."""
    X, raw_stage = [], []
    t0 = time.time()
    for i, (_, g) in enumerate(df.groupby("night_id")):
        g = g.sort_values("time_seconds")
        feats = g[FEATURES].values.astype(np.float32)
        stages = g["sleep_stage"].values.astype(np.int64)
        if len(feats) < WINDOW:
            continue
        for end in range(WINDOW - 1, len(feats)):
            X.append(feats[end - WINDOW + 1: end + 1])
            raw_stage.append(stages[end])
        if i % 1000 == 0:
            print(f"  윈도우 생성 {i}밤째... ({time.time()-t0:.0f}초 경과)")
    X = np.stack(X)
    raw_stage = np.array(raw_stage)
    if mean is None:
        mean, std = X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-6
    X = (X - mean) / std
    print(f"윈도우 {len(X)}개 생성 완료 ({time.time()-t0:.0f}초)")
    return X, raw_stage, mean, std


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


def train_and_eval(X_train, raw_train, X_val, raw_val, mapping, n_classes, names, tag, mean, std):
    y_train = np.array([mapping[s] for s in raw_train])
    y_val = np.array([mapping[s] for s in raw_val])

    train_loader = DataLoader(ArrDataset(X_train, y_train), batch_size=1024, shuffle=True)
    val_loader = DataLoader(ArrDataset(X_val, y_val), batch_size=2048, shuffle=False)

    model = BiGRUClassifier(len(FEATURES), n_classes).to(device)
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    weights = torch.tensor(len(y_train) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS)

    print(f"\n{'='*50}\n{tag} 학습 시작 ({len(y_train)}개 샘플, {EPOCHS}에폭)\n{'='*50}")
    for epoch in range(EPOCHS):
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

        if (epoch + 1) % 3 == 0 or epoch == EPOCHS - 1:
            model.eval()
            preds = []
            with torch.no_grad():
                for x, _ in val_loader:
                    preds.append(model(x.to(device)).argmax(1).cpu().numpy())
            preds = np.concatenate(preds)
            acc = accuracy_score(y_val, preds)
            f1 = f1_score(y_val, preds, average="macro")
            print(f"[epoch {epoch+1}] loss={total_loss/len(y_train):.4f}  val_acc={acc:.3f}  val_macroF1={f1:.3f}")

    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in val_loader:
            preds.append(model(x.to(device)).argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds, average="macro")
    print(f"\n=== {tag} 최종 ===\n정확도: {acc:.3f} | macro F1: {f1:.3f}")
    print(classification_report(y_val, preds, target_names=names, digits=3))

    torch.save({
        "state_dict": model.state_dict(), "mean": mean, "std": std,
        "features": FEATURES, "window": WINDOW, "names": names,
    }, os.path.join(MODELS_DIR, f"sleep_bigru_{tag}_full.pt"))
    return acc, f1


def main():
    print(f"디바이스: {device}")
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin(MAP5.keys())]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    print(f"Train {train_df['night_id'].nunique()}밤 / Val {val_df['night_id'].nunique()}밤 (전체)")

    print("\n[Train 윈도우 생성]")
    X_train, raw_train, mean, std = build_windows(train_df)
    print("\n[Val 윈도우 생성]")
    X_val, raw_val, _, _ = build_windows(val_df, mean=mean, std=std)

    r5 = train_and_eval(X_train, raw_train, X_val, raw_val, MAP5, 5, NAMES5, "5stage", mean, std)
    r3 = train_and_eval(X_train, raw_train, X_val, raw_val, MAP3, 3, NAMES3, "3stage", mean, std)
    r2 = train_and_eval(X_train, raw_train, X_val, raw_val, MAP2, 2, NAMES2, "2stage", mean, std)

    print(f"\n정확도: 5단계 {r5[0]:.3f} | 3단계 {r3[0]:.3f} | 2단계 {r2[0]:.3f}")
    print(f"F1:   5단계 {r5[1]:.3f} | 3단계 {r3[1]:.3f} | 2단계 {r2[1]:.3f}")


if __name__ == "__main__":
    main()
