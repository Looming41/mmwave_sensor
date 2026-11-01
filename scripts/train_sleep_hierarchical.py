"""
계층적 수면단계 분류: 이미 성능 좋은 Wake/Sleep 모델(81.6%)을 1차 게이트로
쓰고, "Sleep"으로 판단된 구간만 다시 세부 분류한다.
  - 3단계: 1차(Wake/Sleep) -> 2차(Sleep 내에서 NREM/REM 이진분류)
  - 5단계: 1차(Wake/Sleep) -> 2차(Sleep 내에서 N1/N2/N3/REM 4분류)

2차 분류기는 "진짜 Sleep인 구간"만 갖고 학습한다(Wake 때문에 생기는 클래스
불균형 영향을 아예 안 받음). 평가는 1차 모델의 "예측"을 써서 전체 파이프라인
기준 정확도를 매긴다(학습할 땐 정답 라벨로 거르고, 평가할 땐 1차 모델 예측으로
거름 -> 실제 배포 조건과 동일).
"""
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "sleep_windows_cache")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
EPOCHS = 8

# Sleep 내부 세부 라벨 (Wake=0은 제외하고 나머지만)
SUB5_MAP = {1: 0, 2: 1, 3: 2, 5: 3}       # N1,N2,N3,REM
SUB5_NAMES = ["N1", "N2", "N3", "REM"]
SUB3_MAP = {1: 0, 2: 0, 3: 0, 5: 1}       # NREM(N1+N2+N3), REM
SUB3_NAMES = ["NREM", "REM"]

FULL5_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
FULL3_NAMES = ["Wake", "NREM", "REM"]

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


def train_classifier(X_train, y_train, n_classes, tag, epochs=EPOCHS):
    loader = DataLoader(ArrDataset(X_train, y_train), batch_size=1024, shuffle=True)
    model = BiGRUClassifier(X_train.shape[2], n_classes).to(device)
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    weights = torch.tensor((len(y_train) / (n_classes * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(y)
        sched.step()
        print(f"  [{tag} epoch {epoch+1}/{epochs}] loss={total_loss/len(y_train):.4f}", flush=True)
    return model


@torch.no_grad()
def predict(model, X):
    loader = DataLoader(ArrDataset(X, np.zeros(len(X))), batch_size=2048, shuffle=False)
    preds = []
    model.eval()
    for x, _ in loader:
        preds.append(model(x.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def main():
    train_npz = np.load(os.path.join(CACHE_DIR, "train.npz"))
    val_npz = np.load(os.path.join(CACHE_DIR, "val.npz"))
    X_train, raw_train = train_npz["X"], train_npz["raw_stage"]
    X_val, raw_val = val_npz["X"], val_npz["raw_stage"]

    # --- 1단계: Wake/Sleep 게이트 모델 로드 (이미 학습된 것 재사용) ---
    gate_ckpt = torch.load(
        os.path.join(MODELS_DIR, "sleep_bigru_2stage_full.pt"), map_location=device, weights_only=False
    )
    gate_model = BiGRUClassifier(len(gate_ckpt["features"]), 2).to(device)
    gate_model.load_state_dict(gate_ckpt["state_dict"])
    gate_model.eval()
    gate_pred_val = predict(gate_model, X_val)  # 0=Wake, 1=Sleep (평가용, 실제 배포 조건)

    for tag, sub_map, sub_names, full_names in [
        ("3stage_hier", SUB3_MAP, SUB3_NAMES, FULL3_NAMES),
        ("5stage_hier", SUB5_MAP, SUB5_NAMES, FULL5_NAMES),
    ]:
        print(f"\n{'='*55}\n{tag} 2차 분류기 학습\n{'='*55}", flush=True)

        # 2차 분류기는 "진짜 Sleep"인 구간만으로 학습
        sleep_mask_train = raw_train != 0
        X_sub_train = X_train[sleep_mask_train]
        y_sub_train = np.array([sub_map[s] for s in raw_train[sleep_mask_train]])

        sub_model = train_classifier(X_sub_train, y_sub_train, len(sub_names), tag)

        # --- 평가: 1차 모델 "예측"으로 Sleep 판단 -> 그 구간만 2차 모델 적용 ---
        final_pred = np.zeros(len(X_val), dtype=np.int64)  # 0 = Wake
        sleep_idx = np.where(gate_pred_val == 1)[0]
        if len(sleep_idx) > 0:
            sub_pred = predict(sub_model, X_val[sleep_idx])
            final_pred[sleep_idx] = sub_pred + 1  # 1부터: Wake=0 자리 피함

        # 정답 라벨도 같은 스킴으로 변환
        full_map = {0: 0, **{k: v + 1 for k, v in sub_map.items()}}
        y_true = np.array([full_map[s] for s in raw_val])

        acc = accuracy_score(y_true, final_pred)
        f1 = f1_score(y_true, final_pred, average="macro")
        print(f"\n=== {tag} 파이프라인 전체 정확도 ===", flush=True)
        print(f"정확도: {acc:.3f} | macro F1: {f1:.3f}", flush=True)
        print(classification_report(y_true, final_pred, target_names=full_names, digits=3), flush=True)

        torch.save({
            "state_dict": sub_model.state_dict(), "sub_names": sub_names,
            "sub_map": sub_map, "window": int(train_npz["X"].shape[1]),
        }, os.path.join(MODELS_DIR, f"sleep_bigru_{tag}_sub.pt"))


if __name__ == "__main__":
    main()
