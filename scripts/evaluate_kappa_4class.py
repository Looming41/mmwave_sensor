"""
저장된 BiGRU 모델(재학습 없음)을 논문과 같은 지표로 환산해서 평가한다.
  - Cohen's kappa (논문들은 정확도보다 kappa를 대표 지표로 씀)
  - 4단계(Wake / Light=N1+N2 / Deep=N3 / REM): 심박·호흡 기반 수면단계 논문의
    사실상 표준 분류. 우리 5단계 모델의 N1,N2 예측/정답을 Light로 합쳐서 계산.
평가 데이터: 캐시된 검증셋(1,551밤, subject 단위 분리).
"""
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE = os.path.join(ROOT, "data", "processed", "sleep_windows_cache", "val.npz")
MODELS = os.path.join(ROOT, "models")
device = torch.device("xpu" if torch.xpu.is_available() else "cpu")

# raw stage code(0,1,2,3,5) -> 클래스 인덱스
MAP5 = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}   # Wake,N1,N2,N3,REM
MAP3 = {0: 0, 1: 1, 2: 1, 3: 1, 5: 2}   # Wake,NREM,REM
MAP2 = {0: 0, 1: 1, 2: 1, 3: 1, 5: 1}   # Wake,Sleep
MAP4 = {0: 0, 1: 1, 2: 1, 3: 2, 5: 3}   # Wake,Light(N1+N2),Deep(N3),REM
# 5단계 모델 출력 인덱스 -> 4단계 인덱스
FIVE_TO_FOUR = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}


class ArrDataset(Dataset):
    def __init__(self, X):
        self.X = X

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i]


class BiGRUClassifier(nn.Module):
    def __init__(self, n_features, n_classes, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


@torch.no_grad()
def predict(path, n_classes, X):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = BiGRUClassifier(len(ckpt["features"]), n_classes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preds = []
    for x in DataLoader(ArrDataset(X), batch_size=4096):
        preds.append(model(x.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def report(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"{name:<34} 정확도 {acc:.3f} | κ {kappa:.3f} | macro F1 {f1:.3f}", flush=True)


def main():
    val = np.load(CACHE)
    X, raw = val["X"], val["raw_stage"]
    print(f"검증 윈도우 {len(X)}개 (1,551밤)\n", flush=True)

    y2 = np.array([MAP2[s] for s in raw])
    y3 = np.array([MAP3[s] for s in raw])
    y4 = np.array([MAP4[s] for s in raw])
    y5 = np.array([MAP5[s] for s in raw])

    p2 = predict(os.path.join(MODELS, "sleep_bigru_2stage_full.pt"), 2, X)
    p3 = predict(os.path.join(MODELS, "sleep_bigru_3stage_w0.5.pt"), 3, X)
    p5 = predict(os.path.join(MODELS, "sleep_bigru_5stage_w0.5.pt"), 5, X)
    p4 = np.array([FIVE_TO_FOUR[v] for v in p5])

    report("2단계 Wake/Sleep (w=1.0 full)", y2, p2)
    report("3단계 Wake/NREM/REM (w=0.5)", y3, p3)
    report("4단계 Wake/Light/Deep/REM (5단계모델 환산)", y4, p4)
    report("5단계 Wake/N1/N2/N3/REM (w=0.5)", y5, p5)

    print("\n[4단계 환산 클래스별 recall / precision]", flush=True)
    names = ["Wake", "Light", "Deep", "REM"]
    for c, n in enumerate(names):
        tp = int(((p4 == c) & (y4 == c)).sum())
        rec = tp / max(int((y4 == c).sum()), 1)
        prec = tp / max(int((p4 == c).sum()), 1)
        print(f"  {n:<6} recall {rec:.3f} | precision {prec:.3f}", flush=True)


if __name__ == "__main__":
    main()
