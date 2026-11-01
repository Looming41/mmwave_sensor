"""
WiFi CSI 호흡수 기준선 (WiFi-CSI-MiningTool 데이터셋: 17명 x 호흡수 5종(9/12/15/18/21 BPM, 페이스 호흡)).
  1) 신호처리: 진폭 -> 대역통과 -> PCA 1성분 -> 윈도우 FFT 최대 주파수 = BPM  (학습 없음)
  2) 학습: 윈도우 스펙트럼 특징 -> RandomForest, 피험자 단위 교차검증(Leave-Subject-Out)
주의: 5개 호흡수는 페이스 호흡이라 실제 수면 중 자연 호흡보다 쉬운 조건이다. 일반화 성능이 아님.
패킷률 25Hz로 가정(심박 정답이 300행=300초, 진폭 7500행 -> 25Hz).

사용법: python3 scripts/wifi_breath_baseline.py [--data ~/data/wifi_vitals/mining_tool/Datasets/Subjects/Breathing]
"""
import argparse
import glob
import os
import re

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneGroupOut

FS = 25.0
WIN_S, STEP_S = 30, 10
BPMS = [9, 12, 15, 18, 21]


def load_csi(path):
    x = np.loadtxt(path, delimiter=",")
    return x[:, ~np.all(x == 0, axis=0)]


def principal_signal(x):
    sos = butter(4, [0.1, 0.7], btype="bandpass", fs=FS, output="sos")
    f = sosfiltfilt(sos, x - x.mean(0), axis=0)
    return PCA(1).fit_transform(f)[:, 0]


def windows(sig):
    w, s = int(WIN_S * FS), int(STEP_S * FS)
    return [sig[i:i + w] for i in range(0, len(sig) - w + 1, s)]


def spectrum(win, nfft=1024):
    win = (win - win.mean()) * np.hanning(len(win))
    p = np.abs(np.fft.rfft(win, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / FS)
    band = (f >= 0.1) & (f <= 0.7)
    return f[band], p[band]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/data/wifi_vitals/mining_tool/Datasets/Subjects/Breathing"))
    args = ap.parse_args()

    X, y, g, est = [], [], [], []
    for d in sorted(glob.glob(os.path.join(args.data, "S*_CSI")), key=lambda p: int(re.search(r"S(\d+)_", p).group(1))):
        subj = int(re.search(r"S(\d+)_", d).group(1))
        for bpm in BPMS:
            p = os.path.join(d, f"{bpm}BPMAmp.csv")
            if not os.path.exists(p):
                continue
            for w in windows(principal_signal(load_csi(p))):
                f, ps = spectrum(w)
                est.append(f[np.argmax(ps)] * 60)
                X.append(ps / (ps.sum() + 1e-12))
                y.append(bpm)
                g.append(subj)
    X, y, g, est = np.array(X), np.array(y), np.array(g), np.array(est)
    print(f"윈도우 {len(X)}개, 피험자 {len(set(g))}명")

    mae = np.mean(np.abs(est - y))
    nearest = np.array(BPMS)[np.argmin(np.abs(est[:, None] - np.array(BPMS)[None]), axis=1)]
    print(f"[FFT 피크] MAE {mae:.2f} BPM | 가장 가까운 5종 분류 정확도 {np.mean(nearest == y):.3f}")

    pred = np.zeros_like(y)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        pred[te] = RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    print(f"[RandomForest, 피험자 단위 교차검증] 정확도 {accuracy_score(y, pred):.3f} | MAE {np.mean(np.abs(pred - y)):.2f} BPM")


if __name__ == "__main__":
    main()
