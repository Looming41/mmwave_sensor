"""
WiFi CSI(ESP32-S3, data/processed/wifi_csi_serial_log.csv) 원본에서 30초 에폭별 수면단계용 특징을 뽑는다.
레이더가 사람을 놓친 구간(재실 0)을 WiFi로 메우기 위한 것. 에폭 시각은 predict_stage_from_sensor.table_from_mm과 같다.
  - 진폭은 패킷마다 평균으로 나눠 자동 이득(AGC) 변화를 제거한 뒤 60초 창에서 계산
  - var: 서브캐리어 진폭 흔들림, rawvar: 이득 제거 전 흔들림, dvar: 이전 에폭과의 흔들림 차, shape: 이전 에폭과의 서브캐리어 모양 변화
  - rssi_m / rssi_sd, rate(초당 패킷), b_pow(호흡대역 0.1~0.5Hz 비중), b_q(호흡 피크 선명도), h_pow(심박대역 0.8~2Hz 비중), pc1(1주성분 설명비)
7·8일차 확인: 호흡/심박 값 자체는 레이더·밴드와 우연 수준이지만, 흔들림 지표는 레이더가 사람을 놓친 구간(AUC 0.69)과 큰 움직임(0.61)에 반응.
결과는 data/own/<세션>/wifi_feats.csv 로 캐시.

사용법: python3 scripts/wifi_stage_features.py M01_night6 M01_night7 M01_night8
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(__file__))
import predict_stage_from_sensor as P  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CSI = os.path.join(ROOT, "data", "processed", "wifi_csi_serial_log.csv")
FS = 10.0
NF = 4096


def load_csi(t0, t1):
    T, R, IQ = [], [], []
    for ch in pd.read_csv(CSI, usecols=["t_pc", "rssi", "iq_hex"], chunksize=300000, on_bad_lines="skip"):
        ch = ch[(ch.t_pc >= t0) & (ch.t_pc <= t1) & (ch.iq_hex.str.len() == 256)]
        if len(ch):
            T.append(ch.t_pc.values.astype(float))
            R.append(pd.to_numeric(ch.rssi, errors="coerce").values)
            IQ.append(np.frombuffer(bytes.fromhex("".join(ch.iq_hex)), dtype=np.int8).reshape(len(ch), 64, 2))
    if not T:
        return None, None, None
    return np.concatenate(T), np.concatenate(R), np.concatenate(IQ).astype(np.float32)


def build(session):
    ep, _ = P.table_from_mm(session, None, None)
    t, rs, iq = load_csi(ep.t.min() - 60, ep.t.max() + 60)
    cols = ["var", "rawvar", "dvar", "shape", "rssi_m", "rssi_sd", "rate", "b_pow", "b_q", "h_pow", "pc1"]
    if t is None:
        return pd.DataFrame({"t": ep.t.values, **{c: np.nan for c in cols}, "w_valid": 0.0})
    amp = np.hypot(iq[:, :, 0], iq[:, :, 1])
    amp = amp[:, amp.mean(0) > 2]
    ampn = amp / (amp.mean(1, keepdims=True) + 1e-9)
    f = np.fft.rfftfreq(NF, 1 / FS)
    sb = butter(3, [0.1, 0.6], "band", fs=FS, output="sos")
    mb, mh, mall = (f >= 0.1) & (f <= 0.5), (f >= 0.8) & (f <= 2.0), (f > 0.05) & (f < 3.0)
    rows, prev = [], None
    for c in ep.t.values:
        a, b = np.searchsorted(t, c - 30), np.searchsorted(t, c + 30)
        if b - a < 600:  # 60초에 10Hz 미만이면 무효
            rows.append({"w_valid": 0.0})
            prev = None
            continue
        g = np.arange(c - 30, c + 30, 1 / FS)
        X = median_filter(np.stack([np.interp(g, t[a:b], ampn[a:b, k]) for k in range(ampn.shape[1])], 1), size=(5, 1))
        Xc = X - X.mean(0)
        p = (np.abs(np.fft.rfft(Xc * np.hanning(len(Xc))[:, None], NF, axis=0)) ** 2).sum(1)
        xb = sosfiltfilt(sb, Xc, axis=0)
        u, s, _ = np.linalg.svd(xb, full_matrices=False)
        pb = np.abs(np.fft.rfft(u[:, 0] * s[0] * np.hanning(len(xb)), NF)) ** 2
        shape = X.mean(0)
        r = {"w_valid": 1.0, "var": X.std(0).mean(), "rawvar": (amp[a:b].std(0) / (amp[a:b].mean(0) + 1e-9)).mean(),
             "shape": np.abs(shape - prev).mean() if prev is not None else np.nan,
             "rssi_m": np.nanmean(rs[a:b]), "rssi_sd": np.nanstd(rs[a:b]), "rate": (b - a) / 60,
             "b_pow": p[mb].sum() / (p[mall].sum() + 1e-12), "h_pow": p[mh].sum() / (p[mall].sum() + 1e-12),
             "b_q": pb[mb].max() / (pb[mb].mean() + 1e-12), "pc1": s[0] ** 2 / ((s ** 2).sum() + 1e-12)}
        prev = shape
        rows.append(r)
    F = pd.DataFrame(rows).reindex(columns=cols + ["w_valid"])
    F["dvar"] = F["var"].diff().abs()
    F.insert(0, "t", ep.t.values)
    return F


def cached(session):
    p = os.path.join(ROOT, "data", "own", session, "wifi_feats.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    F = build(session)
    F.to_csv(p, index=False)
    return F


if __name__ == "__main__":
    for s in sys.argv[1:]:
        F = cached(s)
        print(f"{s}: 에폭 {len(F)}, WiFi 유효 {F.w_valid.mean():.0%}")
