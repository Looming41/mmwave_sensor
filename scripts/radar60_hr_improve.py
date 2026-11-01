"""
60GHz 레이더(110명) 심박 추정 개선 실험. 기준선(중앙 bin 1개 + FFT 피크, 평균 오차 15.5 BPM)과 같은 데이터로 비교.
  M0 기준선        : 가장 센 bin 하나의 FFT 피크
  M1 bin 선택      : 창마다 심박대역 피크 선명도(peak/평균)가 가장 큰 bin
  M2 bin 합산      : 거리 bin들의 정규화 스펙트럼을 합쳐서 피크 (비동기 결합)
  M3 M2 + 추적     : 한 녹화 안에서 창 사이 심박 변화를 제한한 Viterbi
  M4 학습          : 합산 스펙트럼 등을 특징으로 한 HistGradientBoosting 회귀 (참가자 단위 5-fold)
캐시: monitor/radar60_hr_cache.npz (처음 한 번만 계산)

사용법: python3 scripts/radar60_hr_improve.py [--rebuild]
"""
import argparse
import io
import os
import pickle
import zipfile
import zlib

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = os.path.expanduser("~/data/mmwave_public/zenodo_60ghz_110p")
CACHE = os.path.join(os.path.dirname(__file__), "..", "monitor", "radar60_hr_cache.npz")
FS = 10.0
WIN_S, STEP_S = 30, 5
BINS = list(range(2, 14))
HR_GRID = np.arange(40, 151)  # BPM, 1 BPM 간격
SCENARIOS = ["Lying/Rest", "Sitting/Rest", "Lying/Post-exercise", "Sitting/Post-exercise"]

_ALLOWED = {
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("builtins", "list"), ("builtins", "tuple"), ("builtins", "dict"), ("builtins", "set"),
    ("builtins", "complex"), ("builtins", "slice"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"허용되지 않은 객체: {module}.{name}")


def bandpass(x, lo, hi, fs, order=4):
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=fs, output="sos"), x, axis=0)


def spectrum_on_grid(x, fs, nfft=4096):
    """x: (T, K) -> (K, 111) 40~150 BPM 격자의 파워 스펙트럼."""
    x = (x - x.mean(0)) * np.hanning(len(x))[:, None]
    p = np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs) * 60
    return np.stack([np.interp(HR_GRID, f, p[:, k]) for k in range(p.shape[1])])


def process(z, folder):
    ts = pd.read_csv(io.BytesIO(z.read(folder + "radar_timestamps.csv")), header=None, parse_dates=[0]).squeeze()
    t_r = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
    rffts, _ = _SafeUnpickler(io.BytesIO(zlib.decompress(z.read(folder + "radar_rFFTs.zlib")))).load()
    arr = np.stack([np.mean(r, axis=0) for r in rffts])
    n = min(len(arr), len(t_r))
    arr, t_r = arr[:n], t_r[:n]
    sel = arr[:, BINS]
    mag = np.abs(sel).mean(0)
    ph = np.unwrap(np.angle(sel), axis=0)
    ph = ph - ph.mean(0)
    heart = bandpass(ph, 0.8, 2.5, FS)

    ecg = pd.read_csv(io.BytesIO(z.read(folder + "movesense_ecg.csv")), parse_dates=["Timestamp"])
    t_e = (ecg["Timestamp"] - ts.iloc[0]).dt.total_seconds().to_numpy()
    fs_e = len(t_e) / (t_e[-1] - t_e[0])
    e = bandpass(ecg["mV"].to_numpy()[:, None], 5, 15, fs_e)[:, 0]
    pk, _ = find_peaks(e, height=np.percentile(np.abs(e), 99) * 0.4, distance=int(0.3 * fs_e))
    r_t = t_e[pk]

    S, ref, strong, mot = [], [], [], []
    for st in np.arange(0, t_r[-1] - WIN_S, STEP_S):
        m = (t_r >= st) & (t_r < st + WIN_S)
        if m.sum() < WIN_S * FS * 0.9:
            continue
        beats = r_t[(r_t >= st) & (r_t < st + WIN_S)]
        if len(beats) < 10:
            continue
        S.append(spectrum_on_grid(heart[m], FS))
        ref.append(60.0 / np.median(np.diff(beats)))
        strong.append(mag)
        mot.append(np.abs(np.diff(ph[m], axis=0)).mean())
    return np.array(S), np.array(ref), np.array(strong), np.array(mot)


def build_cache():
    z = zipfile.ZipFile(os.path.join(ROOT, "db_records.zip"))
    S, ref, mag, mot, pid, sc, rec = [], [], [], [], [], [], []
    k = 0
    for i in range(1, 111):
        for s in SCENARIOS:
            try:
                a, b, c, d = process(z, f"P{i:03d}/{s}/")
            except Exception as ex:
                print(f"  [P{i:03d} {s}] 실패: {type(ex).__name__}: {str(ex)[:60]}", flush=True)
                continue
            S.append(a); ref.append(b); mag.append(c); mot.append(d)
            pid += [i] * len(b); sc += [s] * len(b); rec += [k] * len(b)
            k += 1
        print(f"P{i:03d} 완료", flush=True)
    np.savez_compressed(CACHE, S=np.concatenate(S), ref=np.concatenate(ref), mag=np.concatenate(mag),
                        mot=np.concatenate(mot), pid=np.array(pid), sc=np.array(sc), rec=np.array(rec))


def peak_of(spec):
    return HR_GRID[np.argmax(spec, axis=-1)]


def viterbi(spec, max_jump=8):
    """spec: (T,111) 정규화 스펙트럼. 창 사이 심박 변화를 max_jump BPM 이내로 제한한 최대 경로."""
    T, K = spec.shape
    logp = np.log(spec + 1e-6)
    dp = np.full((T, K), -1e18)
    bp = np.zeros((T, K), int)
    dp[0] = logp[0]
    for t in range(1, T):
        for k in range(K):
            lo, hi = max(0, k - max_jump), min(K, k + max_jump + 1)
            j = lo + np.argmax(dp[t - 1, lo:hi])
            dp[t, k] = dp[t - 1, j] + logp[t, k]
            bp[t, k] = j
    path = [int(np.argmax(dp[-1]))]
    for t in range(T - 1, 0, -1):
        path.append(bp[t, path[-1]])
    return HR_GRID[path[::-1]]


def report(name, est, ref, sc):
    err = np.abs(est - ref)
    row = " | ".join(f"{s.split('/')[0][:3]}/{s.split('/')[1][:4]} {err[sc == s].mean():5.1f}" for s in sorted(set(sc)))
    print(f"{name:<14} MAE {err.mean():5.2f} | 중앙값 {np.median(err):5.2f} | 5 이내 {np.mean(err <= 5):.3f} || {row}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    if args.rebuild or not os.path.exists(CACHE):
        build_cache()
    d = np.load(CACHE)
    S, ref, mag, mot, pid, sc, rec = (d[k] for k in ("S", "ref", "mag", "mot", "pid", "sc", "rec"))
    print(f"창 {len(S)}개, 참가자 {len(set(pid))}명, 녹화 {len(set(rec))}개\n")

    norm = S / (S.sum(-1, keepdims=True) + 1e-12)           # (N, bins, 111)
    sharp = S.max(-1) / (S.mean(-1) + 1e-12)                # (N, bins) 피크 선명도

    m0 = peak_of(norm[np.arange(len(S)), np.argmax(mag, axis=1)])
    report("M0 기준선", m0, ref, sc)
    m1 = peak_of(norm[np.arange(len(S)), np.argmax(sharp, axis=1)])
    report("M1 bin 선택", m1, ref, sc)
    comb = norm.sum(1)
    comb = comb / comb.sum(-1, keepdims=True)
    m2 = peak_of(comb)
    report("M2 bin 합산", m2, ref, sc)
    m3 = np.zeros(len(S))
    for r in set(rec):
        idx = np.where(rec == r)[0]
        m3[idx] = viterbi(comb[idx])
    report("M3 합산+추적", m3, ref, sc)

    feats = np.concatenate([comb, sharp, mot[:, None], np.log(mag + 1e-9)], axis=1)
    m4 = np.zeros(len(S))
    for tr, te in GroupKFold(5).split(feats, ref, groups=pid):
        m4[te] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0).fit(feats[tr], ref[tr]).predict(feats[te])
    report("M4 학습(GBR)", m4, ref, sc)
    m5 = np.zeros(len(S))
    feats5 = np.concatenate([feats, m2[:, None], m3[:, None]], axis=1)
    for tr, te in GroupKFold(5).split(feats5, ref, groups=pid):
        m5[te] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0).fit(feats5[tr], ref[tr]).predict(feats5[te])
    report("M5 학습+피크", m5, ref, sc)

    # 단순 평균(항상 같은 값) 대비: 이 데이터에서 아무것도 안 해도 나오는 오차
    report("참고: 평균값", np.full(len(ref), ref.mean()), ref, sc)


if __name__ == "__main__":
    main()
