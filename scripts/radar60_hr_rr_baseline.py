"""
공개 60GHz 레이더 데이터(Zenodo 18599983, 110명, ECG 기준값)로 심박·호흡 추정 기준선을 만든다.
  - 레이더: range FFT 위상(가장 신호 큰 거리 bin) -> unwrap -> 대역통과 -> 30초 창 FFT 피크
      호흡 0.1~0.5Hz, 심박 0.8~2.5Hz
  - 기준 심박: Movesense ECG의 R-peak(대역통과 5~15Hz + find_peaks)로 같은 30초 창의 평균 심박
  - 기준 호흡: Movesense 가속도(세 축 PCA) 대역통과 후 FFT 피크 (정답이 아니라 보조 기준. 한계는 보고서에 명시)
평가: 창 단위 MAE, 5 BPM 이내 비율, 참가자 단위 요약. 학습 없는 신호처리 기준선이라 분할 필요 없음.

사용법: python3 scripts/radar60_hr_rr_baseline.py [--max-participants 110] [--scenarios Lying/Rest Sitting/Rest]
"""
import argparse
import io
import json
import os
import pickle
import zipfile
import zlib

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

ROOT = os.path.expanduser("~/data/mmwave_public/zenodo_60ghz_110p")
WIN_S, STEP_S = 30, 15
FS_RADAR = 10.0  # chirp PERIODICITY 100ms


def bandpass(x, lo, hi, fs, order=4):
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=fs, output="sos"), x)


def peak_freq(x, fs, lo, hi, nfft=4096):
    x = (x - x.mean()) * np.hanning(len(x))
    p = np.abs(np.fft.rfft(x, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    m = (f >= lo) & (f <= hi)
    return f[m][np.argmax(p[m])]


def read_zip_csv(z, name, **kw):
    return pd.read_csv(io.BytesIO(z.read(name)), **kw)


_ALLOWED = {
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("builtins", "list"), ("builtins", "tuple"), ("builtins", "dict"), ("builtins", "set"),
    ("builtins", "complex"), ("builtins", "slice"),
}


class _SafeUnpickler(pickle.Unpickler):
    """받은 데이터는 신뢰할 수 없으므로 numpy 배열 복원에 필요한 클래스만 허용한다."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"허용되지 않은 객체: {module}.{name}")


def radar_phase(z, folder):
    rffts, _ = _SafeUnpickler(io.BytesIO(zlib.decompress(z.read(folder + "radar_rFFTs.zlib")))).load()
    arr = np.stack([np.mean(r, axis=0) for r in rffts])  # (T, bins) complex
    mag = np.abs(arr).mean(0)
    lo, hi = 2, min(14, arr.shape[1])  # 약 0.6~4.4m
    b = lo + int(np.argmax(mag[lo:hi]))
    return np.unwrap(np.angle(arr[:, b])), b


def process(z, folder):
    ts = pd.read_csv(io.BytesIO(z.read(folder + "radar_timestamps.csv")), header=None, parse_dates=[0]).squeeze()
    t_radar = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
    phase, _ = radar_phase(z, folder)
    n = min(len(phase), len(t_radar))
    phase, t_radar = phase[:n], t_radar[:n]
    phase = phase - phase.mean()
    breath = bandpass(phase, 0.1, 0.5, FS_RADAR)
    heart = bandpass(phase, 0.8, 2.5, FS_RADAR)

    ecg = read_zip_csv(z, folder + "movesense_ecg.csv", parse_dates=["Timestamp"])
    acc = read_zip_csv(z, folder + "movesense_acc.csv", parse_dates=["Timestamp"])
    t0 = ts.iloc[0]
    t_ecg = (ecg["Timestamp"] - t0).dt.total_seconds().to_numpy()
    fs_ecg = len(t_ecg) / (t_ecg[-1] - t_ecg[0])
    e = bandpass(ecg["mV"].to_numpy(), 5, 15, fs_ecg)
    thr = np.percentile(np.abs(e), 99) * 0.4
    pk, _ = find_peaks(e, height=thr, distance=int(0.3 * fs_ecg))
    r_t = t_ecg[pk]

    t_acc = (acc["Timestamp"] - t0).dt.total_seconds().to_numpy()
    fs_acc = len(t_acc) / (t_acc[-1] - t_acc[0])
    a = acc[[c for c in acc.columns if c != "Timestamp"]].to_numpy(float)
    a = a - a.mean(0)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    a1 = bandpass(a @ vt[0], 0.1, 0.5, fs_acc)

    rows = []
    for st in np.arange(0, t_radar[-1] - WIN_S, STEP_S):
        en = st + WIN_S
        mr = (t_radar >= st) & (t_radar < en)
        if mr.sum() < WIN_S * FS_RADAR * 0.9:
            continue
        beats = r_t[(r_t >= st) & (r_t < en)]
        if len(beats) < 10:
            continue
        ref_hr = 60.0 / np.median(np.diff(beats))
        ma = (t_acc >= st) & (t_acc < en)
        rows.append({
            "hr_est": peak_freq(heart[mr], FS_RADAR, 0.8, 2.5) * 60,
            "hr_ref": ref_hr,
            "rr_est": peak_freq(breath[mr], FS_RADAR, 0.1, 0.5) * 60,
            "rr_ref": peak_freq(a1[ma], fs_acc, 0.1, 0.5) * 60,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-participants", type=int, default=110)
    ap.add_argument("--scenarios", nargs="+", default=["Lying/Rest", "Sitting/Rest"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "monitor", "radar60_baseline.json"))
    args = ap.parse_args()

    z = zipfile.ZipFile(os.path.join(ROOT, "db_records.zip"))
    results, fails = [], 0
    for i in range(1, args.max_participants + 1):
        pid = f"P{i:03d}"
        for sc in args.scenarios:
            folder = f"{pid}/{sc}/"
            try:
                rows = process(z, folder)
            except Exception as ex:
                fails += 1
                print(f"  [{pid} {sc}] 실패: {type(ex).__name__}: {str(ex)[:80]}", flush=True)
                continue
            for r in rows:
                r.update(pid=pid, scenario=sc)
            results += rows
        print(f"{pid} 완료, 누적 창 {len(results)}", flush=True)
    df = pd.DataFrame(results)
    if df.empty:
        print("결과 없음")
        return
    for k, lo_ok in (("hr", 5.0), ("rr", 3.0)):
        err = (df[f"{k}_est"] - df[f"{k}_ref"]).abs()
        print(f"[{k.upper()}] 창 {len(df)}개 / 참가자 {df.pid.nunique()}명 | MAE {err.mean():.2f} | "
              f"중앙값 {err.median():.2f} | {lo_ok:.0f} 이내 {np.mean(err <= lo_ok):.3f}", flush=True)
        print(df.assign(err=err).groupby("scenario").err.agg(["mean", "median", "count"]).round(2).to_string())
    df.to_json(args.out, orient="records")
    print(f"실패 {fails}건, 저장: {args.out}")


if __name__ == "__main__":
    main()
