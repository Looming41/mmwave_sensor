"""
심박 추정 개선 2: 호흡 배음 제거.
창마다 호흡수(rr)를 먼저 추정 -> 심박 스펙트럼에서 rr의 2~6배 주파수 주변(+-width BPM)을 지우고 피크를 찾는다.
호흡 추정은 호흡대역(0.1~0.5Hz) 위상 스펙트럼을 거리 bin 전체에서 합산한 피크.
기준선 M0/M2(radar60_hr_improve.py의 캐시)와 같은 창, 같은 기준 심박으로 비교.
캐시: monitor/radar60_rr_cache.npz

사용법: python3 scripts/radar60_hr_harmonic.py [--rebuild]
"""
import argparse
import io
import os
import sys
import zipfile
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from radar60_hr_improve import (BINS, CACHE as HR_CACHE, FS, HR_GRID, ROOT, SCENARIOS, STEP_S, WIN_S,
                                _SafeUnpickler, bandpass, peak_of, report)

RR_CACHE = os.path.join(os.path.dirname(__file__), "..", "monitor", "radar60_rr_cache.npz")
RR_GRID = np.arange(4, 41, 0.5)  # BPM


def rr_spectrum(x):
    x = (x - x.mean(0)) * np.hanning(len(x))[:, None]
    nfft = 4096
    p = np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / FS) * 60
    p = np.stack([np.interp(RR_GRID, f, p[:, k]) for k in range(p.shape[1])])
    p = p / (p.sum(-1, keepdims=True) + 1e-12)
    return p.sum(0)


def process_rr(z, folder):
    ts = pd.read_csv(io.BytesIO(z.read(folder + "radar_timestamps.csv")), header=None, parse_dates=[0]).squeeze()
    t_r = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
    rffts, _ = _SafeUnpickler(io.BytesIO(zlib.decompress(z.read(folder + "radar_rFFTs.zlib")))).load()
    arr = np.stack([np.mean(r, axis=0) for r in rffts])
    n = min(len(arr), len(t_r))
    arr, t_r = arr[:n], t_r[:n]
    ph = np.unwrap(np.angle(arr[:, BINS]), axis=0)
    ph = ph - ph.mean(0)
    breath = bandpass(ph, 0.1, 0.5, FS)
    ecg = pd.read_csv(io.BytesIO(z.read(folder + "movesense_ecg.csv")), parse_dates=["Timestamp"])
    t_e = (ecg["Timestamp"] - ts.iloc[0]).dt.total_seconds().to_numpy()
    # HR 캐시와 같은 창을 쓰려면 같은 조건(창 필터)이어야 하므로 R-peak 개수 조건을 동일하게 재현
    from scipy.signal import find_peaks
    fs_e = len(t_e) / (t_e[-1] - t_e[0])
    e = bandpass(ecg["mV"].to_numpy()[:, None], 5, 15, fs_e)[:, 0]
    pk, _ = find_peaks(e, height=np.percentile(np.abs(e), 99) * 0.4, distance=int(0.3 * fs_e))
    r_t = t_e[pk]
    out = []
    for st in np.arange(0, t_r[-1] - WIN_S, STEP_S):
        m = (t_r >= st) & (t_r < st + WIN_S)
        if m.sum() < WIN_S * FS * 0.9:
            continue
        if ((r_t >= st) & (r_t < st + WIN_S)).sum() < 10:
            continue
        out.append(RR_GRID[np.argmax(rr_spectrum(breath[m]))])
    return np.array(out)


def build():
    z = zipfile.ZipFile(os.path.join(ROOT, "db_records.zip"))
    rr = []
    for i in range(1, 111):
        for s in SCENARIOS:
            try:
                rr.append(process_rr(z, f"P{i:03d}/{s}/"))
            except Exception as ex:
                print(f"  [P{i:03d} {s}] 실패: {type(ex).__name__}: {str(ex)[:60]}", flush=True)
                rr.append(np.array([]))
        print(f"P{i:03d} 완료", flush=True)
    np.savez_compressed(RR_CACHE, rr=np.concatenate(rr))


def notch(comb, rr, width, kmax=6):
    out = comb.copy()
    for i in range(len(out)):
        for k in range(2, kmax + 1):
            c = rr[i] * k
            out[i, np.abs(HR_GRID - c) <= width] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    if args.rebuild or not os.path.exists(RR_CACHE):
        build()
    d = np.load(HR_CACHE)
    S, ref, mag, sc = d["S"], d["ref"], d["mag"], d["sc"]
    rr = np.load(RR_CACHE)["rr"]
    assert len(rr) == len(S), (len(rr), len(S))
    norm = S / (S.sum(-1, keepdims=True) + 1e-12)
    comb = norm.sum(1)
    comb = comb / comb.sum(-1, keepdims=True)
    m0 = peak_of(norm[np.arange(len(S)), np.argmax(mag, axis=1)])
    report("M0 기준선", m0, ref, sc)
    report("M2 bin 합산", peak_of(comb), ref, sc)
    for w in (2, 3, 4, 6):
        report(f"M2+배음제거 w{w}", peak_of(notch(comb, rr, w)), ref, sc)
    # 호흡 자체 정확도 참고: 기준 심박 대비가 아니라 추정 rr 분포
    print(f"\n추정 호흡수 평균 {rr.mean():.1f} BPM (시나리오별: " + ", ".join(f"{s} {rr[sc==s].mean():.1f}" for s in sorted(set(sc))) + ")")


if __name__ == "__main__":
    main()
