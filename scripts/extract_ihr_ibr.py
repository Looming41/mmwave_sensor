"""
D 준비: PSG의 원시 ECG와 호흡 신호에서 1Hz 순간심박(IHR)·순간호흡수(IBR)를 추출한다.
TCN-BiGRU-SE 논문(2026)의 전처리를 따른다:
  - R-peak 검출 후 RR 간격 -> IHR(bpm), 평균에서 5SD 넘는 값 제거, 선형보간으로 1Hz
  - 호흡: 0.1~0.5Hz 밴드패스 후 피크 검출(최소 간격 1.7초) -> IBR(회/분), 같은 방식으로 1Hz
  - 210초 윈도우를 30초 간격으로 슬라이딩, 윈도우 중앙 30초 에폭을 라벨로 (입력은 z-score)

상태: 신호 처리 부분은 Apnea-ECG(실제 PSG 신호)로 검증함. SHHS/MESA의 EDF 읽기와 XML 라벨 파서는
아직 없음(데이터 승인 후 실제 파일의 채널명/샘플링 확인한 뒤 작성해야 정확함).

사용법(검증): python3 scripts/extract_ihr_ibr.py --test a01 a02
"""
import argparse
import os

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

OUTLIER_SD = 5.0


def _clean_and_interp(t, v, duration_s):
    """이상치(평균±5SD) 제거 후 1Hz 격자로 선형보간."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    if len(v) < 3:
        return np.full(int(duration_s), np.nan)
    keep = np.abs(v - v.mean()) <= OUTLIER_SD * v.std()
    t, v = t[keep], v[keep]
    grid = np.arange(0, int(duration_s), 1.0)
    return np.interp(grid, t, v)


def _fill_nan(x):
    """결측(NaN)을 선형보간. 일부 레코드는 앞부분 결측이 필터 결과 전체를 NaN으로 만든다(실제로 겪음)."""
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return x
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def detect_r_peaks(ecg, fs):
    """gqrs 기반 R-peak 검출. 같은 레코드에서 xqrs가 a02는 정밀도 0.22(과검출), a03은 재현율 0.74로
    무너졌고 gqrs는 0.85~0.98 / ~0.99로 안정적이어서 gqrs를 기본으로 씀. 진폭을 ~1mV로 맞추고
    극단 스파이크를 잘라서 넣는다."""
    import wfdb.processing as wp
    x = _fill_nan(ecg)
    x = x / (np.percentile(np.abs(x), 99.0) + 1e-9)
    lo, hi = np.percentile(x, [0.5, 99.5])
    x = np.clip(x, lo * 1.5, hi * 1.5)
    return np.asarray(wp.gqrs_detect(sig=x, fs=fs, adc_gain=200, adc_zero=0))


def beat_quality(r_peaks, fs):
    """불량 비율: 생리적으로 불가능한 RR(<0.3s, >2.0s)의 비율. 높으면 그 밤은 제외 후보."""
    rr = np.diff(r_peaks) / fs
    return float(np.mean((rr < 0.3) | (rr > 2.0))) if len(rr) else 1.0


def ihr_1hz(r_peaks, fs, duration_s):
    """R-peak 샘플 인덱스 -> 1Hz IHR(bpm). 생리적으로 불가능한 RR(<0.3s, >2.0s)도 제외."""
    t = r_peaks / fs
    rr = np.diff(t)
    ok = (rr > 0.3) & (rr < 2.0)
    return _clean_and_interp(t[1:][ok], 60.0 / rr[ok], duration_s)


def ibr_1hz(resp, fs, duration_s):
    """호흡 신호 -> 1Hz IBR(회/분)."""
    sos = butter(4, [0.1, 0.5], btype="bandpass", fs=fs, output="sos")
    filt = sosfiltfilt(sos, _fill_nan(resp))
    peaks, _ = find_peaks(filt, distance=int(1.7 * fs))
    t = peaks / fs
    iv = np.diff(t)
    ok = iv > 0
    return _clean_and_interp(t[1:][ok], 60.0 / iv[ok], duration_s)


def make_windows(ihr, ibr, win_s=210, step_s=30, labels=None):
    """(N, 2, win_s) 윈도우와 에폭 중심 시각. labels는 30초 에폭 라벨 배열(없으면 None)."""
    n = min(len(ihr), len(ibr))
    x = np.stack([ihr[:n], ibr[:n]])
    x = (x - np.nanmean(x, axis=1, keepdims=True)) / (np.nanstd(x, axis=1, keepdims=True) + 1e-6)
    half = win_s // 2
    centers = np.arange(half, n - half, step_s)
    wins = np.stack([x[:, c - half:c + half] for c in centers]) if len(centers) else np.empty((0, 2, win_s))
    out_labels = None
    if labels is not None:
        idx = (centers // step_s)
        ok = idx < len(labels)
        wins, centers, out_labels = wins[ok], centers[ok], np.asarray(labels)[idx[ok]]
    return wins, centers, out_labels


def _test_record(data_dir, name):
    """name은 기본 레코드명(예: a01). ECG는 a01에서, 호흡은 a01r에서 따로 읽는다
    (복합 레코드 a01er은 두 파일 길이가 달라 wfdb가 못 읽음)."""
    import wfdb
    e = wfdb.rdrecord(os.path.join(data_dir, name))
    r = wfdb.rdrecord(os.path.join(data_dir, name + "r"))
    fs = int(e.fs)
    ecg = e.p_signal[:, [s.lower() for s in e.sig_name].index("ecg")]
    resp = r.p_signal[:, [s.lower() for s in r.sig_name].index("resp c")]
    n = min(len(ecg), len(resp))
    ecg, resp = ecg[:n], resp[:n]
    dur = n / fs

    peaks = detect_r_peaks(ecg, fs)
    ref = wfdb.rdann(os.path.join(data_dir, name), "qrs").sample
    tol = int(0.05 * fs)  # 검출 R-peak vs 기존 주석: 50ms 이내 매칭
    sub = peaks[:5000]
    hit = np.array([np.min(np.abs(ref - p)) <= tol for p in sub]) if len(ref) else np.array([])
    precision = hit.mean() if len(hit) else float("nan")
    ref5 = ref[ref <= sub[-1]] if len(sub) else ref
    recall = np.mean([np.min(np.abs(sub - r)) <= tol for r in ref5[:5000]]) if len(sub) else float("nan")

    ihr = ihr_1hz(peaks, fs, dur)
    ibr = ibr_1hz(resp, fs, dur)
    wins, centers, _ = make_windows(ihr, ibr)
    print(f"[{name}] {dur / 3600:.1f}시간, fs={fs}Hz | R-peak {len(peaks)}개(주석 {len(ref)}개, "
          f"앞 5000개 정밀도 {precision:.3f} / 재현율 {recall:.3f}, 불량RR비율 {beat_quality(peaks, fs):.3f})")
    print(f"   IHR 평균 {np.nanmean(ihr):.1f} bpm (범위 {np.nanmin(ihr):.0f}~{np.nanmax(ihr):.0f}) | "
          f"IBR 평균 {np.nanmean(ibr):.1f} 회/분 (범위 {np.nanmin(ibr):.0f}~{np.nanmax(ibr):.0f}) | "
          f"윈도우 {wins.shape}")
    return ihr, ibr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="+", help="Apnea-ECG 기본 레코드명(예: a01 a02)")
    ap.add_argument("--data-dir", default=os.path.expanduser("~/다운로드/apnea-ecg-database-1.0.0"))
    args = ap.parse_args()
    for name in args.test or []:
        _test_record(args.data_dir, name)


if __name__ == "__main__":
    main()
