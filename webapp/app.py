"""
71803 이상감지 모델을 mmWave 실시간 데이터에 붙인 웹 대시보드.

주의: 이상감지 모델(models/anomaly_classifier.joblib)은 AI Hub 71803의 10분
간격 데이터로 학습됐다. mmWave는 훨씬 빠르게 값을 낸다(초 단위). 그래서 롤링
피처(heart_rate_roll_mean_3 등)를 "최근 N개 샘플"이 아니라 "최근 30분/60분"
같은 실제 시간창으로 다시 계산한다 — 원래 피처가 30분/60분 평균을 의도한 거라,
이렇게 해야 학습 때와 같은 의미의 값이 된다.

수면단계 모델(models/sleep_stage_classifier.joblib)은 검증 정확도 34.5%로
참고용일 뿐이다. HRV 피처(hr_sdnn_5, hr_rmssd_5)는 원래 beat-to-beat RR
interval이 필요한데 mmWave는 평균 bpm만 주므로, 여기선 5분 윈도우 내 bpm
표준편차/제곱평균제곱근차분으로 근사한다 — 근사치라는 점을 UI에도 명시한다.

사용법:
  python3 webapp/app.py [--serial-port /dev/ttyACM0]
  브라우저에서 http://localhost:5050 접속
"""
import argparse
import asyncio
import csv
import json
import math
import os
import re
import socket
import struct
import sys
import threading
import time
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import serial
from flask import Flask, jsonify, render_template, request

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
LOG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "processed", "webapp_log.csv"
)
PHASE_LOG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "processed", "phase_log.csv"
)
_phase_f = None
_phase_n = 0


def _append_phase(ts, total, breath, heart):
    """센서가 초당 약 10회 내보내는 원본 위상(total/breath/heart)을 저장. 직접 신호처리하기 위한 원자료."""
    global _phase_f, _phase_n
    if _phase_f is None:
        os.makedirs(os.path.dirname(PHASE_LOG_PATH), exist_ok=True)
        new = not os.path.exists(PHASE_LOG_PATH)
        _phase_f = open(PHASE_LOG_PATH, "a", newline="")
        if new:
            _phase_f.write("t_pc,total_phase,breath_phase,heart_phase\n")
    _phase_f.write(f"{ts:.3f},{total},{breath},{heart}\n")
    _phase_n += 1
    if _phase_n % 50 == 0:
        _phase_f.flush()


WIFI_CSI_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "wifi_csi_log.csv")
WIFI_VITALS_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "wifi_vitals_log.csv")
WIFI_CSI_MAGIC, WIFI_VITALS_MAGIC = 0xC5110001, 0xC5110002
WIFI_CSI_HDR = struct.Struct("<IBBHIIbbBB")  # RuView ADR-018: magic, node, n_ant, n_sub, freq, seq, rssi, noise, ppdu, flags
WIFI_VITALS = struct.Struct("<IBBHIbBHffI")  # magic, node, flags, br*100, hr*10000, rssi, persons, -, motion, presence, ts_ms


def _open_log(path, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    f = open(path, "a", newline="")
    if new:
        f.write(header + "\n")
    return f


def wifi_worker(port, allow):
    """RuView 펌웨어(ESP32-S3)가 UDP로 보내는 원본 CSI와 1초 생체신호를 받아 PC 시계로 기록하고 화면 값을 갱신."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError as ex:
        latest["wifi_status"] = f"UDP {port} 사용 불가: {ex.strerror}"
        return
    sock.settimeout(2)
    csi_f = _open_log(WIFI_CSI_LOG_PATH, "t_pc,seq,rssi,noise,n_ant,n_sub,freq_mhz,iq_hex")
    vit_f = _open_log(WIFI_VITALS_LOG_PATH, "t_pc,presence,motion_flag,breath_rate,heart_rate,rssi,persons,motion_energy,presence_score,t_dev_ms")
    n_csi, win_start, win_n, last_flush = 0, time.time(), 0, time.time()
    while True:
        try:
            data, (src, _) = sock.recvfrom(4096)
        except socket.timeout:
            data = None
        now = time.time()
        if data and src in allow and len(data) >= 4:
            magic = struct.unpack_from("<I", data)[0]
            if magic == WIFI_CSI_MAGIC and len(data) >= WIFI_CSI_HDR.size:
                _, _, n_ant, n_sub, freq, seq, rssi, noise, _, _ = WIFI_CSI_HDR.unpack_from(data)
                iq = data[WIFI_CSI_HDR.size:WIFI_CSI_HDR.size + 2 * n_ant * n_sub]
                csi_f.write(f"{now:.3f},{seq},{rssi},{noise},{n_ant},{n_sub},{freq},{iq.hex()}\n")
                n_csi += 1
                win_n += 1
            elif magic == WIFI_VITALS_MAGIC and len(data) >= WIFI_VITALS.size:
                _, _, flags, br, hr, rssi, persons, _, motion, pres, ts_ms = WIFI_VITALS.unpack_from(data)
                br, hr = br / 100, hr / 10000
                vit_f.write(f"{now:.3f},{flags & 1},{(flags >> 2) & 1},{br:.2f},{hr:.2f},{rssi},{persons},{motion:.4f},{pres:.4f},{ts_ms}\n")
                with state_lock:
                    latest.update({
                        "wifi_presence": bool(flags & 1), "wifi_motion": round(motion, 2),
                        "wifi_br": round(br, 1) if br > 0 else None, "wifi_hr": round(hr, 1) if hr > 0 else None,
                        "wifi_rssi": rssi, "wifi_updated_at": datetime.now().strftime("%H:%M:%S"),
                    })
        if now - win_start >= 5:
            with state_lock:
                latest["wifi_rate"] = round(win_n / (now - win_start), 1)
                stale = latest.get("wifi_updated_at") is None or win_n == 0
                latest["wifi_status"] = "수신 없음" if stale else "수신 중"
            win_start, win_n = now, 0
        if now - last_flush >= 2:
            csi_f.flush()
            vit_f.flush()
            last_flush = now


WIFI_SERIAL_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "wifi_csi_serial_log.csv")
WIFI_EPOCH_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "wifi_epoch_log.csv")
WIFI_BOARD_ID = "28:84:85:BA:1D:D4"  # CSI 수신 보드(ESP32-S3, firmware/csi_stream) USB 시리얼 번호


def _wifi_summary(buf):
    """최근 CSI 진폭으로 화면용 움직임 지수, 호흡수, 심박수 추정(실험값)과 각 피크의 선명도(피크/평균, 클수록 믿을 만함).
    buf: [(t, 진폭 벡터)]. 반환: motion, br, hr, br_q, hr_q (데이터가 모자라면 None)."""
    t = np.array([b[0] for b in buf])
    A = np.array([b[1] for b in buf])
    A = A[:, A.mean(0) > 1]
    if A.shape[1] < 10:
        return None, None, None, None, None
    recent = A[t >= t[-1] - 2]
    motion = float(np.abs(np.diff(recent, axis=0)).mean() / (A.mean() + 1e-9) * 100) if len(recent) > 3 else None
    if t[-1] - t[0] < 20 or len(t) < 150:
        return motion, None, None, None, None
    g = np.arange(t[0], t[-1], 0.1)
    X = np.stack([np.interp(g, t, A[:, k]) for k in range(A.shape[1])], 1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    f = np.fft.rfftfreq(4096, 0.1)
    x = np.linalg.svd(X - X.mean(0), full_matrices=False)[0][:, 0]
    x = (x - np.polyval(np.polyfit(g - g[0], x, 2), g - g[0])) * np.hanning(len(x))
    p = np.abs(np.fft.rfft(x, 4096)) ** 2
    m = (f >= 0.1) & (f <= 0.5)
    br = float(f[m][np.argmax(p[m])] * 60)
    br_q = float(p[m].max() / (p[(f > 0.05) & (f < 1.0)].mean() + 1e-12))
    # 심박: 서브캐리어별 심박대역(0.8~2.0Hz) 파워 합의 피크, 호흡 배음은 깎음
    P = np.abs(np.fft.rfft((X - X.mean(0)) * np.hanning(len(X))[:, None], 4096, axis=0)) ** 2
    h = (f >= 0.8) & (f <= 2.0)
    ph = P[h].sum(1) / (P[(f > 0.05) & (f < 3.0)].sum(1).mean() + 1e-12)
    for k in (2, 3, 4):
        ph[np.abs(f[h] - k * br / 60) < 0.05] *= 0.2
    hr = float(f[h][np.argmax(ph)] * 60)
    hr_q = float(ph.max() / (ph.mean() + 1e-12))
    return motion, br, hr, br_q, hr_q


def wifi_serial_worker():
    """USB로 연결된 CSI 보드의 'C,<ms>,<rssi>,<iq hex>' 줄을 PC 시계로 기록하고 화면 값(움직임, 호흡 추정)을 갱신."""
    log_f = _open_log(WIFI_SERIAL_LOG_PATH, "t_pc,t_dev_ms,rssi,iq_hex")
    ep_f = _open_log(WIFI_EPOCH_LOG_PATH, "t,motion,br,hr,br_q,hr_q,rssi,n")
    ep_start, ep_vals = None, []  # 30초 에폭 요약(수면단계 통합용)
    buf = deque()
    est = {k: deque(maxlen=5) for k in ("br", "hr", "br_q", "hr_q")}  # 최근 5회(약 10초) 추정의 중앙값을 표시
    win_n, win_start, last_calc, last_flush = 0, time.time(), 0.0, time.time()
    while True:
        hits = [p for p in os.listdir("/dev/serial/by-id") if WIFI_BOARD_ID in p] if os.path.isdir("/dev/serial/by-id") else []
        if not hits:
            with state_lock:
                latest["wifi_status"] = "CSI 보드 없음"
            time.sleep(3)
            continue
        try:
            with serial.Serial(os.path.join("/dev/serial/by-id", hits[0]), 921600, timeout=1) as s:
                last_rx = time.time()
                while True:
                    line = s.readline().decode("ascii", errors="ignore").strip()
                    now = time.time()
                    if now - last_rx > 30:
                        # 보드가 멈춘 채 출력이 끊긴 적이 있어(10/28 22:32~) CSI 30초 무수신이면 RTS로 하드 리셋 후 재연결
                        with state_lock:
                            latest["wifi_status"] = "CSI 보드 무응답, 리셋"
                        s.dtr = False
                        s.rts = True
                        time.sleep(0.2)
                        s.rts = False
                        raise serial.SerialException("reset")
                    if line.startswith("C,"):
                        last_rx = now  # 상태 줄(#)만 오고 CSI가 끊긴 경우(10/29 07:11~)도 리셋 대상
                        parts = line.split(",")
                        if len(parts) == 4 and len(parts[3]) == 256:
                            log_f.write(f"{now:.3f},{parts[1]},{parts[2]},{parts[3]}\n")
                            iq = np.frombuffer(bytes.fromhex(parts[3]), dtype=np.int8).astype(np.float32).reshape(64, 2)
                            buf.append((now, np.hypot(iq[:, 0], iq[:, 1])))
                            win_n += 1
                            with state_lock:
                                latest["wifi_rssi"] = int(parts[2])
                    while buf and buf[0][0] < now - 30:
                        buf.popleft()
                    if now - win_start >= 5:
                        with state_lock:
                            latest["wifi_rate"] = round(win_n / (now - win_start), 1)
                            latest["wifi_status"] = "수신 중" if win_n else "수신 없음"
                        win_start, win_n = now, 0
                    if now - last_calc >= 2 and len(buf) > 20:
                        last_calc = now
                        motion, br, hr, br_q, hr_q = _wifi_summary(list(buf))
                        if br is not None:
                            for k, v in (("br", br), ("hr", hr), ("br_q", br_q), ("hr_q", hr_q)):
                                est[k].append(v)
                        med = {k: round(float(np.median(v)), 1) if v else None for k, v in est.items()}
                        if motion is not None:
                            e0 = now // 30 * 30
                            if ep_start is not None and e0 != ep_start and ep_vals:
                                ep_f.write(f"{ep_start + 15:.0f},{np.mean(ep_vals):.3f}," + ",".join("" if med[k] is None else str(med[k]) for k in ("br", "hr", "br_q", "hr_q"))
                                           + f",{latest.get('wifi_rssi')},{len(ep_vals)}\n")
                                ep_f.flush()
                                ep_vals = []
                            ep_start = e0
                            ep_vals.append(motion)
                        with state_lock:
                            latest.update({"wifi_motion": None if motion is None else round(motion, 2),
                                           "wifi_br": med["br"], "wifi_hr": med["hr"], "wifi_br_q": med["br_q"], "wifi_hr_q": med["hr_q"],
                                           "wifi_updated_at": datetime.now().strftime("%H:%M:%S")})
                    if now - last_flush >= 2:
                        log_f.flush()
                        last_flush = now
        except (serial.SerialException, OSError):
            with state_lock:
                latest["wifi_status"] = "CSI 보드 연결 끊김"
            time.sleep(2)


NIGHT_STATE_PATH = os.path.join(os.path.dirname(__file__), "..", "monitor", "night_session.json")


def stage_worker():
    """밤샘 측정 중이면 1분마다 그 밤 기록 전체로 3단계 수면단계(scripts/live_stage.py, WiFi 뒤척임 규칙 포함)를 다시 계산."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    try:
        import live_stage
    except Exception as ex:  # 모델/스크립트 문제로 대시보드 전체가 죽지 않도록
        with state_lock:
            latest["live_stage_status"] = f"수면단계 모듈 오류: {type(ex).__name__}"
        return
    while True:
        status, payload = None, {}
        try:
            with open(NIGHT_STATE_PATH, encoding="utf-8") as fh:
                session = json.load(fh)["session"]
        except (OSError, ValueError, KeyError):
            session = None
            status = "밤샘 측정(start_night.sh) 중에만 계산"
        if session:
            try:
                out = live_stage.stage_session(session)
                if out is None:
                    status = "측정 20분 후부터 표시"
                else:
                    last = out.iloc[-1]
                    mins = (out.stage.value_counts() * 0.5).round().astype(int).to_dict()
                    tail = out.tail(960)  # 최근 8시간
                    slept = out[out.stage.isin(["Light", "Deep", "REM"])]
                    payload = {
                        "live_stage": last.stage,
                        "live_stage_minutes": mins,
                        "live_stage_moving": bool(last.moving),
                        "live_stage_wifi_motion": None if pd.isna(last.wifi_motion) else round(float(last.wifi_motion), 1),
                        "live_stage_onset": datetime.fromtimestamp(slept.t.iloc[0] - 15).strftime("%H:%M") if len(slept) else None,
                        "live_hypno": [[round(float(t)), st] for t, st in zip(tail.t, tail.stage)],
                        "live_stage_wifi_used": bool(out.wifi_motion.notna().sum() >= 20),
                        "hr_est": None if pd.isna(last.get("hr_est")) else round(float(last.hr_est)),
                    }
                    status = f"{session} · {datetime.now().strftime('%H:%M')} 계산"
            except Exception as ex:
                status = f"계산 실패: {type(ex).__name__}: {ex}"[:120]
        with state_lock:
            if not payload:
                for k in ("live_stage", "live_stage_minutes", "live_hypno", "live_stage_onset", "hr_est"):
                    latest[k] = None
            latest.update(payload)
            latest["live_stage_status"] = status
        time.sleep(60)


LINE_RE = re.compile(r"(\w+):\s*(-?\d+\.?\d*)")

ANOMALY_FEATURES = [
    "heart_rate", "breath_rate",
    "heart_rate_diff", "heart_rate_roll_mean_3", "heart_rate_roll_std_3",
    "heart_rate_roll_mean_6", "heart_rate_roll_std_6",
    "breath_rate_diff", "breath_rate_roll_mean_3", "breath_rate_roll_std_3",
    "breath_rate_roll_mean_6", "breath_rate_roll_std_6",
]
SLEEP_FEATURES = [
    "heart_rate", "respiratory_rate",
    "hr_mean", "hr_sdnn_5", "hr_rmssd_5", "hr_slope_3",
    "rr_mean", "rr_sd_5", "rr_slope_3",
    "hr_rr_ratio", "hr_rr_product",
]

WINDOW_30MIN = 30 * 60
WINDOW_60MIN = 60 * 60
WINDOW_5MIN = 5 * 60
WINDOW_3MIN = 3 * 60
HISTORY_MAX = 720
HR_OFFSET = 13.0  # 센서 심박은 밴드보다 평균 약 13 BPM 높음(7밤 +7~+19). 한 밤 빼기 보정 후 MAE 8.8, ±5 이내 30%, 밴드와 상관 ≈ 0.
# 선형 보정(창 5~60분, 중앙값/하위분위)은 기울기 -0.08로 센서 정보가 없어 상수(밴드 평균 66)와 같은 MAE 4.1 -> 측정이 아니므로 적용 안 함

app = Flask(__name__)
anomaly_model = joblib.load(os.path.join(MODELS_DIR, "anomaly_classifier.joblib"))
sleep_model = joblib.load(os.path.join(MODELS_DIR, "sleep_stage_classifier.joblib"))

# Apnea-ECG(PhysioNet)로 학습한 1분 단위 무호흡 모델. hr_only 서브모델만 쓴다 —
# full 서브모델은 박동 간격 기반 심박변이도가 필요한데 mmWave가 못 주는 값이라서.
_apnea_bundle = joblib.load(os.path.join(MODELS_DIR, "apnea_minute_classifier.joblib"))
apnea_model = _apnea_bundle["hr_only"]["model"]
APNEA_FEATURES = _apnea_bundle["hr_only"]["features"]  # hr_mean, hr_min, hr_max, hr_mean_roll_mean_5, hr_mean_roll_std_5

state_lock = threading.Lock()
history = deque(maxlen=HISTORY_MAX)  # (epoch_sec, heart_rate, breath_rate, distance_cm, presence)
minute_hr_history = deque(maxlen=10)  # 최근 완료된 분들의 hr_mean (5분 롤링용)
current_minute = {"key": None, "values": []}  # 진행 중인 1분 버킷의 심박수 샘플
latest = {
    "heart_rate": None, "breath_rate": None, "distance_cm": None,
    "presence": 0, "anomaly_prob": None,
    "sleep_stage": None, "sleep_stage_prob": None,
    "apnea_prob": None,
    "connected": False, "updated_at": None,
    "band_hr": None, "band_connected": False, "band_status": "꺼짐", "band_updated_at": None,
    "wifi_presence": None, "wifi_motion": None, "wifi_br": None, "wifi_hr": None, "wifi_rssi": None,
    "wifi_rate": None, "wifi_status": "꺼짐", "wifi_updated_at": None,
}
band_samples = deque(maxlen=7200)  # (epoch_sec, band_hr) 최근 2시간치
daily = {"date": None, "hr_sum": 0.0, "br_sum": 0.0, "n": 0, "anomaly_count": 0}
prev_hr, prev_br = None, None
prev_anomaly_flag = False


def update_apnea_minute(ts, hr):
    """1분(wall-clock) 단위로 심박수를 모아뒀다가, 분이 바뀌는 순간 직전 분의
    hr_mean/min/max를 확정하고 최근 5분 롤링 통계와 함께 무호흡 확률을 계산한다.
    """
    minute_key = int(ts // 60)
    if current_minute["key"] is None:
        current_minute["key"] = minute_key
    if minute_key != current_minute["key"] and current_minute["values"]:
        vals = np.array(current_minute["values"])
        hr_mean, hr_min, hr_max = float(vals.mean()), float(vals.min()), float(vals.max())
        minute_hr_history.append(hr_mean)

        roll_mean = float(np.mean(minute_hr_history))
        roll_std = float(np.std(minute_hr_history)) if len(minute_hr_history) > 1 else 0.0

        x = pd.DataFrame(
            [[hr_mean, hr_min, hr_max, roll_mean, roll_std]], columns=APNEA_FEATURES
        )
        prob = float(apnea_model.predict_proba(x)[0, 1])
        latest["apnea_prob"] = round(prob, 3)

        current_minute["key"] = minute_key
        current_minute["values"] = []
    current_minute["values"].append(hr)


def _init_log():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="") as f:
            csv.writer(f).writerow(
                ["timestamp", "heart_rate", "breath_rate", "distance_cm",
                 "presence", "anomaly_prob", "sleep_stage"]
            )


def _append_log(ts, hr, br, distance, presence, prob, stage):
    with open(LOG_PATH, "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S"),
            hr, br, distance, presence, prob, stage,
        ])


def _update_daily(ts, hr, br, is_anomaly):
    today = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    if daily["date"] != today:
        daily.update({"date": today, "hr_sum": 0.0, "br_sum": 0.0, "n": 0, "anomaly_count": 0})
    daily["hr_sum"] += hr
    daily["br_sum"] += br
    daily["n"] += 1
    if is_anomaly:
        daily["anomaly_count"] += 1


def windowed_vals(records, key, now_ts, window_sec):
    return [r[key] for r in records if now_ts - r["ts"] <= window_sec]


def mean_std(vals):
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0


def slope(vals):
    if len(vals) < 2:
        return 0.0
    x = np.arange(len(vals))
    return float(np.polyfit(x, vals, 1)[0])


def rmssd(vals):
    if len(vals) < 2:
        return 0.0
    diffs = np.diff(vals)
    return float(np.sqrt(np.mean(diffs ** 2)))


def build_anomaly_features(records, now_ts, hr, br, hr_diff, br_diff):
    hr30 = windowed_vals(records, "heart_rate", now_ts, WINDOW_30MIN)
    hr60 = windowed_vals(records, "heart_rate", now_ts, WINDOW_60MIN)
    br30 = windowed_vals(records, "breath_rate", now_ts, WINDOW_30MIN)
    br60 = windowed_vals(records, "breath_rate", now_ts, WINDOW_60MIN)
    hr_mean3, hr_std3 = mean_std(hr30)
    hr_mean6, hr_std6 = mean_std(hr60)
    br_mean3, br_std3 = mean_std(br30)
    br_mean6, br_std6 = mean_std(br60)
    return pd.DataFrame([[
        hr, br, hr_diff, hr_mean3, hr_std3, hr_mean6, hr_std6,
        br_diff, br_mean3, br_std3, br_mean6, br_std6,
    ]], columns=ANOMALY_FEATURES)


def build_sleep_features(records, now_ts, hr, br):
    hr5 = windowed_vals(records, "heart_rate", now_ts, WINDOW_5MIN)
    hr3 = windowed_vals(records, "heart_rate", now_ts, WINDOW_3MIN)
    br5 = windowed_vals(records, "breath_rate", now_ts, WINDOW_5MIN)
    br3 = windowed_vals(records, "breath_rate", now_ts, WINDOW_3MIN)

    hr_mean, hr_sdnn5 = mean_std(hr5)
    rr_mean, rr_sd5 = mean_std(br5)
    hr_rmssd5 = rmssd(hr5)
    hr_slope3 = slope(hr3)
    rr_slope3 = slope(br3)
    hr_rr_ratio = hr / br if br else 0.0
    hr_rr_product = hr * br

    return pd.DataFrame([[
        hr, br, hr_mean, hr_sdnn5, hr_rmssd5, hr_slope3,
        rr_mean, rr_sd5, rr_slope3, hr_rr_ratio, hr_rr_product,
    ]], columns=SLEEP_FEATURES)


HR_SERVICE = "0000180d-0000-1000-8000-00805f9b34fb"
HR_MEASUREMENT = "00002a37-0000-1000-8000-00805f9b34fb"


def _parse_band_hr(data):
    """BLE Heart Rate Measurement: flags 비트0=0이면 uint8, 1이면 uint16."""
    return int.from_bytes(data[1:3], "little") if data[0] & 0x01 else data[1]


def _set_band(status, connected=None):
    with state_lock:
        latest["band_status"] = status
        if connected is not None:
            latest["band_connected"] = connected
            if not connected:
                latest["band_hr"] = None


def band_worker(address):
    """샤오미 밴드(Share HR 켜짐)의 BLE 심박 방송을 받아 latest/band_samples에 넣는다. 끊기면 계속 재시도."""
    try:
        from bleak import BleakClient, BleakScanner
    except ImportError:
        _set_band("bleak 미설치", False)
        return

    def on_hr(_, data):
        hr, now = _parse_band_hr(data), time.time()
        with state_lock:
            latest["band_hr"] = hr
            latest["band_updated_at"] = datetime.now().strftime("%H:%M:%S")
            band_samples.append((now, hr))

    async def find():
        found = await BleakScanner.discover(timeout=8, return_adv=True)
        for dev, adv in found.values():
            name = adv.local_name or dev.name or ""
            if (address and dev.address.upper() == address.upper()) or (
                not address and (name.startswith("Xiaomi Smart Band") or HR_SERVICE in [u.lower() for u in adv.service_uuids])
            ):
                return dev
        return None

    async def run():
        while True:
            try:
                _set_band("밴드 검색 중", False)
                dev = await find()
                if dev is None:
                    _set_band("밴드를 찾지 못함 (밴드 Share HR 켜기, 손목 착용)", False)
                    await asyncio.sleep(5)
                    continue
                _set_band("연결 시도 중", False)
                async with BleakClient(dev, timeout=20) as c:
                    await c.start_notify(HR_MEASUREMENT, on_hr)
                    _set_band("연결됨", True)
                    while c.is_connected:
                        await asyncio.sleep(2)
                _set_band("연결 끊김", False)
            except Exception as ex:
                _set_band(f"연결 실패: {type(ex).__name__} (폰 블루투스 끄고 재시도)", False)
                await asyncio.sleep(8)

    asyncio.run(run())


RADAR_BOARD_ID = "10:BD:A3:96:59:30"  # mmWave 레이더(XIAO ESP32C6) USB 시리얼 번호


def resolve_port(port):
    # 재부팅 후 ttyACM 번호가 WiFi 보드와 뒤바뀐 적이 있어(10/29 07:11) 레이더는 시리얼 번호로 먼저 찾는다
    import glob
    hits = glob.glob(f"/dev/serial/by-id/*{RADAR_BOARD_ID}*")
    if hits:
        return hits[0]
    if port and os.path.exists(port) and os.path.realpath(port) not in [
            os.path.realpath(p) for p in glob.glob(f"/dev/serial/by-id/*{WIFI_BOARD_ID}*")]:
        return port
    by_ids = sorted(b for b in glob.glob("/dev/serial/by-id/*Espressif*") if WIFI_BOARD_ID not in b)
    for b in by_ids:
        if os.path.exists(b):
            return b
    candidates = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if candidates:
        return candidates[0]
    return port


def serial_worker(port, baud):
    global prev_hr, prev_br, prev_anomaly_flag
    buf = {}
    while True:
        ser = None
        actual_port = resolve_port(port)
        try:
            ser = serial.Serial(actual_port, baud, timeout=2)
            # ESP32-C6 USB-JTAG/serial은 리셋 신호를 받아야 출력이 시작되는 경우가 있음(실측)
            ser.dtr, ser.rts = False, True
            time.sleep(0.2)
            ser.rts, ser.dtr = False, True
            with state_lock:
                latest["connected"] = True
            consecutive_empty = 0
            while True:
                raw = ser.readline()
                if not raw:
                    consecutive_empty += 1
                    if consecutive_empty >= 5 or not os.path.exists(actual_port):
                        break
                    continue
                consecutive_empty = 0
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                pairs = LINE_RE.findall(line)
                kv = dict(pairs)
                if "total_phase" in kv and "breath_phase" in kv and "heart_phase" in kv:
                    _append_phase(time.time(), kv["total_phase"], kv["breath_phase"], kv["heart_phase"])
                for key, value in pairs:
                    if key in ("heart_rate", "breath_rate"):
                        buf[key] = float(value)
                    elif key == "distance":
                        buf["distance_cm"] = float(value)

                if "heart_rate" in buf and "breath_rate" in buf:
                    now_ts = time.time()
                    hr, br = buf["heart_rate"], buf["breath_rate"]
                    distance = buf.get("distance_cm")
                    presence = 1 if distance is not None and distance > 0 else 0

                    with state_lock:
                        records = [
                            {"ts": t, "heart_rate": h, "breath_rate": b}
                            for t, h, b, _, _ in history
                        ]
                        hr_diff = 0.0 if prev_hr is None else hr - prev_hr
                        br_diff = 0.0 if prev_br is None else br - prev_br
                        prev_hr, prev_br = hr, br

                        x_anomaly = build_anomaly_features(records, now_ts, hr, br, hr_diff, br_diff)
                        prob = float(anomaly_model.predict_proba(x_anomaly)[0, 1])

                        x_sleep = build_sleep_features(records, now_ts, hr, br)
                        stage_pred = sleep_model.predict(x_sleep)[0]
                        stage_proba = sleep_model.predict_proba(x_sleep)[0]
                        stage_prob = float(max(stage_proba))

                        history.append((now_ts, hr, br, distance, presence))
                        update_apnea_minute(now_ts, hr)

                        is_anomaly = prob >= 0.5
                        newly_anomalous = is_anomaly and not prev_anomaly_flag
                        prev_anomaly_flag = is_anomaly

                        _update_daily(now_ts, hr, br, is_anomaly)
                        _append_log(now_ts, hr, br, distance, presence, round(prob, 3), stage_pred)

                        latest.update({
                            "heart_rate": hr, "breath_rate": br,
                            "heart_rate_cal": round(hr - HR_OFFSET) if hr and hr > 0 else None,
                            "distance_cm": distance, "presence": presence,
                            "anomaly_prob": round(prob, 3),
                            "newly_anomalous": newly_anomalous,
                            "sleep_stage": stage_pred,
                            "sleep_stage_prob": round(stage_prob, 3),
                            "connected": True,
                            "updated_at": datetime.now().strftime("%H:%M:%S"),
                            "daily_avg_hr": round(daily["hr_sum"] / daily["n"], 1) if daily["n"] else None,
                            "daily_avg_br": round(daily["br_sum"] / daily["n"], 1) if daily["n"] else None,
                            "daily_anomaly_count": daily["anomaly_count"],
                        })
                    buf = {}
        except (serial.SerialException, OSError):
            with state_lock:
                latest["connected"] = False
            time.sleep(2)
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
        time.sleep(1)


@app.after_request
def add_cors_headers(response):
    # Welfare_integrated_system(다른 오리진의 정적 페이지, GitHub Pages의 https://
    # 포함)에서 이 API를 fetch로 불러 쓸 수 있게 허용. 로컬호스트 전용 API라
    # 와일드카드로도 위험 적음.
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "*"
    # Chrome의 Private Network Access: https:// 공개 페이지가 localhost 같은
    # 사설/루프백 주소를 호출할 때 이 헤더가 없으면 preflight에서 막힌다.
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET", "OPTIONS"])
def api_status():
    if request.method == "OPTIONS":
        return "", 204  # PNA/CORS preflight 응답 (실제 데이터 없이 헤더만)
    with state_lock:
        bs = list(band_samples)
        bi = 0
        hist = []
        for t, hr, br, _, _ in list(history)[-180:]:
            while bi + 1 < len(bs) and bs[bi + 1][0] <= t:
                bi += 1
            band = bs[bi][1] if bs and bs[bi][0] <= t and t - bs[bi][0] <= 5 else None
            hist.append({"t": t, "heart_rate": hr, "breath_rate": br, "band_hr": band})
        resp = {**latest, "history": hist}
        latest["newly_anomalous"] = False  # 1회성 신호이므로 읽고 나면 소비
        return jsonify(resp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial-port", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--band-address", help="샤오미 밴드 BLE 주소(생략하면 이름/심박 서비스로 자동 검색)")
    parser.add_argument("--no-band", action="store_true", help="밴드 연동 끄기")
    parser.add_argument("--wifi-mode", choices=["serial", "udp"], default="serial",
                        help="serial: USB CSI 보드(firmware/csi_stream, 기본), udp: RuView 펌웨어가 보내는 UDP")
    parser.add_argument("--wifi-port", type=int, default=5005, help="RuView ESP32 CSI UDP 포트")
    parser.add_argument("--wifi-allow", default="192.168.0.12", help="CSI 보드 IP(쉼표로 여러 개)")
    parser.add_argument("--no-wifi", action="store_true", help="WiFi CSI 수신 끄기")
    args = parser.parse_args()

    _init_log()

    t = threading.Thread(
        target=serial_worker, args=(args.serial_port, args.baud), daemon=True
    )
    t.start()
    if not args.no_band:
        threading.Thread(target=band_worker, args=(args.band_address,), daemon=True).start()
    threading.Thread(target=stage_worker, daemon=True).start()
    if not args.no_wifi and args.wifi_mode == "serial":
        threading.Thread(target=wifi_serial_worker, daemon=True).start()
    elif not args.no_wifi:
        allow = {ip.strip() for ip in args.wifi_allow.split(",") if ip.strip()}
        threading.Thread(target=wifi_worker, args=(args.wifi_port, allow), daemon=True).start()

    app.run(host="0.0.0.0", port=args.port, debug=False)
