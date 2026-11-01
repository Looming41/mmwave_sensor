"""
WiFi CSI 수신 보드(ESP32-S3, firmware/csi_stream)의 시리얼 출력을 PC 시계와 함께 기록한다.
저장: data/own/<세션>/csi.csv  (t_pc, t_dev_ms, rssi, iq_hex: LLTF 원본 128바이트 = 서브캐리어 64개 x (허수, 실수) int8, hex 2자리씩)
진폭/위상 복원: load_csi() 사용
보드가 빠지거나 재시작돼도 다시 연결해서 이어 쓴다. 약 50행/초(밤 9시간 약 480MB).

사용법: python3 scripts/csi_logger.py --session M01_night6 [--port /dev/serial/by-id/...] [--duration 0]
"""
import argparse
import glob
import os
import signal
import sys
import time

import serial

ROOT = os.path.join(os.path.dirname(__file__), "..")
BOARD_ID = "28:84:85:BA:1D:D4"  # CSI 수신 보드(ESP32-S3) USB 시리얼 번호


def load_csi(path):
    """csi.csv -> (DataFrame[t_pc, t_dev_ms, rssi], 복소 CSI 배열 (행, 64))."""
    import numpy as np
    import pandas as pd
    d = pd.read_csv(path)
    raw = np.frombuffer(bytes.fromhex("".join(d.iq_hex)), dtype=np.int8).reshape(len(d), 64, 2).astype(np.float32)
    return d.drop(columns="iq_hex"), raw[:, :, 1] + 1j * raw[:, :, 0]


def find_port():
    hits = glob.glob(f"/dev/serial/by-id/*{BOARD_ID}*")
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--port")
    ap.add_argument("--duration", type=int, default=0, help="초. 0이면 종료 신호까지")
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "data", "own", a.session)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "csi.csv")
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    f = open(path, "a", buffering=1 << 16)
    if new:
        f.write("t_pc,t_dev_ms,rssi,iq_hex\n")
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    t_end = time.time() + a.duration if a.duration > 0 else None
    n, last_sync, last_note = 0, time.monotonic(), 0.0
    while not stop and (t_end is None or time.time() < t_end):
        port = a.port or find_port()
        if not port:
            if time.monotonic() - last_note > 60:
                print("CSI 보드를 찾지 못함, 대기 중", flush=True)
                last_note = time.monotonic()
            time.sleep(2)
            continue
        try:
            with serial.Serial(port, 921600, timeout=1) as s:
                print(f"CSI 보드 연결: {port}", flush=True)
                while not stop and (t_end is None or time.time() < t_end):
                    line = s.readline()
                    if not line:
                        continue
                    t = time.time()
                    line = line.decode("ascii", errors="ignore").strip()
                    if line.startswith("C,"):
                        parts = line.split(",")
                        if len(parts) == 4 and len(parts[3]) == 256:
                            f.write(f"{t:.3f},{parts[1]},{parts[2]},{parts[3]}\n")
                            n += 1
                    elif line.startswith("#"):
                        print(f"{time.strftime('%H:%M:%S')} {line}", flush=True)
                    if time.monotonic() - last_sync > 2:
                        f.flush()
                        os.fsync(f.fileno())
                        last_sync = time.monotonic()
        except (serial.SerialException, OSError) as ex:
            print(f"CSI 보드 연결 끊김: {type(ex).__name__}, 재연결 시도", flush=True)
            time.sleep(2)
    f.flush()
    os.fsync(f.fileno())
    f.close()
    print(f"CSI 기록 종료: {n}행 -> {path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
