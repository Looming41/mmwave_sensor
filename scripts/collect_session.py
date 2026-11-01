"""
mmWave 대시보드 값 + PPG 기준 센서 + (선택) 페이스 호흡 메트로놈을 같은 시계로 동시 기록한다.
저장: data/own/<세션ID>/{mmwave.csv, ppg.csv, pace.csv, meta.json}
  - mmwave.csv : 대시보드 API(localhost:5050)를 0.5초마다 읽어 행마다 디스크 동기화
  - ppg.csv    : PPG 보드 시리얼 "ms,value" (--ppg-port 지정 시, 최대 1초마다 디스크 동기화)
  - pace.csv   : 메트로놈 박자 시각 (--pace-bpm 지정 시). 박자마다 한 번 소리를 내고, 한 박자 = 호흡 한 번.
사람 대상 측정이므로 --consent-ref(동의서 번호)와 --subject(익명 ID)를 반드시 입력해야 시작한다.

사용법 예: python3 scripts/collect_session.py --session S01_lying_pace12 --subject A01 --consent-ref SELF \
          --posture lying --pace-bpm 12 --duration 300 --ppg-port /dev/ttyUSB0
"""
import argparse
import csv
import io
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from datetime import datetime

ROOT = os.path.join(os.path.dirname(__file__), "..")


def sync_file(f):
    f.flush()
    os.fsync(f.fileno())


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_row(writer, f, row, durable=True):
    writer.writerow(row)
    if durable:
        sync_file(f)
    else:
        f.flush()


def beep_wav(path, freq=880, dur=0.12, rate=22050):
    n = int(rate * dur)
    with wave.open(path, "w") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        import math
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate))) for i in range(n)))


def poll_mmwave(url, f, stop, is_new=True):
    wr = csv.writer(f)
    if is_new:
        write_row(wr, f, ["t_pc", "heart_rate", "breath_rate", "distance_cm", "presence", "updated_at", "band_hr"])
    while not stop.is_set():
        t = time.time()
        try:
            d = json.load(urllib.request.urlopen(url, timeout=2))
            row = [f"{t:.3f}", d.get("heart_rate"), d.get("breath_rate"), d.get("distance_cm"),
                   d.get("presence"), d.get("updated_at"), d.get("band_hr")]
        except Exception as ex:
            row = [f"{t:.3f}", "", "", "", "", f"ERR {type(ex).__name__}", ""]
        write_row(wr, f, row)
        stop.wait(0.5)


def read_ppg(port, f, stop, is_new=True):
    import serial
    wr = csv.writer(f)
    if is_new:
        write_row(wr, f, ["t_pc", "dev_ms", "value"])
    ser = serial.Serial(port, 115200, timeout=1)
    last_sync = time.monotonic()
    while not stop.is_set():
        line = ser.readline().decode("ascii", errors="ignore").strip()
        t = time.time()
        if "," in line:
            a, _, b = line.partition(",")
            if a.isdigit() and b.isdigit():
                sync = time.monotonic() - last_sync >= 1
                write_row(wr, f, [f"{t:.3f}", a, b], durable=sync)
                if sync:
                    last_sync = time.monotonic()


def metronome(bpm, f, stop, is_new=True):
    wr = csv.writer(f)
    if is_new:
        write_row(wr, f, ["t_pc", "beat"])
    wav = os.path.join(tempfile.gettempdir(), "pace_beep.wav")
    beep_wav(wav)
    period = 60.0 / bpm
    nxt, k = time.time() + 3, 0
    while not stop.is_set():
        if stop.wait(max(0, nxt - time.time())):
            break
        write_row(wr, f, [f"{time.time():.3f}", k])
        try:
            subprocess.Popen(["aplay", "-q", wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            print("\a", end="", flush=True)
        k += 1
        nxt += period


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--subject", required=True, help="익명 ID (이름 금지)")
    ap.add_argument("--consent-ref", required=True, help="동의서 번호/식별자")
    ap.add_argument("--posture", choices=["lying", "sitting", "other"], required=True)
    ap.add_argument("--pace-bpm", type=float)
    ap.add_argument("--duration", type=int, default=0, help="기록 시간(초). 0 이하면 수동 종료 시까지 무제한")
    ap.add_argument("--append", action="store_true", help="기존 세션 디렉토리에 이어쓰기")
    ap.add_argument("--ppg-port")
    ap.add_argument("--api", default="http://localhost:5050/api/status")
    ap.add_argument("--manual-hr", help="맥박을 직접 센 값(회/분), 쉼표로 구분. 예: 72,74 (측정 시작 전/후 각 1회 권장)")
    ap.add_argument("--distance-note", default="", help="센서-가슴 거리/각도 메모")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    out = os.path.join(ROOT, "data", "own", args.session)
    if os.path.exists(out) and not args.append:
        raise SystemExit(f"이미 있는 세션입니다: {out} (덮어쓰지 않음, --append 지정 시 이어쓰기 가능)")
    os.makedirs(out, exist_ok=True)

    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path) and args.append:
        try:
            meta = json.load(open(meta_path, "r"))
        except Exception:
            meta = {}
        meta["resume_pc"] = time.time()
        meta["resume_iso"] = datetime.now().isoformat(timespec="seconds")
    else:
        meta = {k: v for k, v in vars(args).items()}
        meta["start_pc"] = time.time()
        meta["start_iso"] = datetime.now().isoformat(timespec="seconds")
    fd, temporary_meta = tempfile.mkstemp(dir=out, prefix=".meta-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as meta_file:
            json.dump(meta, meta_file, ensure_ascii=False, indent=2)
            meta_file.write("\n")
            sync_file(meta_file)
        os.replace(temporary_meta, meta_path)
        sync_directory(out)
    except BaseException:
        try:
            os.unlink(temporary_meta)
        except FileNotFoundError:
            pass
        raise

    stop = threading.Event()
    files, threads = [], []
    worker_errors = []

    def start(fn, name, arg):
        p = os.path.join(out, name)
        is_new = not os.path.exists(p) or os.path.getsize(p) == 0
        existed = os.path.exists(p)
        f = open(p, "a" if args.append else "w", newline="", buffering=1)
        if not existed:
            sync_directory(out)
        files.append(f)

        def run():
            try:
                fn(arg, f, stop, is_new)
            except Exception as ex:
                worker_errors.append((name, ex))
                print(f"기록 실패 ({name}): {type(ex).__name__}: {ex}", file=sys.stderr, flush=True)
                stop.set()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        threads.append(t)

    start(poll_mmwave, "mmwave.csv", args.api)
    if args.ppg_port:
        start(read_ppg, "ppg.csv", args.ppg_port)
    if args.pace_bpm:
        start(metronome, "pace.csv", args.pace_bpm)

    dur_desc = "수동 종료 시까지 무제한" if args.duration <= 0 else f"{args.duration}초"
    print(f"기록 시작: {out} ({dur_desc}). 가만히 있고 {'박자에 맞춰 숨 쉬세요' if args.pace_bpm else '편하게 숨 쉬세요'}.", flush=True)

    # SIGTERM 수신 시 KeyboardInterrupt 발생시켜 안전하게 파일 플러시 및 종료
    def handle_sigterm(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, handle_sigterm)
    except Exception:
        pass

    try:
        s = 0
        while args.duration <= 0 or s < args.duration:
            if stop.wait(1):
                if worker_errors:
                    name, ex = worker_errors[0]
                    raise RuntimeError(f"{name} 기록 실패") from ex
                break
            s += 1
            if s % 30 == 0:
                msg = f"  {s}초 (무제한 기록 중...)" if args.duration <= 0 else f"  {s}/{args.duration}초"
                print(msg, flush=True)
    except KeyboardInterrupt:
        print("중단(디스크 동기화 완료된 기록은 저장됨)", flush=True)
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=3)
        for f in files:
            try:
                sync_file(f)
            finally:
                f.close()
    print("완료", flush=True)


if __name__ == "__main__":
    main()
