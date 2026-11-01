#!/usr/bin/env python3
"""Keep an armed overnight mmWave session recording across process restarts."""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "monitor" / "night_session.json"
API = "http://127.0.0.1:5050/api/status"
stopping = False


def log(message):
    print(f"[night-supervisor] {time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def request_status():
    with urllib.request.urlopen(API, timeout=3) as response:
        return json.load(response)


def wait_for_sensor(dashboard=None):
    next_dashboard_attempt = 0.0
    last_message = 0.0
    while not stopping and STATE.exists():
        if dashboard is not None and dashboard.poll() is not None:
            dashboard = None
        try:
            status = request_status()
            if status.get("connected"):
                return dashboard
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if dashboard is None and time.monotonic() >= next_dashboard_attempt:
                log(f"대시보드 응답 없음, 시작 시도: {type(exc).__name__}")
                log_path = ROOT / "monitor" / "webapp.log"
                with log_path.open("a", encoding="utf-8") as output:
                    dashboard = subprocess.Popen(
                        [sys.executable, "-u", "webapp/app.py"],
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                next_dashboard_attempt = time.monotonic() + 30
        now = time.monotonic()
        if now - last_message >= 30:
            log("mmWave 센서 연결을 기다리는 중")
            last_message = now
        time.sleep(2)
    return dashboard


def stop_process(process, timeout=15):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def repair_csv_tail(path):
    if not path.exists():
        return
    with path.open("r+b") as stream:
        end = stream.seek(0, os.SEEK_END)
        cursor = end
        last_byte = b""
        while cursor:
            size = min(4096, cursor)
            cursor -= size
            stream.seek(cursor)
            block = stream.read(size)
            trimmed = block.rstrip(b"\0")
            if trimmed:
                repaired_end = cursor + len(trimmed)
                if repaired_end != end:
                    stream.truncate(repaired_end)
                    log(f"CSV 끝의 {end - repaired_end}개 NUL 바이트를 제거")
                stream.seek(repaired_end - 1)
                last_byte = stream.read(1)
                end = repaired_end
                break
        else:
            if end:
                stream.truncate(0)
                log("NUL 바이트만 남은 CSV를 비움")
            return

        if last_byte == b"\n":
            return

        cursor = end
        while cursor:
            size = min(4096, cursor)
            cursor -= size
            stream.seek(cursor)
            block = stream.read(size)
            newline = block.rfind(b"\n")
            if newline >= 0:
                repaired_end = cursor + newline + 1
                stream.truncate(repaired_end)
                log(f"불완전한 CSV 마지막 행 {end - repaired_end}바이트를 제거")
                return
        stream.truncate(0)
        log("완전한 행이 없는 CSV를 비움")


def main():
    global stopping
    signal.signal(signal.SIGTERM, lambda *_: _request_stop())
    signal.signal(signal.SIGINT, lambda *_: _request_stop())

    if not STATE.exists():
        log("활성 세션 설정이 없어 종료합니다")
        return 0

    try:
        config = json.loads(STATE.read_text(encoding="utf-8"))
        session = config["session"]
        if not isinstance(session, str) or not session or Path(session).name != session:
            raise ValueError("잘못된 session 값")
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        log(f"세션 설정을 읽을 수 없습니다: {exc}")
        return 1

    output_dir = ROOT / "data" / "own" / session
    csv_path = output_dir / "mmwave.csv"
    dashboard = None
    log(f"세션 {session} 복구/감시 시작")

    try:
        while not stopping and STATE.exists():
            dashboard = wait_for_sensor(dashboard)
            if stopping or not STATE.exists():
                break

            command = [
                sys.executable, "-u", "scripts/collect_session.py",
                "--session", session,
                "--subject", config.get("subject", "M01"),
                "--consent-ref", config.get("consent_ref", "SELF"),
                "--posture", config.get("posture", "lying"),
                "--duration", str(config.get("duration", 0)),
                "--distance-note", config.get("distance_note", ""),
                "--notes", config.get("notes", ""),
            ]
            if csv_path.exists():
                repair_csv_tail(csv_path)
                command.append("--append")

            log("수집기를 시작합니다" + (" (기존 파일에 이어쓰기)" if "--append" in command else ""))
            collector = subprocess.Popen(command, cwd=ROOT)
            watchdog = subprocess.Popen(
                ["bash", "monitor/watchdog_dashboard.sh"],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                while not stopping and STATE.exists() and collector.poll() is None:
                    time.sleep(1)
            finally:
                stop_process(collector)
                stop_process(watchdog, timeout=3)

            if not stopping and STATE.exists():
                log(f"수집기가 종료됨 (code={collector.returncode}); 5초 후 재시작")
                time.sleep(5)
    finally:
        if dashboard is not None:
            stop_process(dashboard)

    log("측정 서비스가 종료되었습니다")
    return 0


def _request_stop():
    global stopping
    stopping = True


if __name__ == "__main__":
    raise SystemExit(main())
