#!/usr/bin/env python3
"""Print the latest saved sensor sample from a session CSV."""
import csv
import glob
import io
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "own")


def latest_session():
    sessions = sorted(
        glob.glob(os.path.join(ROOT, "*", "mmwave.csv")),
        key=os.path.getmtime,
    )
    return os.path.dirname(sessions[-1]) if sessions else None


class CsvTail:
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.pending = b""
        self.header = None
        self.rows = 0
        self.errors = 0
        self.first_timestamp = None
        self.latest = None

    def poll(self):
        size = os.path.getsize(self.path)
        if size < self.offset:
            self.offset = 0
            self.pending = b""
            self.header = None
            self.rows = 0
            self.errors = 0
            self.first_timestamp = None
            self.latest = None

        with open(self.path, "rb") as stream:
            stream.seek(self.offset)
            chunk = stream.read()
            self.offset += len(chunk)

        lines = (self.pending + chunk).replace(b"\0", b"").splitlines(keepends=True)
        self.pending = b""
        if lines and not lines[-1].endswith((b"\n", b"\r")):
            self.pending = lines.pop()

        for line in lines:
            if not line.strip():
                continue
            row = next(csv.reader(io.StringIO(line.decode("utf-8", errors="replace"))))
            if self.header is None:
                self.header = row
                continue
            if len(row) != len(self.header):
                continue
            sample = dict(zip(self.header, row))
            self.rows += 1
            if sample.get("updated_at", "").startswith("ERR"):
                self.errors += 1
            if self.first_timestamp is None:
                try:
                    self.first_timestamp = float(sample["t_pc"])
                except (ValueError, KeyError):
                    pass
            self.latest = sample
        return self.latest


def display_value(sample, key, precision=0):
    value = sample.get(key, "")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "--"
    if precision:
        return f"{number:.{precision}f}"
    return f"{number:.0f}"


def main():
    session_dir = (
        os.path.join(ROOT, sys.argv[1]) if len(sys.argv) > 1 else latest_session()
    )
    if not session_dir:
        raise SystemExit("세션을 찾지 못함")

    path = os.path.join(session_dir, "mmwave.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"측정 CSV를 찾지 못함: {path}")

    tail = CsvTail(path)
    print(f"세션: {os.path.basename(session_dir)}")
    print("저장된 최신 측정값 (Ctrl+C는 화면만 종료하며 측정은 계속됩니다)")
    print("시간(KST)   심박(bpm) 호흡(/분) 거리(cm) 재실  저장행  오류행 상태")
    try:
        while True:
            sample = tail.poll()
            if sample is None:
                print("CSV 헤더/측정값 대기 중...", flush=True)
            else:
                try:
                    timestamp = float(sample["t_pc"])
                    age = max(0, time.time() - timestamp)
                    local_time = time.strftime("%H:%M:%S", time.localtime(timestamp))
                except (ValueError, KeyError):
                    age = float("inf")
                    local_time = "시간오류"

                status = []
                if age > 10:
                    status.append(f"데이터정지 {age:.0f}s")
                if sample.get("updated_at", "").startswith("ERR"):
                    status.append(sample["updated_at"])
                elif age <= 10:
                    status.append("기록중")

                print(
                    f"{local_time}  "
                    f"{display_value(sample, 'heart_rate'):>8} "
                    f"{display_value(sample, 'breath_rate'):>8} "
                    f"{display_value(sample, 'distance_cm', 1):>8} "
                    f"{sample.get('presence') or '--':>4} "
                    f"{tail.rows:>6} {tail.errors:>6} "
                    f"{', '.join(status) or '--'}",
                    flush=True,
                )
            time.sleep(5)
    except KeyboardInterrupt:
        print("\n화면 감시만 종료했습니다. 측정 서비스는 계속 실행 중입니다.", flush=True)


if __name__ == "__main__":
    main()
