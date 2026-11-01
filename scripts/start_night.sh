#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
STATE="$ROOT/monitor/night_session.json"
UNIT="mmwave-night.service"
API="http://127.0.0.1:5050/api/status"
DASHBOARD_URL="http://127.0.0.1:5050/"

if systemctl --user is-active --quiet "$UNIT"; then
    echo "이미 밤샘 측정 서비스가 실행 중입니다." >&2
    exit 1
fi
if [[ -e "$STATE" ]]; then
    echo "미종료 측정 상태가 있습니다: $STATE" >&2
    echo "기존 상태와 데이터를 확인한 뒤 scripts/stop_night.sh로 정리하세요." >&2
    exit 1
fi

SESSION="${1:-}"
if [[ -z "$SESSION" ]]; then
    N=1
    while [[ -e "$ROOT/data/own/M01_night$N" ]]; do
        N=$((N + 1))
    done
    SESSION="M01_night$N"
fi
if [[ ! "$SESSION" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]]; then
    echo "세션 이름은 영문자/숫자로 시작하고 영문자, 숫자, _, -만 사용할 수 있습니다." >&2
    exit 2
fi
if [[ -e "$ROOT/data/own/$SESSION" ]]; then
    echo "이미 존재하는 세션은 덮어쓰지 않습니다: data/own/$SESSION" >&2
    exit 1
fi

if ! curl --fail --silent --show-error --max-time 3 "$API" >/dev/null 2>&1; then
    echo "대시보드를 시작합니다."
    nohup setsid python3 -u webapp/app.py >> monitor/webapp.log 2>&1 </dev/null &
fi

echo "센서 점검 중 (20초). 심박·호흡 값이 실제로 들어오는지 확인합니다."
python3 - "$API" <<'PY'
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

url = sys.argv[1]
samples = []
errors = []
for _ in range(20):
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            samples.append(json.load(response))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        errors.append(type(exc).__name__)
    time.sleep(1)

connected = sum(bool(x.get("connected")) for x in samples)
present = sum(bool(x.get("presence")) for x in samples)
hr = [float(x.get("heart_rate") or 0) for x in samples]
br = [float(x.get("breath_rate") or 0) for x in samples]
dist = [float(x["distance_cm"]) for x in samples if x.get("distance_cm") is not None]
print(
    f"응답 {len(samples)}/20 | 연결 {connected}/20 | 재실 {present}/20 | "
    f"심박 유효 {sum(x > 0 for x in hr)}/20 | 호흡 유효 {sum(x > 0 for x in br)}/20"
)
if dist:
    print(f"거리 {min(dist):.1f}~{max(dist):.1f}cm")
if errors:
    print(f"API 오류: {', '.join(errors)}")
if len(samples) < 18 or connected < 18 or present < 16:
    raise SystemExit("센서 연결/재실 점검 실패. 센서와 대시보드를 확인한 뒤 다시 실행하세요.")
if sum(x > 0 for x in hr) < 10 or sum(x > 0 for x in br) < 10:
    raise SystemExit("심박 또는 호흡 값이 충분히 유효하지 않습니다. 위치를 확인하고 다시 점검하세요.")
if not dist or not 40 <= statistics.median(dist) <= 100:
    raise SystemExit("센서 거리가 유효하지 않거나 40~100cm 범위를 벗어났습니다. 위치를 조정하세요.")
PY

if ! systemctl --user is-enabled --quiet "$UNIT"; then
    echo "서비스가 설치/활성화되어 있지 않습니다. 먼저 실행하세요: bash scripts/install_night_service.sh" >&2
    exit 1
fi

mkdir -p monitor
python3 - "$STATE" "$SESSION" <<'PY'
import json
import os
import sys
import tempfile
from datetime import datetime

path, session = sys.argv[1:]
payload = {
    "session": session,
    "subject": "M01",
    "consent_ref": "SELF",
    "posture": "lying",
    "duration": 0,
    "distance_note": "센서 고정, 가슴 정면 약 60cm",
    "notes": "재부팅/수집기 종료 시 서비스가 이어 기록",
    "armed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
}
fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".night-session-")
try:
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
except BaseException:
    try:
        os.unlink(temporary)
    except FileNotFoundError:
        pass
    raise
PY

echo "측정 서비스 시작: $SESSION"
if ! systemctl --user start "$UNIT"; then
    rm -f "$STATE"
    echo "측정 서비스 시작 실패. journalctl --user -u $UNIT 에서 원인을 확인하세요." >&2
    exit 1
fi
sleep 5
if ! systemctl --user is-active --quiet "$UNIT"; then
    rm -f "$STATE"
    echo "서비스가 실행되지 않았습니다. 상태: systemctl --user status $UNIT" >&2
    exit 1
fi

CSV="$ROOT/data/own/$SESSION/mmwave.csv"
for _ in {1..10}; do
    if [[ -s "$CSV" ]] && tail -n 1 "$CSV" | grep -qE '^[0-9]'; then
        break
    fi
    sleep 1
done
if [[ ! -s "$CSV" ]] || ! tail -n 1 "$CSV" | grep -qE '^[0-9]'; then
    rm -f "$STATE"
    systemctl --user stop "$UNIT"
    echo "CSV에 센서 행이 기록되지 않았습니다. 서비스를 중지했습니다." >&2
    exit 1
fi

echo "서비스 실행 중: $SESSION"
if command -v xdg-open >/dev/null 2>&1 && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    if ! xdg-open "$DASHBOARD_URL" >/dev/null 2>&1 </dev/null; then
        echo "브라우저 자동 열기를 시작하지 못했습니다. 직접 열어 주세요: $DASHBOARD_URL" >&2
    else
        echo "대시보드를 브라우저에서 엽니다: $DASHBOARD_URL"
    fi
else
    echo "대시보드 주소: $DASHBOARD_URL"
fi
echo "정상 종료: bash scripts/stop_night.sh"
echo "서비스 로그: journalctl --user -fu $UNIT"
echo "아래 터미널에 최근 센서 값이 5초마다 표시됩니다. Ctrl+C는 화면만 닫습니다."
python3 scripts/watch_session.py "$SESSION"
