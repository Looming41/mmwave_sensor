#!/bin/bash
# 부팅 시 실행(cron @reboot): 밤샘 기록 중 전원이 갑자기 끊겨 재부팅된 경우에만 나머지 시간을 이어서 기록한다.
# 조건(모두 만족해야 함): ① data/own/.armed 표시 존재 ② 예정 종료 시각 10분 이상 전 ③ 직전 부팅이 비정상 종료(정상 poweroff/reboot 기록 없음)
# 사용법: bash scripts/resume_night.sh [--dry-run]   (--dry-run은 판단만 출력하고 실행하지 않음)
cd "$HOME/mmwave-elderly-care" || exit 1
ARM=data/own/.armed
LOG=monitor/resume.log
DRY=0; [ "$1" = "--dry-run" ] && DRY=1
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

[ -f "$ARM" ] || { say "대기 표시 없음 -> 재개 안 함"; exit 0; }
read -r SESSION END SEG < <(python3 - <<'PY'
import json; d=json.load(open("data/own/.armed")); print(d["session"], int(d["end_epoch"]), int(d.get("segments",0)))
PY
)
NOW=$(date +%s)
REMAIN=$((END-NOW))
if [ "$REMAIN" -lt 600 ]; then say "예정 종료($(date -d @$END '+%H:%M')) 임박/경과 -> 재개 안 함"; rm -f "$ARM"; exit 0; fi

# 직전 부팅이 정상 종료였는지 (정상이면 사용자가 직접 끈 것으로 보고 재개하지 않음)
if journalctl -b "${PREV_BOOT:--1}" --no-pager 2>/dev/null | tail -80 | grep -qE "Reached target (poweroff|reboot|halt|final)\.target|Reached target (System Power Off|System Reboot)"; then
  say "직전 종료가 정상 종료 -> 재개 안 함(대기 표시 해제)"; [ $DRY -eq 1 ] || rm -f "$ARM"; exit 0
fi
say "비정상 종료 후 부팅 감지: 세션 $SESSION, 남은 시간 $((REMAIN/60))분 -> 이어서 기록"
[ $DRY -eq 1 ] && { say "(dry-run: 여기서 종료)"; exit 0; }

SEG=$((SEG+1)); NEW="${SESSION%_r*}_r${SEG}"
sleep 40   # 센서/네트워크/GUI 안정화 대기
if ! curl -s -m 4 -o /dev/null localhost:5050/api/status; then
  nohup setsid python3 -u webapp/app.py >> monitor/webapp.log 2>&1 < /dev/null &
  sleep 25
fi
nohup setsid systemd-inhibit --what=sleep:idle --why="mmWave 밤샘 기록(재개)" python3 -u scripts/collect_session.py \
  --session "$NEW" --subject M01 --consent-ref SELF --posture lying --duration "$REMAIN" \
  --distance-note "전원 끊김 후 자동 재개 (원 세션 $SESSION)" --notes "자동 재개 구간 $SEG" \
  > "monitor/${NEW}_collect.log" 2>&1 < /dev/null &
sleep 3
nohup setsid monitor/watchdog_dashboard.sh > /dev/null 2>&1 < /dev/null &
python3 - "$SEG" <<'PY'
import json, sys
d=json.load(open("data/own/.armed")); d["segments"]=int(sys.argv[1]); json.dump(d, open("data/own/.armed","w"))
PY
say "재개 시작: $NEW (남은 $((REMAIN/60))분)"
