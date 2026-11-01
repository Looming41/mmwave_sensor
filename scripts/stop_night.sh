#!/bin/bash
# 밤샘 기록을 직접 끝낼 때: 자동 재개 서비스를 멈추고 세션 상태를 지운 뒤 남은 기록/감시 프로세스를 종료한다.
cd "$HOME/mmwave-elderly-care" || exit 1
rm -f data/own/.armed
SESSION=$(python3 -c "import json;print(json.load(open('monitor/night_session.json'))['session'])" 2>/dev/null)
rm -f monitor/night_session.json
systemctl --user stop mmwave-night.service 2>/dev/null
pkill -f "^/usr/bin/python3 -u scripts/collect_session.py" 2>/dev/null
pkill -f "^/usr/bin/python3 -u scripts/csi_logger.py" 2>/dev/null
pkill -f "^bash monitor/watchdog_dashboard.sh" 2>/dev/null
echo "기록 종료${SESSION:+: $SESSION}, 자동 재개 해제됨 (대시보드는 켜 둠)"
