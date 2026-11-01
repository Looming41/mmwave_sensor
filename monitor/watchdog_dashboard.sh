#!/bin/bash
# 밤샘 기록 동안 1분마다 대시보드 API를 확인하고, 응답이 없으면 대시보드를 다시 띄운다. 기록은 monitor/watchdog.log
cd "$HOME/mmwave-elderly-care" || exit 1
while ps -eo args | grep -Eq '(^|/)python3 -u scripts/collect_session.py([[:space:]]|$)'; do
  if ! curl -s -m 5 -o /dev/null localhost:5050/api/status; then
    echo "$(date) 대시보드 응답 없음 -> 재시작" >> monitor/watchdog.log
    nohup setsid python3 -u webapp/app.py >> monitor/webapp.log 2>&1 &
    sleep 20
  fi
  sleep 60
done
echo "$(date) 기록 프로세스 종료 -> 감시 종료" >> monitor/watchdog.log
