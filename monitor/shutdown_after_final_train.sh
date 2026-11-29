#!/bin/bash
LOG="$(dirname "$0")/shutdown_watch.log"
echo "$(date) 감시 시작 (train_sleep_from_cache.py --epochs 15 종료 대기)" >> "$LOG"
while pgrep -f train_sleep_from_cache.py > /dev/null; do
  sleep 20
done
echo "$(date) 프로세스 종료 감지. 30초 후 시스템 종료." >> "$LOG"
sleep 30
systemctl poweroff
