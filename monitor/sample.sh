#!/bin/bash
CSV="$(dirname "$0")/progress.csv"
echo "timestamp,rss_mb,cpu_pct" > "$CSV"
while true; do
  PID=$(pgrep -f train_sleep_sequence_full | head -1)
  if [ -n "$PID" ]; then
    read -r rss cpu < <(ps -o rss=,%cpu= -p "$PID" 2>/dev/null)
    if [ -n "$rss" ]; then
      ts=$(date +%s)
      rss_mb=$((rss/1024))
      echo "$ts,$rss_mb,$cpu" >> "$CSV"
    fi
  fi
  sleep 5
done
