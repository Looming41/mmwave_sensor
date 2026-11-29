#!/bin/bash
# 잡음 증강 학습 종료 대기 -> 평가(재학습 모델 + 기존 모델, 같은 오차 풀) -> DONE 표시
# -> 보고를 위해 90분 대기 후 아직 켜져 있으면 종료(안전장치). 보고 후 종료는 Claude가 직접 수행.
cd "$HOME/mmwave-elderly-care" || exit 1
LOG=monitor/noiseaug_orchestrator.log
rm -f monitor/noiseaug_DONE monitor/noiseaug_DONE_FAIL
echo "$(date) 학습 종료 대기" >> "$LOG"
while ps -eo args | grep -q "^python3 -W ignore -u scripts/train_sleep_noiseaug.py"; do sleep 30; done
if ! grep -q "전체 완료" monitor/noiseaug_train.log; then
  echo "$(date) 학습이 정상 종료되지 않음" >> "$LOG"; touch monitor/noiseaug_DONE_FAIL; exit 1
fi
echo "$(date) 평가 시작" >> "$LOG"
python3 -W ignore -u scripts/sensor_noise_robustness.py --suffix _noiseaug --pool-split test --out noise_robustness_aug.json > monitor/noise_robustness_aug.log 2>&1
python3 -W ignore -u scripts/sensor_noise_robustness.py --pool-split test --out noise_robustness_clean_test.json > monitor/noise_robustness_clean_test.log 2>&1
if [ -s monitor/noise_robustness_aug.json ] && [ -s monitor/noise_robustness_clean_test.json ]; then
  echo "$(date) 정상 완료" > monitor/noiseaug_DONE
  echo "$(date) 보고 대기 90분 후 아직 켜져 있으면 종료" >> "$LOG"
  sleep 5400
  echo "$(date) 대기 시간 경과 -> 종료" >> "$LOG"
  systemctl poweroff
else
  echo "$(date) 평가 실패" > monitor/noiseaug_DONE_FAIL
  echo "$(date) 평가 실패 -> 종료하지 않음" >> "$LOG"
fi
