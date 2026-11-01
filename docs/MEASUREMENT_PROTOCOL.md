# mmWave 측정 프로토콜 (초안)

> 사람 대상 측정이다. 데이터 수집 전에 학교 연구윤리 심의(SRC/IRB)와 지도교사 승인, 참여자(미성년이면 보호자) 서면 동의를 받는다.
> ISEF 규정(사람 참여 연구)은 공식 문서로 직접 확인할 것. 이 문서는 규정을 대신하지 않는다.

## 목적
저가 60GHz mmWave 센서(MR60BHA2)의 심박·호흡 측정 값이 참고 기준과 얼마나 일치하는지 검증한다. 의료 진단이 아니다.

## 기준값 (정답이 아니라 '참고 기준'임을 결과에 명시)
| 항목 | 기준 | 한계 |
|---|---|---|
| 심박 | PPG 센서(4,800원대 교육용), 손가락 고정 | 의료기기 아님, 움직임에 취약. 가능하면 사전에 사람이 직접 맥박을 세어 PPG를 먼저 점검 |
| 호흡 | 메트로놈 페이스 호흡 (9/12/15/18/21회/분) | 정해진 속도로 숨 쉬는 인공 조건. 자연 호흡 아님 |

## 준비물
- mmWave 센서 + 대시보드(`python3 webapp/app.py`, localhost:5050)
- PPG 센서 + 보드(`firmware/ppg_stream/ppg_stream.ino` 업로드, ESP32/XIAO는 3.3V)
- 스피커(메트로놈 소리), 동의서, 기록지

## 세션 설계 (참가자 1명당 약 40분)
1. 센서 설치 기록: 센서-가슴 거리(cm), 각도, 침대/의자, 방 조건. `--distance-note`에 적는다.
2. 누워서(lying) 자연 호흡 5분
3. 누워서 페이스 호흡 9, 12, 15, 18, 21회/분 각 3분 (순서는 무작위, 사이 휴식 1분)
4. 앉아서(sitting) 자연 호흡 5분
5. 모든 세션 시작/종료 시각, 움직임 이벤트(기침, 뒤척임)를 기록지에 메모

명령 예:
```
python3 scripts/collect_session.py --session A01_lying_nat --subject A01 --consent-ref C-001 \
    --posture lying --duration 300 --ppg-port /dev/ttyUSB0 --distance-note "센서 가슴 위 60cm, 정면"
python3 scripts/collect_session.py --session A01_lying_pace12 --subject A01 --consent-ref C-001 \
    --posture lying --pace-bpm 12 --duration 180 --ppg-port /dev/ttyUSB0
python3 scripts/analyze_session.py data/own/A01_lying_nat data/own/A01_lying_pace12
```

## 분석·보고 원칙
- MAE, 편향, Bland-Altman 일치한계를 함께 보고한다. 센서가 값을 못 낸 구간(0)의 비율도 보고한다.
- 참가자 수가 적으면 일반화를 주장하지 않는다. 한계(거리, 자세, 움직임, 여러 사람)를 명시한다.
- 개인 식별 정보는 저장하지 않는다. 이름 대신 익명 ID, 동의서는 별도 보관.

## 해야 할 일 (체크리스트)
- [ ] 학교/지도교사 확인, 연구윤리 심의 신청
- [ ] 동의서 양식 준비 (목적, 절차, 위험 없음/최소, 철회 가능, 데이터 익명 처리)
- [ ] PPG 보드 준비 및 사전 점검 (맥박 직접 세기와 비교)
- [ ] 예비 측정(본인) 후 프로토콜 수정
