// PPG(맥파) 센서를 100Hz로 읽어 "경과ms,값" 한 줄씩 시리얼(115200)로 내보낸다.
// 센서: 아날로그 출력 심박센서(Pulse Sensor 계열). VCC 3.3V(ESP32/XIAO는 3.3V 필수), GND, 신호 -> PPG_PIN.
// 라이브러리 필요 없음. 보드에 맞게 PPG_PIN만 바꾼다.
//   Arduino UNO/Nano: A0 | XIAO ESP32C6: A0 (보드 정의에 따라 D0) | ESP32: 34 같은 ADC1 핀(ADC2는 WiFi와 충돌)
#ifndef PPG_PIN
#define PPG_PIN A0
#endif
const unsigned long PERIOD_US = 10000;  // 100Hz
unsigned long next_us;

void setup() {
  Serial.begin(115200);
  next_us = micros();
}

void loop() {
  unsigned long now = micros();
  if ((long)(now - next_us) >= 0) {
    next_us += PERIOD_US;
    Serial.print(millis());
    Serial.print(',');
    Serial.println(analogRead(PPG_PIN));
  }
}
