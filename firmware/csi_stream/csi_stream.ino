// WiFi CSI 수신기 (ESP32-S3). 공유기에 ping을 PING_MS 간격으로 보내고, 공유기에서 온 프레임의 CSI 진폭을 USB 시리얼로 보낸다.
// 출력: "C,<보드ms>,<rssi>,<LLTF 원본 128바이트 hex: 서브캐리어 64개 x (허수, 실수) int8>"  / 상태: "# ..."
// WiFi 정보는 소스에 넣지 않는다. 시리얼로 "WIFI\t<ssid>\t<password>\n" 을 한 번 보내면 보드 내부(NVS)에 저장 후 재시작.
// 보드 설정: esp32:esp32:esp32s3, USB CDC On Boot=Enabled, Flash 8MB
#include <WiFi.h>
#include <Preferences.h>
#include "esp_wifi.h"
#include "ping/ping_sock.h"

#define PING_MS 20  // 50Hz

struct CsiPkt {
  uint32_t t_ms;
  int8_t rssi;
  int8_t iq[128];
};

static QueueHandle_t q;
static uint8_t bssid[6];
static volatile uint32_t n_rx = 0, n_drop = 0;
Preferences prefs;

static void csi_cb(void *ctx, wifi_csi_info_t *info) {
  if (!info || !info->buf || memcmp(info->mac, bssid, 6) != 0) return;
  CsiPkt p;
  p.t_ms = millis();
  p.rssi = info->rx_ctrl.rssi;
  int n = info->len < 128 ? info->len : 128;
  memset(p.iq, 0, sizeof(p.iq));
  memcpy(p.iq, info->buf, n);
  if (xQueueSend(q, &p, 0) != pdTRUE) n_drop++;
  n_rx++;
}

static void start_ping(IPAddress gw) {
  esp_ping_config_t cfg = ESP_PING_DEFAULT_CONFIG();
  ip_addr_t target;
  IP_ADDR4(&target, gw[0], gw[1], gw[2], gw[3]);
  cfg.target_addr = target;
  cfg.count = ESP_PING_COUNT_INFINITE;
  cfg.interval_ms = PING_MS;
  cfg.timeout_ms = 1000;
  cfg.data_size = 1;
  esp_ping_callbacks_t cbs = {};
  esp_ping_handle_t h;
  esp_ping_new_session(&cfg, &cbs, &h);
  esp_ping_start(h);
}

static void read_command() {
  static String line;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      if (line.startsWith("WIFI\t")) {
        int a = line.indexOf('\t', 5);
        if (a > 5) {
          prefs.putString("ssid", line.substring(5, a));
          prefs.putString("pass", line.substring(a + 1));
          Serial.println("# saved, restarting");
          delay(200);
          ESP.restart();
        }
      }
      line = "";
    } else if (c != '\r' && line.length() < 200) {
      line += c;
    }
  }
}

void setup() {
  Serial.begin(921600);
  delay(1500);
  prefs.begin("csi", false);
  String ssid = prefs.getString("ssid", ""), pass = prefs.getString("pass", "");
  if (ssid.isEmpty()) {
    Serial.println("# no wifi config: send WIFI<TAB>ssid<TAB>password");
    while (true) {
      read_command();
      delay(50);
    }
  }
  q = xQueueCreate(256, sizeof(CsiPkt));
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid.c_str(), pass.c_str());
  Serial.printf("# connecting to %s\n", ssid.c_str());
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED) {
    read_command();
    delay(200);
    if (millis() - t0 > 30000) {
      Serial.println("# wifi connect timeout, restarting");
      ESP.restart();
    }
  }
  esp_wifi_set_ps(WIFI_PS_NONE);
  memcpy(bssid, WiFi.BSSID(), 6);
  wifi_csi_config_t cc = {};
  cc.lltf_en = true;
  cc.htltf_en = false;
  cc.stbc_htltf2_en = false;
  cc.ltf_merge_en = false;
  cc.channel_filter_en = false;
  cc.manu_scale = false;
  esp_wifi_set_csi_config(&cc);
  esp_wifi_set_csi_rx_cb(csi_cb, nullptr);
  esp_wifi_set_csi(true);
  Serial.printf("# connected ip=%s gw=%s ch=%d rssi=%d bssid=%02x:%02x:%02x:%02x:%02x:%02x\n",
                WiFi.localIP().toString().c_str(), WiFi.gatewayIP().toString().c_str(), WiFi.channel(), WiFi.RSSI(),
                bssid[0], bssid[1], bssid[2], bssid[3], bssid[4], bssid[5]);
  start_ping(WiFi.gatewayIP());
}

void loop() {
  static const char *hx = "0123456789abcdef";
  static char out[16 + 8 + 256 + 4];
  static uint32_t last_stat = 0, last_rx = 0;
  CsiPkt p;
  while (xQueueReceive(q, &p, pdMS_TO_TICKS(5)) == pdTRUE) {
    int n = snprintf(out, sizeof(out), "C,%lu,%d,", (unsigned long)p.t_ms, p.rssi);
    for (int k = 0; k < 128; k++) {
      uint8_t v = (uint8_t)p.iq[k];
      out[n++] = hx[v >> 4];
      out[n++] = hx[v & 15];
    }
    out[n++] = '\n';
    Serial.write((const uint8_t *)out, n);
  }
  if (millis() - last_stat > 10000) {
    last_stat = millis();
    Serial.printf("# rate=%.1f/s drop=%lu wifi=%d rssi=%d\n", (n_rx - last_rx) / 10.0, (unsigned long)n_drop,
                  WiFi.status() == WL_CONNECTED, WiFi.RSSI());
    last_rx = n_rx;
    if (WiFi.status() != WL_CONNECTED) ESP.restart();
  }
  read_command();
}
