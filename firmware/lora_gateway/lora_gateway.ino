/*
  LoRa <-> MQTT gateway - TTGO LoRa32 (ESP32 + SX1276/78, 433 MHz)

  Uplink:   LoRa JSON from a sensor node  -> MQTT  farm/<zone>/sensors
  Downlink: MQTT farm/<zone>/pump "ON|OFF" -> LoRa "CMD,<zone>,ON|OFF"

  Libraries: LoRa by Sandeep Mistry, PubSubClient, ArduinoJson 6/7
  Fill in WIFI_SSID, WIFI_PASSWORD and MQTT_HOST before flashing.
*/
#include <WiFi.h>
#include <SPI.h>
#include <LoRa.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>

const char *WIFI_SSID     = "YOUR_WIFI_SSID";
const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char *MQTT_HOST     = "192.168.1.50";   // Raspberry Pi running Mosquitto
const int   MQTT_PORT     = 1883;

// TTGO LoRa32 pins
#define LORA_SCK   5
#define LORA_MISO  19
#define LORA_MOSI  27
#define LORA_SS    18
#define LORA_RST   14
#define LORA_DIO0  26

#define LORA_FREQUENCY  433E6
#define LORA_SF         12
#define LORA_TX_POWER   20
#define LORA_PREAMBLE   8

WiFiClient wifi;
PubSubClient mqtt(wifi);

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print('.');
  }
  Serial.print(F("\nWi-Fi connected, IP "));
  Serial.println(WiFi.localIP());
}

void onMqttMessage(char *topic, byte *payload, unsigned int length) {
  // topic: farm/<zone>/pump
  String t(topic);
  int a = t.indexOf('/');
  int b = t.indexOf('/', a + 1);
  if (a < 0 || b < 0) return;
  String zone = t.substring(a + 1, b);

  String action;
  for (unsigned int i = 0; i < length; i++) action += (char)payload[i];
  action.trim();
  action.toUpperCase();
  if (action != "ON" && action != "OFF") return;

  String cmd = "CMD," + zone + "," + action;
  LoRa.beginPacket();
  LoRa.print(cmd);
  LoRa.endPacket();
  LoRa.receive();
  Serial.print(F("LoRa TX "));
  Serial.println(cmd);
}

void connectMqtt() {
  while (!mqtt.connected()) {
    String id = "lora-gw-" + String((uint32_t)ESP.getEfuseMac(), HEX);
    if (mqtt.connect(id.c_str())) {
      mqtt.subscribe("farm/+/pump");
      Serial.println(F("MQTT connected"));
    } else {
      Serial.print(F("MQTT failed, rc="));
      Serial.println(mqtt.state());
      delay(2000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  connectWifi();
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMqttMessage);

  SPI.begin(LORA_SCK, LORA_MISO, LORA_MOSI, LORA_SS);
  LoRa.setPins(LORA_SS, LORA_RST, LORA_DIO0);
  if (!LoRa.begin(LORA_FREQUENCY)) {
    Serial.println(F("LoRa init failed"));
    while (true) {}
  }
  LoRa.setSpreadingFactor(LORA_SF);
  LoRa.setTxPower(LORA_TX_POWER);
  LoRa.setPreambleLength(LORA_PREAMBLE);
  LoRa.enableCrc();
  LoRa.receive();
  Serial.println(F("Gateway ready"));
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) connectWifi();
  if (!mqtt.connected()) connectMqtt();
  mqtt.loop();

  int size = LoRa.parsePacket();
  if (!size) return;

  String packet;
  while (LoRa.available()) packet += (char)LoRa.read();

  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, packet)) {
    Serial.println(F("Bad packet, skipped"));
    return;
  }
  doc["rssi"] = LoRa.packetRssi();
  doc["snr"] = LoRa.packetSnr();

  const char *zone = doc["zone"] | "unknown";
  String topic = String("farm/") + zone + "/sensors";
  char out[256];
  serializeJson(doc, out);
  mqtt.publish(topic.c_str(), out);
  Serial.print(topic);
  Serial.print(' ');
  Serial.println(out);
}
