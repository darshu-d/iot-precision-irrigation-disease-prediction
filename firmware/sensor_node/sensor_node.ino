/*
  Field sensor node - Arduino UNO + SX1278 LoRa (433 MHz)

  Reads soil moisture, air quality, rain and temperature/humidity, sends one JSON
  packet over LoRa every SEND_INTERVAL_MS and switches the pump relay when the
  gateway sends "CMD,<zone>,ON" or "CMD,<zone>,OFF".

  Wiring
    Soil moisture (analog)  A0
    MQ135 air quality       A1
    Rain sensor (digital)   D4   (LOW = rain detected)
    DHT11                   D5
    Pump relay              D7   (HIGH = pump on)
    SX1278  NSS/RST/DIO0    D10 / D9 / D2   (SPI: D11 MOSI, D12 MISO, D13 SCK)

  Libraries: LoRa by Sandeep Mistry, DHT sensor library by Adafruit, ArduinoJson 6/7
*/
#include <SPI.h>
#include <LoRa.h>
#include <DHT.h>
#include <ArduinoJson.h>

#define ZONE_ID          "zone1"
#define SOIL_PIN         A0
#define MQ135_PIN        A1
#define RAIN_PIN         4
#define DHT_PIN          5
#define RELAY_PIN        7
#define LORA_SS          10
#define LORA_RST         9
#define LORA_DIO0        2

#define LORA_FREQUENCY   433E6
#define LORA_SF          12
#define LORA_TX_POWER    20
#define LORA_PREAMBLE    8

// Calibrate these two values for your soil sensor: raw reading in air and in water
#define SOIL_DRY_RAW     1023
#define SOIL_WET_RAW     300

const unsigned long SEND_INTERVAL_MS = 30000UL;

DHT dht(DHT_PIN, DHT11);
unsigned long lastSend = 0;
unsigned long packetId = 0;
bool pumpOn = false;

int readSoilPercent() {
  long sum = 0;
  for (int i = 0; i < 10; i++) {   // average out ADC noise
    sum += analogRead(SOIL_PIN);
    delay(5);
  }
  int raw = sum / 10;
  int pct = map(raw, SOIL_DRY_RAW, SOIL_WET_RAW, 0, 100);
  return constrain(pct, 0, 100);
}

void setPump(bool on) {
  pumpOn = on;
  digitalWrite(RELAY_PIN, on ? HIGH : LOW);
}

void sendReading() {
  float t = dht.readTemperature();
  float h = dht.readHumidity();

  StaticJsonDocument<192> doc;
  doc["zone"] = ZONE_ID;
  doc["id"] = packetId++;
  doc["soil"] = readSoilPercent();
  doc["air"] = analogRead(MQ135_PIN);
  doc["rain"] = digitalRead(RAIN_PIN) == LOW ? 1 : 0;
  if (!isnan(t)) doc["temp"] = round(t * 10) / 10.0;
  if (!isnan(h)) doc["hum"] = round(h * 10) / 10.0;
  doc["pump"] = pumpOn ? 1 : 0;

  char payload[192];
  size_t n = serializeJson(doc, payload);

  LoRa.beginPacket();
  LoRa.write((const uint8_t *)payload, n);
  LoRa.endPacket();
  LoRa.receive();                       // back to listening for commands

  Serial.print(F("TX "));
  Serial.println(payload);
}

void handleCommand(const String &msg) {
  // Expected: CMD,<zone>,ON|OFF
  if (!msg.startsWith("CMD,")) return;
  int c1 = msg.indexOf(',');
  int c2 = msg.indexOf(',', c1 + 1);
  if (c2 < 0) return;
  String zone = msg.substring(c1 + 1, c2);
  String action = msg.substring(c2 + 1);
  action.trim();
  if (zone != ZONE_ID) return;
  if (action == "ON") setPump(true);
  else if (action == "OFF") setPump(false);
  Serial.print(F("CMD pump="));
  Serial.println(pumpOn ? F("ON") : F("OFF"));
}

void setup() {
  Serial.begin(9600);
  pinMode(RAIN_PIN, INPUT);
  pinMode(RELAY_PIN, OUTPUT);
  setPump(false);
  dht.begin();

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
  Serial.println(F("Sensor node ready"));
}

void loop() {
  int size = LoRa.parsePacket();
  if (size) {
    String msg;
    while (LoRa.available()) msg += (char)LoRa.read();
    handleCommand(msg);
  }
  if (millis() - lastSend >= SEND_INTERVAL_MS || lastSend == 0) {
    lastSend = millis();
    sendReading();
  }
}
