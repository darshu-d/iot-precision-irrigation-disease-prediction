"""Irrigation controller for the Raspberry Pi.

Subscribes to farm/+/sensors (published by the LoRa gateway), classifies each reading
with the KNN soil model, and publishes ON/OFF to farm/<zone>/pump. Every decision is
appended to results/irrigation_log.csv.

Rule: irrigate unless the soil is already "wet" or it is raining.

Usage:  python -m edge.irrigation_controller [--host localhost] [--port 1883]
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from edge import config
from edge.soil_classifier import SoilClassifier

LOG_FIELDS = ["timestamp", "zone", "soil_moisture", "temperature", "humidity", "rain",
              "status", "pump"]


def decide(status: str, raining: bool) -> bool:
    """Return True to switch the pump on."""
    return not raining and status != "wet"


class IrrigationController:
    def __init__(self, classifier: SoilClassifier, publish=None,
                 log_path: Path | None = config.IRRIGATION_LOG):
        self.classifier = classifier
        self.publish = publish or (lambda topic, payload: None)
        self.log_path = Path(log_path) if log_path else None
        self.pump_state: dict[str, bool] = {}

    def handle_reading(self, reading: dict) -> dict:
        zone = str(reading.get("zone", "zone1"))
        moisture = float(reading["soil"])
        temp = reading.get("temp")
        raining = bool(int(reading.get("rain", 0)))

        status = self.classifier.predict(moisture, None if temp is None else float(temp))
        pump_on = decide(status, raining)

        # only send a command when the state changes, to keep LoRa airtime low
        if self.pump_state.get(zone) != pump_on:
            self.publish(config.PUMP_TOPIC.format(zone=zone), "ON" if pump_on else "OFF")
            self.pump_state[zone] = pump_on

        row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "zone": zone,
               "soil_moisture": moisture, "temperature": temp, "humidity": reading.get("hum"),
               "rain": int(raining), "status": status, "pump": "ON" if pump_on else "OFF"}
        self._log(row)
        return row

    def _log(self, row: dict) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with self.log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


def main() -> None:
    import paho.mqtt.client as mqtt

    ap = argparse.ArgumentParser(description="LoRa/MQTT irrigation controller")
    ap.add_argument("--host", default=config.MQTT_HOST)
    ap.add_argument("--port", type=int, default=config.MQTT_PORT)
    args = ap.parse_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="irrigation-controller")
    controller = IrrigationController(SoilClassifier(),
                                      publish=lambda t, p: client.publish(t, p, qos=1))

    def on_connect(c, userdata, flags, reason_code, properties):
        print(f"Connected to MQTT {args.host}:{args.port} ({reason_code})")
        c.subscribe(config.SENSOR_TOPIC, qos=1)

    def on_message(c, userdata, msg):
        try:
            row = controller.handle_reading(json.loads(msg.payload))
        except (ValueError, KeyError) as e:
            print(f"Skipped bad message on {msg.topic}: {e}")
            return
        print(f"{row['zone']}: moisture {row['soil_moisture']:.0f}%  temp {row['temperature']}  "
              f"rain {row['rain']}  -> {row['status']:<10} pump {row['pump']}")

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.host, args.port)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("Stopped")


if __name__ == "__main__":
    main()
