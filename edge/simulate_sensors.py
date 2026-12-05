"""Simulate LoRa sensor nodes by publishing readings straight to MQTT.

Each zone's soil dries 1-4 % per step; while the controller has its pump ON the soil
gains 8-14 %. Use it to test the controller without hardware.

Usage:  python -m edge.simulate_sensors [--zones 2] [--interval 2] [--steps 30]
"""
import argparse
import json
import random
import time

from edge import config


def main() -> None:
    import paho.mqtt.client as mqtt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=config.MQTT_HOST)
    ap.add_argument("--port", type=int, default=config.MQTT_PORT)
    ap.add_argument("--zones", type=int, default=2)
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between readings")
    ap.add_argument("--steps", type=int, default=30, help="readings per zone (0 = forever)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    zones = {f"zone{i + 1}": {"soil": rng.uniform(60, 90), "pump": False} for i in range(args.zones)}

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sensor-simulator")

    def on_message(c, userdata, msg):
        zone = msg.topic.split("/")[1]
        if zone in zones:
            zones[zone]["pump"] = msg.payload.decode().strip().upper() == "ON"

    client.on_message = on_message
    client.connect(args.host, args.port)
    client.subscribe("farm/+/pump", qos=1)
    client.loop_start()

    step = 0
    try:
        while args.steps == 0 or step < args.steps:
            for zone, s in zones.items():
                s["soil"] -= rng.uniform(1, 4)
                if s["pump"]:
                    s["soil"] += rng.uniform(8, 14)
                s["soil"] = max(0.0, min(100.0, s["soil"]))
                reading = {"zone": zone, "id": step, "soil": round(s["soil"]),
                           "temp": round(rng.uniform(24, 36), 1), "hum": round(rng.uniform(40, 80), 1),
                           "rain": int(rng.random() < 0.05), "air": rng.randint(180, 420),
                           "pump": int(s["pump"])}
                client.publish(f"farm/{zone}/sensors", json.dumps(reading), qos=1)
                print("sent", reading)
            step += 1
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
