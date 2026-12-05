"""Shared settings for the Raspberry Pi edge services."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Paths
TRAINING_DATA = ROOT / "data" / "soil_training_data.csv"
FIELD_SAMPLES = ROOT / "data" / "field_samples_dec2023.csv"
SOIL_MODEL = ROOT / "models" / "soil_knn.joblib"
SOIL_METRICS = ROOT / "results" / "soil_classifier_metrics.json"
IRRIGATION_LOG = ROOT / "results" / "irrigation_log.csv"

# Soil status classes, driest first
SOIL_CLASSES = ["dry", "little dry", "little wet", "wet"]

# Base moisture boundaries (%) at the reference temperature. Hotter air dries soil
# faster, so the boundaries move up by TEMP_SHIFT per degree above REFERENCE_TEMP.
MOISTURE_BOUNDARIES = (35.0, 55.0, 70.0)
REFERENCE_TEMP = 28.0
TEMP_SHIFT = 0.4

# MQTT
MQTT_HOST = "localhost"
MQTT_PORT = 1883
SENSOR_TOPIC = "farm/+/sensors"          # published by the LoRa gateway
PUMP_TOPIC = "farm/{zone}/pump"           # payload "ON" / "OFF"
