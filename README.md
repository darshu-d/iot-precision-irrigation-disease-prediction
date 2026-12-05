# IoT Precision Irrigation & Leaf Disease Prediction

A low-cost smart-farming system. Field sensors send soil, weather and air readings over **LoRa** to a **Raspberry Pi**. A **KNN** model decides when to switch the irrigation pump on, and a lightweight **CNN** spots okra leaf disease from camera images.

🏆 **1st Place, AIU-Anveshan International Research Convention 2023-24** (₹75,000 award). This repository is a clean rebuild of that prototype's code.

![System architecture](docs/irrigation_architecture.jpg)

## How it works

1. **Sensor node** ([`firmware/sensor_node`](firmware/sensor_node/sensor_node.ino), Arduino UNO) reads soil moisture, temperature and humidity (DHT11), rain and air quality (MQ135). Every 30 s it sends a JSON packet over LoRa and listens for pump commands, which switch a relay.
2. **LoRa gateway** ([`firmware/lora_gateway`](firmware/lora_gateway/lora_gateway.ino), TTGO ESP32) publishes each packet to MQTT `farm/<zone>/sensors`. It turns MQTT `farm/<zone>/pump` messages back into the LoRa command `CMD,<zone>,ON|OFF`.
3. **Irrigation controller** ([`edge/irrigation_controller.py`](edge/irrigation_controller.py), Raspberry Pi) classifies each reading as **dry / little dry / little wet / wet** with KNN, using soil moisture and temperature. It **irrigates unless the soil is wet or it is raining**, sends a command only when the pump state changes, and logs every decision.
4. **Leaf disease detection** ([`disease/`](disease/)) classifies okra leaf photos as healthy, insect damage or yellow vein mosaic, and prints treatment advice. Models are exported to TFLite so they can run on the Pi.

![Classification workflow](docs/classification_workflow.png)

### LoRa settings

| Setting | Value |
|---|---|
| Frequency | 433 MHz |
| Spreading factor | SF12 (longest range) |
| TX power | 20 dBm |
| Preamble | 8 symbols |
| CRC | on |
| Uplink format | JSON `{"zone","id","soil","air","rain","temp","hum","pump"}` |
| Downlink format | `CMD,<zone>,ON` / `CMD,<zone>,OFF` |

## Results

### Original prototype (2023-24)

These are the results reported for the competition prototype, whose original code and model files were lost.

| Task | Model | Accuracy |
|---|---|---:|
| Soil status | **KNN** | **97.61%** |
| Soil status | Random Forest | 91.9% |
| Soil status | Decision Tree | 90.95% |
| Leaf disease (1,248 okra images) | **MMNet (lightweight CNN)** | **97.31% val** (99.72% train) |
| Leaf disease | NASNetMobile | 87.10% |
| Leaf disease | MobileNetV2 | 82.80% |

CPU inference per image: MMNet 90-150 ms, MobileNetV2 140-165 ms, NASNetMobile 310-327 ms.

Real field log from December 2023 (soil moisture %): 92, 89, 85, 79, 76, 74, 70 → *wet*; 68 → *little wet*, irrigation started; then 92, 88 → *wet*.

### This code

**Soil classifier.** Trained on 2,000 simulated readings ([`edge/generate_training_data.py`](edge/generate_training_data.py), seed 7) because the original training log was lost. Evaluated on a held-out test split of 400 readings. Full metrics are in [`results/soil_classifier_metrics.json`](results/soil_classifier_metrics.json).

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| KNN (k = 5, scaled, chosen by 5-fold CV: 95.56%) | 94.00% | 0.927 |
| Random Forest | 95.25% | 0.940 |
| Decision Tree | 94.00% | 0.925 |

- On the **real December 2023 field log**, the KNN model matches **10 / 10** readings.
- In the **end-to-end MQTT test** (controller + 2 simulated zones × 25 readings), soil moisture stayed between 61% and 83%. The pump was switched on 12 times and was never on while it rained ([`results/e2e_simulation_log.csv`](results/e2e_simulation_log.csv)).
- The simulated data has deliberate noise near the class boundaries, so these accuracies are lower than the prototype's 97.61% and should not be compared one-to-one.

**Leaf disease models.** Trained on Google Colab (T4 GPU) on 1,002 photos from the public Okra Leaf Bangladesh dataset (242 healthy, 395 insect damage, 365 yellow vein mosaic).

`disease/train.py` makes a stratified 70 / 15 / 15 split: 701 train, 150 validation and 151 test photos. Every class is in every part and no photo is in two. It uses class weights for the uneven classes, and fine-tunes the top 30% of each ImageNet backbone at a learning rate of 1e-5. Validation is used only for early stopping. All scores are on the **151 held-out test photos** ([`results/disease/comparison.md`](results/disease/comparison.md)).

| Model | Test accuracy | Macro F1 | Params | CPU ms / image | TFLite size |
|---|---:|---:|---:|---:|---:|
| **MobileNetV2** (ImageNet, fine-tuned) | **92.72%** | **0.919** | 2.26 M | 148 | 2.5 MB |
| NASNetMobile (ImageNet, fine-tuned) | 92.05% | 0.912 | 4.27 M | 196 | 5.1 MB |
| Lightweight CNN (from scratch) | 39.74% | 0.190 | 0.14 M | 88 | 0.2 MB |

- **MobileNetV2 is the best model**, at 92.7% test accuracy, and is the one to deploy on the Pi. It is also faster and half the size of NASNetMobile.
- **Yellow vein mosaic is detected perfectly** (55 / 55 by both transfer models). This is the disease that matters most, because it spreads by whitefly and infected plants must be removed.
- Almost all mistakes are **healthy vs insect damage** (MobileNetV2: 5 healthy leaves called insect damage, 6 the other way). Small bite holes are easy to miss at 224 × 224 pixels.
- **The lightweight CNN did not converge in this run.** It predicted "insect damage" for every test photo. Its BatchNorm layers used the default slow moving average, and with only ~22 training steps per epoch they never settled. The code now uses a faster BatchNorm momentum and a gentler learning rate for models trained from scratch. **After the fix**, a 15-epoch CPU run on the same split reached **88.74% test accuracy** (macro F1 0.881, 53 / 55 yellow vein mosaic), and was still improving. That is only 4 points behind MobileNetV2 with 16× fewer parameters and a 0.2 MB TFLite file.
- This is a different image set and split from the prototype's 1,248 images, so these numbers are not directly comparable with the original MMNet's 97.31%.

## Project structure

```
├── firmware/
│   ├── sensor_node/sensor_node.ino     # Arduino UNO + SX1278 sensor node
│   └── lora_gateway/lora_gateway.ino   # TTGO ESP32 LoRa <-> MQTT gateway
├── edge/                               # runs on the Raspberry Pi
│   ├── config.py
│   ├── generate_training_data.py       # simulated labelled soil readings
│   ├── soil_classifier.py              # KNN vs Random Forest vs Decision Tree
│   ├── irrigation_controller.py        # MQTT subscriber -> pump commands + CSV log
│   └── simulate_sensors.py             # fake sensor nodes for testing without hardware
├── disease/
│   ├── models.py                       # lightweight CNN, MobileNetV2, NASNetMobile
│   ├── train.py                        # training, metrics, confusion matrices, TFLite export
│   └── predict.py                      # TFLite inference + advice
├── notebooks/train_on_colab.ipynb      # GPU training on Google Colab
├── data/                               # training data + real field log
├── models/soil_knn.joblib
├── results/                            # metrics and logs
├── tests/test_edge.py
└── docs/                               # architecture diagrams
```

## How to run

Windows PowerShell (on the Raspberry Pi use `python3` and `source .venv/bin/activate`):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. Soil classifier
.venv\Scripts\python.exe -m edge.generate_training_data
.venv\Scripts\python.exe -m edge.soil_classifier

# 2. Tests
.venv\Scripts\python.exe -m pytest

# 3. Controller + simulated sensors (needs an MQTT broker, e.g. Mosquitto on port 1883)
.venv\Scripts\python.exe -m edge.irrigation_controller
.venv\Scripts\python.exe -m edge.simulate_sensors --zones 2 --interval 2   # in a second terminal

# 4. Leaf disease prediction (after training)
.venv\Scripts\python.exe -m disease.predict path\to\leaf.jpg
```

**Hardware.** Flash the two `.ino` sketches with the Arduino IDE. You need these libraries: *LoRa* (Sandeep Mistry), *DHT sensor library*, *ArduinoJson* and *PubSubClient*. Set your Wi-Fi details and the Pi's IP address in `lora_gateway.ino`. Calibrate `SOIL_DRY_RAW` / `SOIL_WET_RAW` in `sensor_node.ino` by reading the sensor in air and in water.

## Leaf disease dataset and Colab training

1. Download **Okra Leaf Bangladesh** from Mendeley Data: <https://data.mendeley.com/datasets/ck7vkp23c7/1> (CC BY 4.0).
2. Rename its folders to `data/okra_leaves/healthy` (*Fresh*), `insect_damage` (*Insects_eaten_leaves*) and `yellow_vein_mosaic` (*Yellow_vein_mosaic_virus*). The images are not committed.
3. Zip `okra_leaves`, upload it to Google Drive and open [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) in Colab with a GPU runtime. Then run all cells.
4. Copy `results/disease/` back into this repo. Put the `.tflite` files in `models/disease/` on the Pi.

To train locally instead: `python -m disease.train` (add `--no-pretrained` to skip downloading ImageNet weights).

## Hardware cost

| Component | Cost (₹) |
|---|---:|
| Raspberry Pi 3 | 3,500 |
| Display | 1,000 |
| LoRa modules × 2 | 1,000 |
| ESP32-CAM | 800 |
| Arduino UNO | 500 |
| MQ135 air-quality sensor | 160 |
| DHT11 temperature/humidity | 100 |
| MQ6 gas sensor | 80 |
| Rain sensor | 60 |
| Soil moisture sensor | 60 |
| **Total** | **7,260** |

## References

- Selvam and Kavitha, "Automated Irrigation System Based on LoRa and ML", *IJSWCC*, 2019.
- Okra Leaf Bangladesh dataset, Mendeley Data, <https://data.mendeley.com/datasets/ck7vkp23c7/1>, licensed CC BY 4.0.

## Tools

Arduino (C++) · ESP32 · LoRa (SX1278) · MQTT (Mosquitto, paho-mqtt) · Raspberry Pi · Python · scikit-learn · TensorFlow / Keras · TFLite · pytest
