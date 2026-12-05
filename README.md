# IoT Precision Irrigation & Leaf Disease Prediction

This is a rebuild of a smart-farming prototype that won 1st place at the AIU Anveshan International Research Convention 2023-24. Sensors in the field decide when to water the crop, and a camera model checks okra leaves for disease.

![System architecture](docs/irrigation_architecture.jpg)

## What I did

- Wrote Arduino code for a sensor node (soil moisture, temperature, humidity, rain, air quality) that sends readings over LoRa.
- Wrote an ESP32 gateway that passes the readings to a Raspberry Pi over MQTT.
- Trained a KNN model on the Pi that decides whether to switch the pump on.
- Trained three image models to spot leaf disease (healthy, insect damage, yellow vein mosaic) and exported them to TensorFlow Lite so they can run on the Pi.

## Results

- The original prototype reached 97.31% validation accuracy with its MMNet model and 97.61% with KNN for soil status. The original code was lost, so this repo is a rebuild.
- In the rebuild, MobileNetV2 reached 92.7% accuracy on 151 held-out test photos. It found every case of yellow vein mosaic.
- My small CNN trained from scratch reached 88.7% after I fixed its BatchNorm settings, with 16 times fewer parameters than MobileNetV2.
- The KNN irrigation model agreed with all 10 readings from a real field log.

## Tools

Arduino (C++), ESP32, LoRa, MQTT, Raspberry Pi, Python, scikit-learn, TensorFlow / TFLite

## How to run

```
pip install -r requirements.txt
python -m edge.generate_training_data
python -m edge.soil_classifier
python -m pytest
```

The leaf-disease models were trained on Google Colab with `notebooks/train_on_colab.ipynb`. The images come from the public Okra Leaf Bangladesh dataset on Mendeley Data (CC BY 4.0) and are not included in the repo.

## Notes

- The soil model in this rebuild was trained on simulated readings, because the original training data was lost.
- The rebuild uses a different image set from the prototype, so its accuracy can't be compared directly with the 97.31%.
