import pandas as pd
import pytest

from edge import config
from edge.generate_training_data import generate
from edge.irrigation_controller import IrrigationController, decide
from edge.soil_classifier import SoilClassifier, train


@pytest.fixture(scope="module")
def classifier(tmp_path_factory):
    """Train on freshly generated data in a temp folder, so tests never touch real files."""
    tmp = tmp_path_factory.mktemp("soil")
    data = tmp / "train.csv"
    generate(2000, seed=7).to_csv(data, index=False)
    model = tmp / "soil_knn.joblib"
    train(data_path=data, model_path=model, metrics_path=None, verbose=False)
    return SoilClassifier(model)


def test_extremes(classifier):
    assert classifier.predict(5, 28) == "dry"
    assert classifier.predict(98, 28) == "wet"


def test_missing_temperature_uses_reference(classifier):
    assert classifier.predict(90, None) == "wet"


def test_field_log_matches(classifier):
    df = pd.read_csv(config.FIELD_SAMPLES)
    preds = [classifier.predict(m, None) for m in df.soil_moisture]
    matches = sum(p == s for p, s in zip(preds, df.status))
    assert matches >= 9, f"only {matches}/10 field readings match: {preds}"


@pytest.mark.parametrize("status,raining,expected", [
    ("dry", False, True), ("little dry", False, True), ("little wet", False, True),
    ("wet", False, False), ("dry", True, False), ("wet", True, False),
])
def test_decide(status, raining, expected):
    assert decide(status, raining) is expected


def test_handle_reading_publishes_on_change(classifier, tmp_path):
    sent = []
    ctl = IrrigationController(classifier, publish=lambda t, p: sent.append((t, p)),
                               log_path=tmp_path / "log.csv")
    assert ctl.handle_reading({"zone": "zone1", "soil": 10, "temp": 30, "rain": 0})["pump"] == "ON"
    ctl.handle_reading({"zone": "zone1", "soil": 12, "temp": 30, "rain": 0})      # no change
    assert ctl.handle_reading({"zone": "zone1", "soil": 95, "temp": 30, "rain": 0})["pump"] == "OFF"
    assert ctl.handle_reading({"zone": "zone2", "soil": 10, "temp": 30, "rain": 1})["pump"] == "OFF"
    assert sent == [("farm/zone1/pump", "ON"), ("farm/zone1/pump", "OFF"), ("farm/zone2/pump", "OFF")]
    log = pd.read_csv(tmp_path / "log.csv")
    assert len(log) == 4 and list(log.pump) == ["ON", "ON", "OFF", "OFF"]
