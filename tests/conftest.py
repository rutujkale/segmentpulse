import pytest

from segmentpulse.config import load_config
from segmentpulse.features.snapshot import Store
from segmentpulse.simulate.generate import generate


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["data"]["customers"] = 1500
    c["data"]["weeks"] = 104
    c["features"]["text_backend"] = "tfidf"
    c["clustering"]["k"] = 5
    return c


@pytest.fixture(scope="session")
def data(cfg):
    return generate(cfg, seed=7, events="demo")


@pytest.fixture(scope="session")
def store(data):
    return Store(data["customers"], data["orders"], data["reviews"])
