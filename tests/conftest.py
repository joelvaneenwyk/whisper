import random as rand

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "requires_cuda")


@pytest.fixture
def random():
    rand.seed(42)
    try:
        import numpy

        numpy.random.seed(42)
    except ImportError:
        pass
