import random as rand

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "requires_cuda: requires multiple GPU devices")


@pytest.fixture
def random():
    rand.seed(42)
    try:
        import numpy

        numpy.random.seed(42)
    except ImportError:
        pass


def pytest_runtest_setup(item):
    requires_gpus_marker = item.get_closest_marker("requires_cuda")
    if requires_gpus_marker:
        try:
            import torch

            if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
                pytest.skip("Requires at least one CUDA device.")
        except Exception:
            pytest.skip("PyTorch is not installed.")
