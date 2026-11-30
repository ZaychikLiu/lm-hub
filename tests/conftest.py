import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def single_threaded_cpu():
    """Tiny tensor tests should not pay large thread-pool launch costs."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def deterministic_torch_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        yield
