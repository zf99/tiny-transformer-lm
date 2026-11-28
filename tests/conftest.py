import pytest

from tinylm.data import load_corpus


@pytest.fixture(scope="session")
def corpus():
    """Tiny Shakespeare, downloaded to data/input.txt on first use."""
    return load_corpus()
