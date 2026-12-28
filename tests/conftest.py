"""Settings shared by all tests."""

import os
import tempfile

import pytest


@pytest.fixture(autouse=True, scope="session")
def own_solver_lock():
    """Keep tests from waiting for a run the user has going, and the other way round."""
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setitem(os.environ, "XDG_CACHE_HOME", folder)
        yield
