"""Root pytest configuration.

This conftest.py is loaded FIRST by pytest before any test collection.
It sets up:
- Mocks for unit tests that don't need database connections
- Testcontainers MySQL fixture for integration tests
- Auto-marking hook for integration fixtures
"""

import logging
import os
import sys

import pytest

import aeon

logger = logging.getLogger(__name__)

# Set default DataJoint connection env vars for testcontainers mode.
# Skipped when TEST_DB_PREFIX is set (external DB — credentials come from
# datajoint.json + .secrets/).
if not os.environ.get("TEST_DB_PREFIX"):
    if "DJ_HOST" not in os.environ:
        os.environ["DJ_HOST"] = "localhost"
    if "DJ_USER" not in os.environ:
        os.environ["DJ_USER"] = "root"
    if "DJ_PASS" not in os.environ:
        os.environ["DJ_PASS"] = "test_password"
    if "DJ_PORT" not in os.environ:
        os.environ["DJ_PORT"] = "3306"


def _make_mock_dj():
    from unittest.mock import MagicMock

    mock_dj = MagicMock()
    mock_dj.logger = MagicMock()
    mock_dj.config = MagicMock()
    mock_dj.config.database.database_prefix = ""
    mock_dj.VirtualModule = MagicMock()
    mock_dj.Schema = MagicMock()
    mock_dj.DataJointError = Exception
    # Codec must be a real class so subclasses (AeonStreamCodec, OnixStreamCodec)
    # can be instantiated without turning into MagicMock objects.
    mock_dj.Codec = type("Codec", (), {})
    return mock_dj


@pytest.fixture(autouse=True)
def mock_dj_for_unit(request):
    """Auto-mock datajoint for unit tests.

    This prevents DB connection attempts when importing
    aeon.dj_pipeline modules in unit tests. Integration tests
    will use the real DJ with testcontainers MySQL.
    """
    if not request.node.get_closest_marker("unit"):
        yield
        return

    import importlib

    import datajoint.codecs as _dj_codecs

    # Real DJ submodules required by XArrayNetCDFCodec and its base SchemaCodec
    _REAL_DJ_SUBMODULES = (
        "datajoint.errors",
        "datajoint.codecs",
        "datajoint.settings",
        "datajoint.storage",
        "datajoint.hash_registry",
        "datajoint.builtin_codecs",
        "datajoint.builtin_codecs.schema",
    )

    for name in _REAL_DJ_SUBMODULES:
        importlib.import_module(name)  # cache under its real dotted name before eviction

    # Save the current codec registry so that we can restore it after this fixture
    # run, then evict the codecs below so this run's forced reimport can
    # (re-)register them cleanly. Whatever left them registered before would
    # otherwise collide with the fresh class objects.
    codec_registry_snapshot = dict(_dj_codecs._codec_registry)
    for _codec_name in ("xarray", "pynapple"):
        _dj_codecs._codec_registry.pop(_codec_name, None)

    # Save and evict all datajoint + pipeline modules (except _REAL_DJ_SUBMODULES)
    # so the test gets a fresh import with the mock; not a cached real-DJ module from a prior
    # integration test in the same session.
    evict_prefixes = ("datajoint", "aeon.dj_pipeline")
    saved = {
        k: v
        for k, v in sys.modules.items()
        if any(k == p or k.startswith(p + ".") for p in evict_prefixes) and k not in _REAL_DJ_SUBMODULES
    }
    for k in saved:
        sys.modules.pop(k)
    # Also drop the stale `aeon.dj_pipeline` attribute to avoid submodules doing
    # `import aeon.dj_pipeline as _pipeline` binding it during the re-import.
    aeon.__dict__.pop("dj_pipeline", None)

    sys.modules["datajoint"] = _make_mock_dj()

    yield

    # Restore original modules (real DJ for integration tests that follow)
    for k in list(sys.modules):
        if any(k == p or k.startswith(p + ".") for p in evict_prefixes) and k not in _REAL_DJ_SUBMODULES:
            sys.modules.pop(k)
    sys.modules.update(saved)

    # Restore the codec registry to its original state
    _dj_codecs._codec_registry.clear()
    _dj_codecs._codec_registry.update(codec_registry_snapshot)

    # Clear (or restore) the `dj_pipeline` attribute on the `aeon` package so that
    # subsequent `import aeon.dj_pipeline as _pipeline` (IMPORT_FROM bytecode) reads
    # the correct module rather than the stale mock left on the parent package object.
    if "aeon.dj_pipeline" in saved:
        aeon.dj_pipeline = saved["aeon.dj_pipeline"]  # type: ignore[attr-defined]
    else:
        aeon.__dict__.pop("dj_pipeline", None)


def pytest_collection_modifyitems(items):
    """Auto-mark tests that use integration fixtures."""
    integration_fixtures = {"mysql_container", "pipeline_integration", "dj_config_integration"}
    for item in items:
        if integration_fixtures & set(item.fixturenames):
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session")
def mysql_container():
    """Provide a MySQL backend for integration tests.

    When TEST_DB_PREFIX is set in the environment, uses the pre-configured
    external DB (connection details from datajoint.json + .secrets/).
    Otherwise, auto-provisions a MySQL 8.0 container via testcontainers.
    """
    if os.environ.get("TEST_DB_PREFIX"):
        logger.info(f"Using external DB with prefix {os.environ['TEST_DB_PREFIX']}")
        yield None
        return

    try:
        from testcontainers.mysql import MySqlContainer

        container = MySqlContainer(
            image="mysql:8.0",
            username="root",
            password="test_password",
            dbname="test_db",
        )
        container.start()
    except Exception as e:
        pytest.exit(
            f"Could not start MySQL container: {e}\n\n"
            "If Docker is not available (e.g. on HPC), set TEST_DB_PREFIX to\n"
            "use an external database with your datajoint.json credentials:\n\n"
            "    export TEST_DB_PREFIX=u_<username>_golden_tests_\n"
            "    pytest -m integration tests/dj_pipeline/ -v\n",
            returncode=1,
        )

    # Update environment variables with container details
    host = container.get_container_host_ip()
    port = container.get_exposed_port(3306)
    os.environ["DJ_HOST"] = host
    os.environ["DJ_PORT"] = str(port)
    os.environ["DJ_USER"] = "root"
    os.environ["DJ_PASS"] = "test_password"

    logger.info(f"MySQL container started at {host}:{port}")

    yield container

    container.stop()
    logger.info("MySQL container stopped")
