"""The tech-digest application: one import root (``app``) everywhere."""

# Configure the "app" logger once, on first import of the package; every module
# logs through its own child, ``logging.getLogger(__name__)``.
from app import logger as _logger  # noqa: F401
