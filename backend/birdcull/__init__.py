"""BirdCull local AI culling engine."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("birdcull")
except PackageNotFoundError:
    __version__ = "0.5.0rc3"
