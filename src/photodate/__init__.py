"""photodate: estimating the year a historical photograph was taken."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("photodate")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0+local"

__all__ = ["__version__"]
