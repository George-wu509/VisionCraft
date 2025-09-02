# vision_craft/__init__.py

# This makes the main class importable directly from the package
from .vision_craft import VisionCraft

# Define the package version.
# This is read dynamically from the package metadata if installed.
try:
    from importlib.metadata import version, PackageNotFoundError
    try:
        __version__ = version("vision-craft")
    except PackageNotFoundError:
        # The package is not installed, so we don't know the version
        __version__ = "0.0.0-dev"
except ImportError:
    # Python < 3.8
    __version__ = "0.0.0-dev"