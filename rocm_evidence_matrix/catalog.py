"""Machine-readable Contract v2 catalog index."""

from pathlib import Path

from .v2 import V2_ARTIFACTS as ARTIFACTS
from .v2 import V2_REQUIRED_ARTIFACT_IDS as REQUIRED_ARTIFACT_IDS
from .v2 import build_v2_catalog, write_v2_catalog


def build_catalog(root: str | Path = "."):
    return build_v2_catalog(root)


def write_catalog(root: str | Path = ".", output: str | Path = "data/catalog.json"):
    return write_v2_catalog(root, output)


__all__ = [
    "ARTIFACTS",
    "REQUIRED_ARTIFACT_IDS",
    "build_catalog",
    "write_catalog",
]
