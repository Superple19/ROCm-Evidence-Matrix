"""Stable repository paths for active and archived evidence."""

from pathlib import Path


THEROCK_SNAPSHOTS = "data/therock/snapshots"
THEROCK_STATUS = "data/therock/status.json"
EXTENSION_VERSION_HISTORY = "data/extension-version-history.json"
EXTENSION_CATALOG = "data/extensions/catalog.json"
EXTENSION_ARTIFACT_HISTORY = "data/extensions/artifact-history.json"
EXTENSION_SNAPSHOTS = "data/extensions/snapshots"
SOURCE_RESPONSES = "data/observations/source-responses.json"


FALLBACK_PATHS = {
    THEROCK_SNAPSHOTS: ("data/snapshots",),
    THEROCK_STATUS: ("data/status/therock.json",),
    EXTENSION_VERSION_HISTORY: ("data/extension-history.json",),
    EXTENSION_ARTIFACT_HISTORY: ("data/extensions/history.json",),
    SOURCE_RESPONSES: ("data/observations/source-manifest.json",),
}


def first_existing(root, preferred, *fallbacks):
    root = Path(root)
    candidates = (preferred, *fallbacks, *FALLBACK_PATHS.get(preferred, ()))
    for relative in candidates:
        path = root / relative
        if path.exists():
            return path
    return root / preferred
