"""TheRock snapshot bindings shared by collection, build, and publication."""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from .integration import build_compatibility_matrix
from .paths import THEROCK_SNAPSHOTS, THEROCK_STATUS
from .validation import validate_collection_status


def canonical_sha256(content: bytes) -> str:
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def status_provenance(status, snapshots, *, strict=False):
    """Classify (path, document, digest) snapshots against their last source result."""

    snapshots_by_id = {}
    for path, snapshot, digest in snapshots:
        source_id = snapshot["source"]["id"]
        if source_id in snapshots_by_id:
            raise ValueError(f"Duplicate package snapshot: {source_id}")
        snapshots_by_id[source_id] = (path, snapshot, digest)

    try:
        if not isinstance(status, dict) or not isinstance(status.get("results"), list):
            raise ValueError("TheRock collection status is required")
        validate_collection_status(status)
        if status["distribution_family"] != "therock":
            raise ValueError("Expected TheRock collection status")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        if strict:
            raise ValueError(f"Invalid TheRock collection status: {error}") from error
        return {}, {f"packages-{source_id}" for source_id in snapshots_by_id}

    entries = {entry["source_id"]: entry for entry in status["results"]}
    passed = {}
    failed = set()
    for source_id, (path, snapshot, digest) in snapshots_by_id.items():
        key = f"packages-{source_id}"
        entry = entries.get(source_id, {})
        if entry.get("status") == "failed":
            failed.add(key)
            continue
        run_id = snapshot.get("run_id")
        root_digest = snapshot.get("root_response_sha256")
        snapshot_path = entry.get("snapshot_path")
        if (
            entry.get("status") != "passed"
            or not isinstance(run_id, str) or not run_id or entry.get("run_id") != run_id
            or not isinstance(root_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", root_digest)
            or entry.get("root_response_sha256") != root_digest
            or entry.get("snapshot_sha256") != digest
            or entry.get("url") != snapshot["source"].get("url")
            or not isinstance(snapshot_path, str) or Path(snapshot_path).name != Path(path).name
        ):
            if strict:
                raise ValueError(f"TheRock status does not match package snapshot: {source_id}")
            failed.add(key)
            continue
        passed[key] = {
            "run_id": run_id,
            "snapshot_path": snapshot_path,
            "snapshot_sha256": digest,
            "root_response_sha256": root_digest,
        }

    for source_id, entry in entries.items():
        if source_id in snapshots_by_id or not (
            entry.get("snapshot_path") or str(entry.get("url", "")).endswith("/whl-next/")
        ):
            continue
        if strict and entry.get("status") == "passed":
            raise ValueError(f"TheRock status has no package snapshot: {source_id}")
        failed.add(f"packages-{source_id}")

    return passed, failed


def validate_publication(read, members):
    """Check the same evidence contract for on-disk and archived catalog members."""

    required = {
        THEROCK_STATUS: "collection_status:therock",
        "data/documentation.json": "documentation",
        "data/matrix.json": "compatibility_matrix",
        "data/package-observations.json": "package_observations",
    }
    for path, artifact_id in required.items():
        if members.get(path) != artifact_id:
            raise ValueError(f"Publication requires {artifact_id} at {path}")
    snapshots = []
    for name in sorted(members):
        path = PurePosixPath(name)
        if path.parent.as_posix() == THEROCK_SNAPSHOTS and path.suffix == ".json":
            if members[name] != f"package_snapshots:{path.stem}":
                raise ValueError(f"Invalid package snapshot artifact ID: {name}")
            content = read(name)
            snapshot = json.loads(content)
            if snapshot["source"].get("enabled", True):
                snapshots.append((name, snapshot, canonical_sha256(content)))
    passed, failed = status_provenance(json.loads(read(THEROCK_STATUS)), snapshots, strict=True)
    observations = json.loads(read("data/package-observations.json"))
    sources = observations.get("sources", {})
    for source_id, binding in passed.items():
        source = sources.get(source_id, {})
        if source.get("collection_status") != "passed" or any(
            source.get(key) != value for key, value in binding.items()
        ):
            raise ValueError(f"Package observations do not match TheRock status: {source_id}")
    for source_id, source in sources.items():
        if source.get("collection_status") == "passed" and source_id not in passed:
            raise ValueError(f"Package observations claim an unverified source: {source_id}")
        if source_id in failed and source.get("collection_status") != "failed":
            raise ValueError(f"Package observations do not record a failed source: {source_id}")
    live_artifacts = {
        (f"packages-{snapshot['source']['id']}", name, artifact["version"], artifact["filename"], artifact["url"]):
        artifact.get("sha256")
        for _, snapshot, _ in snapshots if f"packages-{snapshot['source']['id']}" in passed
        for name, artifacts in snapshot["packages"].items() for artifact in artifacts
    }
    for record in observations.get("packages", ()):
        source_id = record["source_id"]
        if source_id not in passed or record["record_kind"] == "historical":
            if record["availability"] != "unknown" or any(
                artifact["availability"] != "unknown" for artifact in record["artifacts"]
            ):
                raise ValueError(f"Package observations claim availability without current evidence: {record['id']}")
            continue
        any_available = False
        for artifact in record["artifacts"]:
            identity = (source_id, record["package_name"], record["version"], artifact["filename"], artifact["url"])
            if artifact["availability"] == "available":
                if identity not in live_artifacts:
                    raise ValueError(f"Available artifact is absent from the verified snapshot or duplicated: {identity}")
                sha256 = live_artifacts.pop(identity)
                if sha256 is not None and artifact.get("sha256") != sha256:
                    raise ValueError(f"Available artifact digest does not match the verified snapshot: {identity}")
                any_available = True
            elif artifact["availability"] != "unavailable":
                raise ValueError(f"Invalid artifact availability for a passed source: {identity}")
        if record["availability"] != ("available" if any_available else "unavailable"):
            raise ValueError(f"Package availability does not match its artifacts: {record['id']}")
    if live_artifacts:
        raise ValueError(f"Package observations omit {len(live_artifacts)} verified snapshot artifacts")

    documentation = json.loads(read("data/documentation.json"))
    matrix = json.loads(read("data/matrix.json"))
    verified = [snapshot for _, snapshot, _ in snapshots if f"packages-{snapshot['source']['id']}" in passed]
    if matrix != build_compatibility_matrix(documentation, verified):
        raise ValueError("Matrix does not match the verified TheRock snapshots; run rocm-matrix build")
