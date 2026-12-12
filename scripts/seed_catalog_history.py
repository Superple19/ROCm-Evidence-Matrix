"""Restore published catalog data from a verified bundle."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from rocm_evidence_matrix.bundle import verify_bundle
from rocm_evidence_matrix.persistence import atomic_write_json
from rocm_evidence_matrix.provenance import canonical_sha256
from rocm_evidence_matrix.v2 import build_package_observations, migrate_stable_history_observations
from rocm_evidence_matrix.validation import validate_package_observations, validate_snapshot


# Verified before publication against the last tracked Contract v2 dataset:
# the seed contains all 1,357 Stable records and 5,027 (record ID, URL) pairs.
VERIFIED_BOOTSTRAP_SHA256 = "a1598b5c05d7b092b7652c988d8e89bee7f9042f681db8d1462a6dcfb6649233"


def read_contract(bundle: Path) -> int:
    with zipfile.ZipFile(bundle) as archive:
        if archive.namelist().count("manifest.json") != 1:
            raise ValueError("Expected one release manifest")
        value = json.loads(archive.read("manifest.json")).get("contract_version")
    if type(value) is not int or value not in {1, 2}:
        raise ValueError(f"Unsupported release contract: {value}")
    return value


def migrate_previous_release(seed: dict, previous: Path) -> dict:
    """Preserve the v1 Stable history and wheel URLs as historical observations."""

    with zipfile.ZipFile(previous) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Previous release contains duplicate members")
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("contract_version") != 1:
            raise ValueError("Expected a Contract v1 release to migrate")
        entries = {entry["path"]: entry["sha256"] for entry in manifest["artifacts"]}
        if len(entries) != len(manifest["artifacts"]):
            raise ValueError("Previous release declares duplicate artifacts")

        def read_verified(name):
            content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != entries.get(name):
                raise ValueError(f"Previous release artifact digest mismatch: {name}")
            return json.loads(content)

        seed = migrate_stable_history_observations(seed, read_verified("data/history.json"))
        snapshots = []
        for source_id, platform in (("stable", "windows"), ("stable-linux", "linux")):
            name = f"data/therock/snapshots/{source_id}.json"
            snapshot = read_verified(name)
            validate_snapshot(snapshot)
            source = snapshot["source"]
            if (source["id"], source["platform"], source["channel"], source["distribution_family"]) != (
                source_id, platform, "stable", "therock",
            ):
                raise ValueError(f"Unexpected Stable snapshot identity: {name}")
            source["id"] = f"{source_id}-v1-release"
            source["retention"] = "forever"
            snapshots.append(snapshot)

    archive_ids = {f"packages-{snapshot['source']['id']}" for snapshot in snapshots}
    if archive_ids & seed["sources"].keys():
        raise ValueError("Migration seed already contains a v1 release archive")
    historical = build_package_observations(None, snapshots, archive_ids, seed["generated_at"])
    for source in historical["sources"].values():
        source["collection_status"] = "not_collected"
    for record in historical["packages"]:
        record["id"] += ":v1-release"
        record.update(record_kind="historical", availability="unknown", is_latest=False)
        for artifact in record["artifacts"]:
            artifact["availability"] = "unknown"
    seed["sources"].update(historical["sources"])
    seed["packages"].extend(historical["packages"])
    validate_package_observations(seed)
    return seed


_LEGACY_WINDOWS_SOURCE_IDS = {
    "stable": "stable-windows",
    "nightly": "nightly-windows",
    "staging": "staging-windows",
    "stable-archive": "stable-archive-windows",
    "nightly-archive": "nightly-archive-windows",
}
_LEGACY_PACKAGE_SOURCE_IDS = {
    f"packages-{old}": f"packages-{new}" for old, new in _LEGACY_WINDOWS_SOURCE_IDS.items()
}
_LEGACY_SEED_RENAMES = {
    "data/extension-history.json": "data/extension-version-history.json",
    "data/extensions/history.json": "data/extensions/artifact-history.json",
    "data/observations/source-manifest.json": "data/observations/source-responses.json",
}


def _migrate_seeded_v2_names(destination: Path) -> None:
    """Migrate legacy Windows source IDs in seeded v2 data so provenance stays valid."""

    snapshots_dir = destination / "data/therock/snapshots"
    migrated_snapshots: dict[str, tuple[str, str]] = {}
    for old_id, new_id in _LEGACY_WINDOWS_SOURCE_IDS.items():
        old_path = snapshots_dir / f"{old_id}.json"
        new_path = snapshots_dir / f"{new_id}.json"
        if not old_path.is_file():
            continue
        if new_path.is_file():
            old_path.unlink()
            continue
        snapshot = json.loads(old_path.read_text(encoding="utf-8"))
        source = snapshot.get("source")
        if isinstance(source, dict):
            if source.get("id") == old_id:
                source["id"] = new_id
            fallback = source.get("historical_fallback")
            if fallback in _LEGACY_WINDOWS_SOURCE_IDS:
                source["historical_fallback"] = _LEGACY_WINDOWS_SOURCE_IDS[fallback]
        atomic_write_json(snapshot, new_path)
        old_path.unlink()
        rel_path = f"data/therock/snapshots/{new_id}.json"
        migrated_snapshots[new_id] = (rel_path, canonical_sha256(new_path.read_bytes()))

    status_path = destination / "data/therock/status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        changed = False
        for entry in status.get("results", ()):
            old_id = entry.get("source_id")
            if old_id in _LEGACY_WINDOWS_SOURCE_IDS:
                new_id = _LEGACY_WINDOWS_SOURCE_IDS[old_id]
                entry["source_id"] = new_id
                if new_id in migrated_snapshots:
                    entry["snapshot_path"], entry["snapshot_sha256"] = migrated_snapshots[new_id]
                elif entry.get("snapshot_path") == f"data/therock/snapshots/{old_id}.json":
                    entry["snapshot_path"] = f"data/therock/snapshots/{new_id}.json"
                changed = True
        if changed:
            atomic_write_json(status, status_path)

    obs_path = destination / "data/package-observations.json"
    if obs_path.is_file():
        obs = json.loads(obs_path.read_text(encoding="utf-8"))
        changed = False
        sources = obs.get("sources")
        if isinstance(sources, dict):
            new_sources = {}
            for key, value in sources.items():
                new_key = _LEGACY_PACKAGE_SOURCE_IDS.get(key, key)
                if new_key != key:
                    changed = True
                    value = dict(value)
                    if value.get("id") == key:
                        value["id"] = new_key
                    short_new = new_key.removeprefix("packages-")
                    if short_new in migrated_snapshots:
                        value["snapshot_path"], value["snapshot_sha256"] = migrated_snapshots[short_new]
                    elif value.get("snapshot_path") == f"data/therock/snapshots/{key.removeprefix('packages-')}.json":
                        value["snapshot_path"] = f"data/therock/snapshots/{short_new}.json"
                new_sources[new_key] = value
            if changed:
                obs["sources"] = {k: new_sources[k] for k in sorted(new_sources)}
        for rec in obs.get("packages", ()):
            old_sid = rec.get("source_id")
            if old_sid in _LEGACY_PACKAGE_SOURCE_IDS:
                rec["source_id"] = _LEGACY_PACKAGE_SOURCE_IDS[old_sid]
                changed = True
        if changed:
            atomic_write_json(obs, obs_path)

    vh_path = destination / "data/version-history.json"
    if vh_path.is_file():
        vh = json.loads(vh_path.read_text(encoding="utf-8"))
        changed = False
        sources = vh.get("sources")
        if isinstance(sources, dict):
            new_sources = {}
            for key, value in sources.items():
                new_key = _LEGACY_PACKAGE_SOURCE_IDS.get(key, key)
                if new_key != key:
                    changed = True
                    value = dict(value)
                    if value.get("id") == key:
                        value["id"] = new_key
                new_sources[new_key] = value
            if changed:
                vh["sources"] = {k: new_sources[k] for k in sorted(new_sources)}
        for rel in vh.get("releases", ()):
            sids = rel.get("source_ids")
            if isinstance(sids, list) and any(sid in _LEGACY_PACKAGE_SOURCE_IDS for sid in sids):
                rel["source_ids"] = sorted({_LEGACY_PACKAGE_SOURCE_IDS.get(sid, sid) for sid in sids})
                changed = True
        if changed:
            atomic_write_json(vh, vh_path)

    matrix_path = destination / "data/matrix.json"
    if matrix_path.is_file():
        matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
        changed = False
        sources = matrix.get("sources")
        if isinstance(sources, dict):
            new_sources = {}
            for key, value in sources.items():
                new_key = _LEGACY_PACKAGE_SOURCE_IDS.get(key, key)
                if new_key != key:
                    changed = True
                    value = dict(value)
                    if value.get("id") == key.removeprefix("packages-"):
                        value["id"] = new_key.removeprefix("packages-")
                new_sources[new_key] = value
            if changed:
                matrix["sources"] = {k: new_sources[k] for k in sorted(new_sources)}
        for target in matrix.get("targets", ()):
            for plat in (target.get("platforms") or {}).values():
                for ch in (plat.get("package_channels") or {}).values():
                    old_sid = ch.get("source_id")
                    if old_sid in _LEGACY_PACKAGE_SOURCE_IDS:
                        ch["source_id"] = _LEGACY_PACKAGE_SOURCE_IDS[old_sid]
                        changed = True
        if changed:
            atomic_write_json(matrix, matrix_path)


def seed_history(
    bundle: Path, destination: Path, *, bootstrap: bool = False, previous_v1: Path | None = None,
) -> None:
    if previous_v1 is not None and not bootstrap:
        raise ValueError("Migrating a previous release requires a verified bootstrap seed")
    if bootstrap and hashlib.sha256(bundle.read_bytes()).hexdigest() != VERIFIED_BOOTSTRAP_SHA256:
        raise ValueError("Bootstrap ZIP does not match the verified Stable-history seed")
    manifest = verify_bundle(bundle)
    destination = destination.resolve()
    seed = None
    with zipfile.ZipFile(bundle) as archive:
        if previous_v1 is not None:
            seed = migrate_previous_release(json.loads(archive.read("data/package-observations.json")), previous_v1)
        for entry in manifest["artifacts"]:
            name = entry["path"]
            if not name.startswith("data/"):
                continue
            dest_name = _LEGACY_SEED_RENAMES.get(name, name)
            target = destination / dest_name
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f"Migration target escapes its destination: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    if seed is not None:
        atomic_write_json(seed, destination / "data/package-observations.json")
    _migrate_seeded_v2_names(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--previous-v1", type=Path)
    parser.add_argument("--print-contract", action="store_true")
    args = parser.parse_args()
    if args.print_contract:
        print(read_contract(args.bundle))
        return
    seed_history(args.bundle, Path.cwd(), bootstrap=args.bootstrap, previous_v1=args.previous_v1)
    print(f"Seeded data/ from {args.bundle}")


if __name__ == "__main__":
    main()
