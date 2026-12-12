"""Restore published catalog data from a verified bundle."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from rocm_evidence_matrix.bundle import verify_bundle
from rocm_evidence_matrix.persistence import atomic_write_json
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


_LEGACY_SEED_RENAMES = {
    "data/extension-history.json": "data/extension-version-history.json",
    "data/extensions/history.json": "data/extensions/artifact-history.json",
    "data/observations/source-manifest.json": "data/observations/source-responses.json",
}
_LEGACY_SEED_SKIPS = frozenset({
    "data/therock/snapshots/stable.json",
    "data/therock/snapshots/nightly.json",
    "data/therock/snapshots/staging.json",
    "data/therock/snapshots/stable-archive.json",
    "data/therock/snapshots/nightly-archive.json",
})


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
            if not name.startswith("data/") or name in _LEGACY_SEED_SKIPS:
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
