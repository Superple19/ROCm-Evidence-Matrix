"""Restore published catalog data and verify the one-time Git history migration."""

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from rocm_evidence_matrix.bundle import verify_bundle


LAST_TRACKED_STABLE_DATA = (
    "68b23cfe130a4a404f5bb9e44f22991c980156e2:data/package-observations.json"
)


def stable_history(document):
    records = [record for record in document.get("packages", ()) if record["channel"] == "stable"]
    return (
        {record["id"] for record in records},
        {(record["id"], item["url"]) for record in records for item in record["artifacts"]},
    )


def seed_history(bundle: Path, destination: Path, *, baseline: dict | None = None) -> None:
    manifest = verify_bundle(bundle)
    destination = destination.resolve()
    with zipfile.ZipFile(bundle) as archive:
        if baseline is not None:
            seed = json.loads(archive.read("data/package-observations.json"))
            if any(
                not original <= migrated
                for original, migrated in zip(stable_history(baseline), stable_history(seed), strict=True)
            ):
                raise ValueError("Migration bundle omits Stable observations from the last tracked dataset")
        for entry in manifest["artifacts"]:
            name = entry["path"]
            if not name.startswith("data/"):
                continue
            target = destination / name
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f"Migration target escapes its destination: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    baseline = None
    if args.bootstrap:
        baseline = json.loads(subprocess.check_output(["git", "show", LAST_TRACKED_STABLE_DATA]))
    seed_history(args.bundle, Path.cwd(), baseline=baseline)
    print(f"Seeded data/ from {args.bundle}")


if __name__ == "__main__":
    main()
