import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from rocm_evidence_matrix.catalog import write_catalog
from rocm_evidence_matrix.bundle import BundleError, build_bundle, verify_bundle
from rocm_evidence_matrix.collect import build_outputs, normalize_therock
from rocm_evidence_matrix.integration import build_compatibility_matrix
from rocm_evidence_matrix.check import run_check, validate_catalog, validate_json_schema
from rocm_evidence_matrix.extension_catalog import render_extension_catalog
from rocm_evidence_matrix.extensions import render_extension_history
from rocm_evidence_matrix.matrix_render import render_compatibility_matrix
from rocm_evidence_matrix.provenance import canonical_sha256
from rocm_evidence_matrix.render import render_snapshots
from rocm_evidence_matrix.v2 import (
    build_package_observations,
    build_v2_documentation,
    build_v2_matrix,
    build_v2_version_history,
)
from rocm_evidence_matrix.version_history import render_version_history


def _build_fixture_repo(root: Path, schemas_dir: Path) -> None:
    (root / "schemas").mkdir(parents=True)
    for schema in schemas_dir.glob("*.json"):
        (root / "schemas" / schema.name).write_bytes(schema.read_bytes())

    (root / "data" / "therock" / "snapshots").mkdir(parents=True)
    (root / "data" / "extensions").mkdir(parents=True)
    (root / "data" / "observations").mkdir(parents=True)
    (root / "docs" / "generated").mkdir(parents=True)

    snapshot = {
        "schema_version": 1,
        "run_id": "therock-2026-12-11T00:00:00Z",
        "root_response_sha256": "a" * 64,
        "last_observed_at": "2026-12-11T00:00:00Z",
        "source": {
            "id": "stable",
            "distribution_family": "therock",
            "channel": "stable",
            "platform": "windows",
            "retention": "forever",
            "url": "https://stable.repo.amd.com/rocm/whl-next/",
        },
        "gfx_targets": [
            {
                "gfx": "gfx1100",
                "device_packages": ["rocm-sdk-device-gfx1100", "amd-torch-device-gfx1100"],
                "all_device_packages_available": True,
            }
        ],
        "packages": {
            "rocm-sdk-device-gfx1100": [
                {
                    "artifact_kind": "wheel",
                    "filename": "rocm_sdk_device_gfx1100-10.2.0-py3-none-win_amd64.whl",
                    "version": "10.2.0",
                    "python_tag": "py3",
                    "abi_tag": "none",
                    "platform_tag": "win_amd64",
                    "python_tags": ["py3"],
                    "abi_tags": ["none"],
                    "platform_tags": ["win_amd64"],
                    "url": "https://stable.repo.amd.com/rocm/whl-next/rocm-sdk-device-gfx1100/rocm_sdk_device_gfx1100-10.2.0-py3-none-win_amd64.whl",
                }
            ],
            "amd-torch-device-gfx1100": [
                {
                    "artifact_kind": "wheel",
                    "filename": "amd_torch_device_gfx1100-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl",
                    "version": "2.15.0+rocm10.2.0",
                    "python_tag": "cp312",
                    "abi_tag": "cp312",
                    "platform_tag": "win_amd64",
                    "python_tags": ["cp312"],
                    "abi_tags": ["cp312"],
                    "platform_tags": ["win_amd64"],
                    "url": "https://stable.repo.amd.com/rocm/whl-next/amd-torch-device-gfx1100/amd_torch_device_gfx1100-2.15.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl",
                }
            ],
        },
    }
    snap_path = root / "data" / "therock" / "snapshots" / "stable.json"
    snap_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    doc = build_v2_documentation(
        {
            "last_observed_at": "2026-12-11T00:00:00Z",
            "sources": {},
            "products": [],
            "platforms": {
                "windows": {"release_support": [], "therock_status": []},
                "linux": {"release_support": [], "therock_status": []},
            },
            "framework_compatibility": [],
        }
    )
    (root / "data" / "documentation.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    provenance = {
        "run_id": snapshot["run_id"],
        "snapshot_path": snap_path.relative_to(root).as_posix(),
        "snapshot_sha256": canonical_sha256(snap_path.read_bytes()),
        "root_response_sha256": snapshot["root_response_sha256"],
    }
    obs = build_package_observations(
        None, [snapshot], {"packages-stable"}, "2026-12-11T00:00:00Z",
        source_provenance={"packages-stable": provenance},
    )
    (root / "data" / "package-observations.json").write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")

    matrix = build_v2_matrix(build_compatibility_matrix(doc, [snapshot]))
    (root / "data" / "matrix.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")

    vh = build_v2_version_history(
        {"generated_at": "2026-12-11T00:00:00Z", "sources": {}, "releases": [], "therock_gpu_support": []},
        package_observations=obs,
    )
    (root / "data" / "version-history.json").write_text(json.dumps(vh, indent=2) + "\n", encoding="utf-8")

    ext_hist = {"schema_version": 1, "generated_at": "2026-12-11T00:00:00Z", "sources": {}, "extensions": []}
    ext_cat = {"schema_version": 1, "generated_at": "2026-12-11T00:00:00Z", "sources": {}, "extensions": []}
    (root / "data" / "extension-version-history.json").write_text(json.dumps(ext_hist, indent=2) + "\n", encoding="utf-8")
    (root / "data" / "extensions" / "catalog.json").write_text(json.dumps(ext_cat, indent=2) + "\n", encoding="utf-8")
    (root / "data" / "observations" / "source-responses.json").write_text(
        json.dumps({"schema_version": 1, "generated_at": "2026-12-11T00:00:00Z", "responses": []}, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "data" / "therock" / "status.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "therock-2026-12-11T00:00:00Z",
                "distribution_family": "therock",
                "started_at": "2026-12-11T00:00:00Z",
                "completed_at": "2026-12-11T00:00:00Z",
                "results": [
                    {
                        **provenance,
                        "source_id": "stable",
                        "url": "https://stable.repo.amd.com/rocm/whl-next/",
                        "status": "passed",
                        "observed_at": "2026-12-11T00:00:00Z",
                        "error": None,
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    write_catalog(root)
    (root / "docs" / "generated" / "compatibility-matrix.md").write_text(render_compatibility_matrix(matrix), encoding="utf-8")
    (root / "docs" / "generated" / "package-availability.md").write_text(render_snapshots([snap_path]), encoding="utf-8")
    (root / "docs" / "generated" / "extension-history.md").write_text(render_extension_history(ext_hist), encoding="utf-8")
    (root / "docs" / "generated" / "extension-catalog.md").write_text(render_extension_catalog(ext_cat), encoding="utf-8")
    (root / "docs" / "generated" / "version-history.md").write_text(render_version_history(vh), encoding="utf-8")


class CheckCommandTests(unittest.TestCase):
    def test_offline_normalization_keeps_current_and_unselected_sources_bound(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _build_fixture_repo(root, Path(__file__).resolve().parents[1] / "schemas")
            data = root / "data"
            args = SimpleNamespace(
                sources=["nightly"], cache_dir=root / "cache", source_manifest=data / "observations/source-responses.json",
                output_dir=data / "therock/snapshots", status_output=data / "therock/status.json",
                documentation_output=data / "documentation.json", observations_output=data / "package-observations.json",
                matrix_output=data / "matrix.json", version_history_output=data / "version-history.json",
                extension_history_output=data / "extension-version-history.json",
                extension_catalog_output=data / "extensions/catalog.json", workers=1,
            )
            source_url = "https://nightly.repo.amd.com/rocm/whl-next/"
            config = {"documentation_sources": [], "artifact_sources": [{
                "id": "nightly", "platform": "windows", "channel": "nightly", "retention": "rolling",
                "distribution_family": "therock", "url": source_url,
            }]}
            responses = {
                source_url: '<a href="demo/">demo</a>',
                source_url + 'demo/': '<a href="demo-1.0-py3-none-any.whl">demo</a>',
            }
            with patch("rocm_evidence_matrix.collect.CachedSourceReader") as cached:
                cached.return_value.latest_observed_at.return_value = "2026-12-12T00:00:00Z"
                cached.return_value.side_effect = responses.__getitem__
                self.assertTrue(normalize_therock(args, config))
            status = json.loads(args.status_output.read_bytes())
            results = {entry["source_id"]: entry for entry in status["results"]}
            self.assertEqual(results["nightly"]["run_id"], status["run_id"])
            self.assertNotEqual(results["stable"]["run_id"], status["run_id"])
            with patch("rocm_evidence_matrix.collect.render_outputs"):
                build_outputs(args)
            observations = json.loads(args.observations_output.read_bytes())
            self.assertEqual({row["availability"] for row in observations["packages"]}, {"available"})
            write_catalog(root)

    def test_publication_rejects_mismatched_status_and_fabricated_availability(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _build_fixture_repo(root, Path(__file__).resolve().parents[1] / "schemas")
            status_path = root / "data/therock/status.json"
            baseline = status_path.read_bytes()
            status = json.loads(baseline)
            for field in ("snapshot_sha256", "root_response_sha256", "run_id"):
                with self.subTest(field=field):
                    changed = json.loads(baseline)
                    changed["results"][0][field] = "0" * 64
                    status_path.write_text(json.dumps(changed), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "does not match package snapshot"):
                        write_catalog(root)
                    with self.assertRaisesRegex(BundleError, "does not match package snapshot"):
                        build_bundle(root, root / "bundle.zip", matrix_commit="a" * 40)
                    self.assertFalse((root / "bundle.zip").exists())
            status_path.write_bytes(baseline)
            obs_path = root / "data/package-observations.json"
            observations = json.loads(obs_path.read_bytes())
            observations["packages"][0]["artifacts"][0]["url"] = "https://example.test/absent.whl"
            obs_path.write_text(json.dumps(observations), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "absent from the verified snapshot"):
                write_catalog(root)

            # A coherent partial failure still publishes the previous observations as unknown.
            entry = status["results"][0]
            entry.update(status="failed", error="index unavailable")
            status_path.write_text(json.dumps(status), encoding="utf-8")
            args = SimpleNamespace(
                output_dir=root / "data/therock/snapshots", status_output=status_path,
                documentation_output=root / "data/documentation.json", observations_output=obs_path,
                matrix_output=root / "data/matrix.json", version_history_output=root / "data/version-history.json",
                extension_history_output=root / "data/extension-version-history.json",
                extension_catalog_output=root / "data/extensions/catalog.json",
            )
            with patch("rocm_evidence_matrix.collect.render_outputs"):
                build_outputs(args)
            write_catalog(root)
            bundle = build_bundle(
                root, root / "bundle.zip", matrix_commit="a" * 40, generated_at="2026-12-12T00:00:00Z"
            )
            self.assertEqual(verify_bundle(bundle)["contract_version"], 2)

    def test_generated_v2_workspace_passes_check(self):
        repo_schemas = Path(__file__).resolve().parents[1] / "schemas"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _build_fixture_repo(root, repo_schemas)
            run_check(root)

    def test_schema_validation_rejects_unknown_fields(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "value.json"
            path.write_text(json.dumps({"schema_version": 1, "generated_at": "2026-08-07T00:00:00Z", "unexpected": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_json_schema(json.loads(path.read_text(encoding="utf-8")), root / "schemas" / "source-manifest.schema.json")

    def test_catalog_has_required_unique_artifacts(self):
        repo_schemas = Path(__file__).resolve().parents[1] / "schemas"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _build_fixture_repo(root, repo_schemas)
            validate_catalog(root)

    def test_build_v2_version_history_synthesizes_observed_therock_series(self):
        repo_schemas = Path(__file__).resolve().parents[1] / "schemas"
        obs = {
            "schema_version": 1,
            "generated_at": "2026-12-12T00:00:00Z",
            "sources": {},
            "packages": [
                {
                    "id": "therock:windows:nightly:torch:2.15.0a0+rocm10.3.0a20261201",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "nightly",
                    "record_kind": "active",
                    "availability": "available",
                    "is_latest": False,
                    "package_name": "torch",
                    "version": "2.15.0a0+rocm10.3.0a20261201",
                    "rocm_version": "10.3.0a20261201",
                    "source_id": "packages-nightly-windows",
                    "first_observed_at": "2026-12-01T00:00:00Z",
                    "last_observed_at": "2026-12-12T00:00:00Z",
                    "artifacts": [{"availability": "available"}],
                },
            ],
        }
        vh = build_v2_version_history(
            {"generated_at": "2026-12-12T00:00:00Z", "sources": {}, "releases": [], "therock_gpu_support": []},
            package_observations=obs,
        )
        validate_json_schema(vh, repo_schemas / "version-history-v2.schema.json")
        self.assertEqual(len(vh["releases"]), 1)
        rel = vh["releases"][0]
        self.assertEqual(rel["version"], "10.3.0")
        self.assertEqual(rel["platform"], "windows")
        self.assertEqual(rel["channel"], "nightly")
        self.assertEqual(rel["availability"], "available")
        self.assertEqual(rel["current_package_artifacts"], 1)


if __name__ == "__main__":
    unittest.main()
