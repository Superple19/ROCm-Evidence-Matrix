import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rocm_evidence_matrix.catalog import write_catalog
from rocm_evidence_matrix.check import run_check, validate_catalog, validate_json_schema
from rocm_evidence_matrix.extension_catalog import render_extension_catalog
from rocm_evidence_matrix.extensions import render_extension_history
from rocm_evidence_matrix.matrix_render import render_compatibility_matrix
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

    obs = build_package_observations(None, [snapshot], {"packages-stable"}, "2026-12-11T00:00:00Z")
    (root / "data" / "package-observations.json").write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")

    matrix = build_v2_matrix(
        {
            "generated_at": "2026-12-11T00:00:00Z",
            "sources": {"packages-stable": {**snapshot["source"], "observed_at": "2026-12-11T00:00:00Z"}},
            "targets": [
                {
                    "gfx": "gfx1100",
                    "products": [],
                    "platforms": {
                        "windows": {
                            "package_channels": {
                                "stable": {
                                    "all_device_packages_available": True,
                                    "rocm_device_version": "10.2.0",
                                    "torch_device_version": "2.15.0+rocm10.2.0",
                                    "torchvision_device_version": None,
                                    "torchaudio_version": None,
                                    "source_id": "packages-stable",
                                }
                            }
                        }
                    },
                }
            ],
        }
    )
    (root / "data" / "matrix.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")

    vh = build_v2_version_history(
        {"generated_at": "2026-12-11T00:00:00Z", "sources": {}, "releases": [], "therock_gpu_support": []},
        package_observations=obs,
    )
    (root / "data" / "version-history.json").write_text(json.dumps(vh, indent=2) + "\n", encoding="utf-8")

    ext_hist = {"schema_version": 1, "generated_at": "2026-12-11T00:00:00Z", "sources": {}, "extensions": []}
    ext_cat = {"schema_version": 1, "generated_at": "2026-12-11T00:00:00Z", "sources": {}, "extensions": []}
    (root / "data" / "extension-history.json").write_text(json.dumps(ext_hist, indent=2) + "\n", encoding="utf-8")
    (root / "data" / "extensions" / "catalog.json").write_text(json.dumps(ext_cat, indent=2) + "\n", encoding="utf-8")
    (root / "data" / "observations" / "source-manifest.json").write_text(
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


if __name__ == "__main__":
    unittest.main()
