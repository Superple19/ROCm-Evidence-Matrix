import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from rocm_evidence_matrix.collect import collect_source, collect_therock, parse_args
from rocm_evidence_matrix.paths import THEROCK_SNAPSHOTS, THEROCK_STATUS
from rocm_evidence_matrix.source_adapter import collection_status, run_source_adapter
from rocm_evidence_matrix.validation import validate_collection_status


class CollectionCommandTests(unittest.TestCase):
    def test_collects_apex_and_device_aliases_without_making_them_full_targets(self):
        root = """
        <a href="apex/">apex</a>
        <a href="amd-torch-device-gfx12-0/">amd-torch-device-gfx12-0</a>
        <a href="rocm-sdk-device-gfx1201/">rocm-sdk-device-gfx1201</a>
        <a href="torch/">torch</a>
        """
        package_page = {
            "apex": '<a href="apex-1.0+rocm7.14.0-cp312-cp312-manylinux_2_28_x86_64.whl">a</a>',
            "amd-torch-device-gfx12-0": '<a href="amd_torch_device_gfx12_0-2.10.0+rocm7.14.0-cp312-cp312-manylinux_2_28_x86_64.whl">a</a>',
            "rocm-sdk-device-gfx1201": '<a href="rocm_sdk_device_gfx1201-7.14.0-py3-none-manylinux_2_28_x86_64.whl">a</a>',
            "torch": '<a href="torch-2.12.0+rocm7.14.0-cp312-cp312-manylinux_2_28_x86_64.whl">a</a>',
        }

        def fetch(url):
            if url.rstrip("/") == "https://example.test":
                return root
            package = url.rstrip("/").rsplit("/", 1)[-1]
            return package_page[package]

        snapshot, _ = collect_source(
            {"id": "stable-linux", "channel": "stable", "platform": "linux", "url": "https://example.test/"},
            fetch=fetch,
            workers=1,
        )

        self.assertIn("apex", snapshot["packages"])
        self.assertIn("amd-torch-device-gfx12-0", snapshot["packages"])
        self.assertEqual([item["gfx"] for item in snapshot["gfx_targets"]], ["gfx1201"])

    def test_stable_and_nightly_observe_all_packages_versions_tags_and_unparseable(self):
        root = """
        <a href="torch/">torch</a>
        <a href="rocm-new-tool/">rocm-new-tool</a>
        <a href="rocm-sdk-device-gfx1250-strict/">rocm-sdk-device-gfx1250-strict</a>
        """
        package_page = {
            "torch": (
                '<a href="torch-2.14.0%2Brocm10.2.0-cp312.cp313-cp312-win_amd64.whl#sha256=' + "a" * 64 + '" '
                'data-requires-python=">=3.11" data-core-metadata="true">a</a>'
                '<a href="torch-2.15.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl" data-yanked="broken">b</a>'
                '<a href="torch-not-a-valid-wheel.whl">bad</a>'
            ),
            "rocm-new-tool": '<a href="rocm_new_tool-1.0.0-py3-none-any.whl">new</a>',
            "rocm-sdk-device-gfx1250-strict": (
                '<a href="rocm_sdk_device_gfx1250_strict-10.2.0-py3-none-win_amd64.whl">a</a>'
            ),
        }

        def fetch(url):
            if url.rstrip("/") == "https://example.test":
                return root
            return package_page[url.rstrip("/").rsplit("/", 1)[-1]]

        for channel, retention in (("stable", "forever"), ("nightly", "rolling")):
            snapshot, _ = collect_source(
                {
                    "id": channel,
                    "channel": channel,
                    "platform": "windows",
                    "retention": retention,
                    "url": "https://example.test/",
                },
                fetch=fetch,
                workers=1,
            )
            self.assertIn("rocm-new-tool", snapshot["packages"])
            self.assertEqual([t["gfx"] for t in snapshot["gfx_targets"]], ["gfx1250-strict"])
            self.assertEqual(
                sorted(item["version"] for item in snapshot["packages"]["torch"]),
                ["2.14.0+rocm10.2.0", "2.15.0+rocm10.2.0"],
            )
            first_torch = snapshot["packages"]["torch"][0]
            self.assertEqual(first_torch["python_tags"], ["cp312", "cp313"])
            self.assertEqual(first_torch["requires_python"], ">=3.11")
            self.assertTrue(first_torch["core_metadata"])
            self.assertEqual(first_torch["sha256"], "a" * 64)
            self.assertEqual(snapshot["packages"]["torch"][1]["yanked"], "broken")
            self.assertEqual(len(snapshot["unparseable_artifacts"]["torch"]), 1)
            self.assertEqual(snapshot["unparseable_artifacts"]["torch"][0]["artifact_kind"], "unparseable")

    def test_parses_distribution_family_commands(self):
        therock = parse_args(["collect", "therock"])
        extensions = parse_args(["collect", "extensions"])
        normalize_therock = parse_args(["normalize", "therock"])
        normalize_extensions = parse_args(["normalize", "extensions"])
        integrate = parse_args(["integrate"])
        render = parse_args(["render"])
        build = parse_args(["build"])
        check = parse_args(["check"])
        bundle = parse_args(["bundle", "--output", "dist/catalog.zip"])
        verify_bundle = parse_args(["verify-bundle", "dist/catalog.zip"])

        self.assertEqual((therock.command, therock.family), ("collect", "therock"))
        self.assertEqual((extensions.command, extensions.family), ("collect", "extensions"))
        self.assertEqual((normalize_therock.command, normalize_therock.family), ("normalize", "therock"))
        self.assertEqual((normalize_extensions.command, normalize_extensions.family), ("normalize", "extensions"))
        self.assertEqual((therock.output_dir, therock.status_output), (THEROCK_SNAPSHOTS, THEROCK_STATUS))
        self.assertEqual(integrate.command, "integrate")
        self.assertEqual(render.command, "render")
        self.assertEqual(build.command, "build")
        self.assertEqual(check.command, "check")
        self.assertEqual((bundle.command, bundle.contract_version), ("bundle", 2))
        self.assertEqual(verify_bundle.command, "verify-bundle")

    def test_source_failure_does_not_stop_next_adapter(self):
        failed_source = {"id": "failed", "url": "https://example.test/failed"}
        passed_source = {"id": "passed", "url": "https://example.test/passed"}

        def fail():
            raise OSError("offline")

        failed_value, failed = run_source_adapter(failed_source, fail, "2026-08-07T00:00:00Z")
        passed_value, passed = run_source_adapter(passed_source, lambda: "value", "2026-08-07T00:00:00Z")

        self.assertIsNone(failed_value)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(passed_value, "value")
        status = collection_status("therock", "2026-08-07T00:00:00Z", [failed, passed])
        validate_collection_status(status)

    def test_collection_status_preserves_pagination_details(self):
        status = collection_status(
            "external",
            "2026-08-07T00:00:00Z",
            [
                {
                    "source_id": "github-aiter",
                    "status": "failed",
                    "error": "pagination limit",
                    "details": {
                        "pages_fetched": 10,
                        "items_fetched": 1000,
                        "max_pages": 10,
                        "truncated": True,
                        "reason": "pagination_limit",
                        "source_status": "revalidated",
                        "cache_age_seconds": 3600,
                    },
                }
            ],
        )
        validate_collection_status(status)

    def test_therock_package_failure_does_not_block_next_snapshot(self):
        documentation = {
            "schema_version": 2,
            "last_observed_at": "2026-08-07T00:00:00Z",
            "sources": {},
            "products": [],
            "platforms": {
                "windows": {"release_support": [], "therock_status": []},
                "linux": {"release_support": [], "therock_status": []},
            },
            "framework_compatibility": [],
        }
        sources = [
            {
                "id": "stable",
                "distribution_family": "therock",
                "channel": "stable",
                "platform": "windows",
                "url": "https://example.test/stable/",
            },
            {
                "id": "nightly",
                "distribution_family": "therock",
                "channel": "nightly",
                "platform": "windows",
                "url": "https://example.test/nightly/",
            },
            {
                "id": "staging",
                "distribution_family": "therock",
                "channel": "staging",
                "platform": "windows",
                "url": "https://example.test/staging/",
                "enabled": False,
            },
        ]

        seen_sources = []

        def package_result(source, **kwargs):
            seen_sources.append(source["id"])
            if source["id"] == "stable":
                raise OSError("offline")
            return (
                {
                    "schema_version": 1,
                    "run_id": kwargs["run_id"],
                    "root_response_sha256": "a" * 64,
                    "last_observed_at": "2026-08-07T00:00:00Z",
                    "source": source,
                    "gfx_targets": [],
                    "packages": {},
                },
                [],
            )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(
                documentation_output=root / "documentation.json",
                sources=None,
                output_dir=root / "snapshots",
                observations_output=root / "package-observations.json",
                status_output=root / "status.json",
                cache_dir=root / "cache",
                source_manifest=root / "source-manifest.json",
                timeout=1,
                workers=1,
                gfx_targets=[],
            )
            config = {"documentation_sources": [], "artifact_sources": sources}
            with patch(
                "rocm_evidence_matrix.collect.collect_documentation_sources", return_value=(documentation, [])
            ), patch("rocm_evidence_matrix.collect.collect_source", side_effect=package_result):
                success = collect_therock(args, config)

            self.assertFalse(success)
            self.assertFalse((root / "snapshots" / "stable.json").exists())
            self.assertTrue((root / "snapshots" / "nightly.json").exists())
            self.assertEqual(seen_sources, ["stable", "nightly"])
            self.assertFalse((root / "snapshots" / "staging.json").exists())

    def test_partial_collection_failure_propagates_unknown_across_offline_build(self):
        import json
        from rocm_evidence_matrix.collect import build_outputs

        documentation = {
            "schema_version": 2,
            "last_observed_at": "2026-12-11T00:00:00Z",
            "sources": {},
            "products": [],
            "platforms": {
                "windows": {"release_support": [], "therock_status": []},
                "linux": {"release_support": [], "therock_status": []},
            },
            "framework_compatibility": [],
        }
        existing_obs = {
            "schema_version": 1,
            "generated_at": "2026-12-10T00:00:00Z",
            "sources": {
                "packages-stable": {
                    "id": "packages-stable",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "url": "https://stable.repo.amd.com/rocm/whl-next/",
                    "observed_at": "2026-12-10T00:00:00Z",
                    "collection_status": "passed",
                    "retention": "forever",
                }
            },
            "packages": [
                {
                    "id": "therock:windows:stable:torch:2.15.0+rocm10.2.0",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "record_kind": "active",
                    "availability": "available",
                    "is_latest": True,
                    "package_name": "torch",
                    "version": "2.15.0+rocm10.2.0",
                    "rocm_version": "10.2.0",
                    "source_id": "packages-stable",
                    "first_observed_at": "2026-12-10T00:00:00Z",
                    "last_observed_at": "2026-12-10T00:00:00Z",
                    "observed_device_packages": {},
                    "artifacts": [
                        {
                            "filename": "torch-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl",
                            "url": "https://stable.repo.amd.com/rocm/whl-next/torch/torch-2.15.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl",
                            "sha256": None,
                            "python_tag": "cp312",
                            "abi_tag": "cp312",
                            "platform_tag": "win_amd64",
                            "availability": "available",
                            "metadata_status": "not_published",
                            "metadata": None,
                        }
                    ],
                }
            ],
        }
        sources = [
            {
                "id": "stable",
                "distribution_family": "therock",
                "channel": "stable",
                "platform": "windows",
                "retention": "forever",
                "url": "https://stable.repo.amd.com/rocm/whl-next/",
            },
            {
                "id": "nightly",
                "distribution_family": "therock",
                "channel": "nightly",
                "platform": "windows",
                "retention": "rolling",
                "url": "https://nightly.repo.amd.com/rocm/whl-next/",
            },
        ]

        def package_result(source, **kwargs):
            if source["id"] == "stable":
                raise OSError("stable index offline")
            return (
                {
                    "schema_version": 1,
                    "run_id": kwargs["run_id"],
                    "root_response_sha256": "a" * 64,
                    "last_observed_at": "2026-12-11T00:00:00Z",
                    "source": source,
                    "gfx_targets": [],
                    "packages": {},
                },
                [],
            )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "snapshots").mkdir()
            (root / "documentation.json").write_text(json.dumps(documentation), encoding="utf-8")
            (root / "package-observations.json").write_text(json.dumps(existing_obs), encoding="utf-8")
            (root / "version-history.json").write_text(
                json.dumps({"schema_version": 2, "generated_at": "2026-12-11T00:00:00Z", "sources": {}, "releases": [], "therock_gpu_support": []}),
                encoding="utf-8",
            )
            collect_args = SimpleNamespace(
                documentation_output=root / "documentation.json",
                sources=None,
                output_dir=root / "snapshots",
                observations_output=root / "package-observations.json",
                status_output=root / "status.json",
                cache_dir=root / "cache",
                source_manifest=root / "source-manifest.json",
                timeout=1,
                workers=1,
                gfx_targets=[],
            )
            config = {"documentation_sources": [], "artifact_sources": sources}
            with patch(
                "rocm_evidence_matrix.collect.collect_documentation_sources", return_value=(documentation, [])
            ), patch("rocm_evidence_matrix.collect.collect_source", side_effect=package_result):
                collect_therock(collect_args, config)

            obs_after_collect = json.loads((root / "package-observations.json").read_text(encoding="utf-8"))
            self.assertEqual(obs_after_collect["sources"]["packages-stable"]["collection_status"], "failed")
            self.assertEqual(obs_after_collect["packages"][0]["availability"], "unknown")

            # Now run offline build_outputs and verify failed status persists from status.json!
            build_args = SimpleNamespace(
                output_dir=root / "snapshots",
                documentation_output=root / "documentation.json",
                observations_output=root / "package-observations.json",
                version_history_output=root / "version-history.json",
                status_output=root / "status.json",
                matrix_output=root / "matrix.json",
                docs_output=root / "package-availability.md",
                matrix_docs_output=root / "compatibility-matrix.md",
                version_history_docs_output=root / "version-history.md",
                extension_history_output=root / "extension-history.json",
                extension_catalog_output=root / "extensions" / "catalog.json",
            )
            with patch("rocm_evidence_matrix.collect.render_outputs"):
                build_outputs(build_args)

            obs_after_build = json.loads((root / "package-observations.json").read_text(encoding="utf-8"))
            self.assertEqual(obs_after_build["sources"]["packages-stable"]["collection_status"], "failed")
            self.assertEqual(obs_after_build["packages"][0]["availability"], "unknown")
            # Derived matrix.json must NOT contain stale failed sources!
            matrix_after_build = json.loads((root / "matrix.json").read_text(encoding="utf-8"))
            self.assertEqual(matrix_after_build["targets"], [])

    def test_status_provenance_fails_closed_on_missing_status_or_missing_hash(self):
        import json
        from rocm_evidence_matrix.provenance import canonical_sha256, status_provenance

        snap = {
            "schema_version": 1,
            "last_observed_at": "2026-12-11T00:00:00Z",
            "source": {"id": "stable", "distribution_family": "therock", "channel": "stable", "platform": "windows", "url": "https://stable.repo.amd.com/rocm/whl-next/"},
            "gfx_targets": [],
            "packages": {},
        }
        with TemporaryDirectory() as directory:
            p = Path(directory) / "stable.json"
            p.write_text(json.dumps(snap), encoding="utf-8")

            # Missing status.json -> fail closed
            snapshots = [(p, snap, canonical_sha256(p.read_bytes()))]
            passed, failed = status_provenance(None, snapshots)
            self.assertEqual(passed, {})
            self.assertEqual(failed, {"packages-stable"})

            # status.json passed without snapshot_sha256 -> fail closed
            passed2, failed2 = status_provenance(
                {"results": [{"source_id": "stable", "status": "passed"}]}, snapshots
            )
            self.assertEqual(passed2, {})
            self.assertEqual(failed2, {"packages-stable"})

    def test_partial_gfx_flag_is_removed(self):
        with self.assertRaises(SystemExit):
            parse_args(["collect", "therock", "--gfx", "gfx1100"])

    def test_audit_script_rejects_tampered_filename_and_missing_bundle(self):
        import importlib.util
        import json

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "audit_upstream_completeness.py"
        spec = importlib.util.spec_from_file_location("audit_upstream_completeness", script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data" / "therock" / "snapshots").mkdir(parents=True)
            for name in ("stable-windows", "stable-linux", "nightly-windows", "nightly-linux"):
                snap = {
                    "source": {"id": name},
                    "packages": {
                        "torch": [
                            {
                                "version": "2.15.0",
                                "filename": f"torch-2.15.0-{name}.whl",
                                "url": f"https://example.test/torch-2.15.0-{name}.whl",
                            }
                        ]
                    }
                    if name == "stable-windows"
                    else {},
                }
                (root / "data" / "therock" / "snapshots" / f"{name}.json").write_text(json.dumps(snap), encoding="utf-8")

            # Same count (1 == 1), but filename tampered!
            obs = {
                "packages": [
                    {
                        "record_kind": "active",
                        "source_id": "packages-stable-windows",
                        "package_name": "torch",
                        "version": "2.15.0",
                        "artifacts": [
                            {
                                "availability": "available",
                                "filename": "torch-2.15.0-TAMPERED.whl",
                                "url": "https://example.test/torch-2.15.0-stable-windows.whl",
                            }
                        ],
                    }
                ]
            }
            (root / "data" / "package-observations.json").write_text(json.dumps(obs), encoding="utf-8")
            result = module.audit_bundle_parity(root, root / "nonexistent-bundle.zip")
            self.assertFalse(result["parity_ok"])
            self.assertFalse(result["bundle_ok"])

    def test_seed_history_migrates_legacy_windows_source_ids_for_publication(self):
        import importlib.util
        import json
        from rocm_evidence_matrix.bundle import build_bundle
        from rocm_evidence_matrix.catalog import write_catalog
        from rocm_evidence_matrix.collect import build_outputs
        from tests.test_check import _build_fixture_repo

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "seed_catalog_history.py"
        spec = importlib.util.spec_from_file_location("seed_catalog_history", script_path)
        assert spec is not None and spec.loader is not None
        seed_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(seed_mod)

        repo_schemas = Path(__file__).resolve().parents[1] / "schemas"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy_repo = root / "legacy"
            _build_fixture_repo(legacy_repo, repo_schemas)
            # Mix in a historical v1-release source to verify it is preserved untouched across migration.
            legacy_obs_path = legacy_repo / "data/package-observations.json"
            legacy_obs = json.loads(legacy_obs_path.read_text(encoding="utf-8"))
            legacy_obs["sources"]["packages-stable-v1-release"] = {
                "id": "packages-stable-v1-release",
                "distribution_family": "therock",
                "platform": "windows",
                "channel": "stable",
                "url": "https://stable.repo.amd.com/rocm/whl-next/",
                "observed_at": "2026-12-10T00:00:00Z",
                "collection_status": "not_collected",
                "retention": "forever",
            }
            legacy_obs["packages"].append(
                {
                    "id": "therock:windows:stable:torch:2.14.0+rocm10.1.0:v1-release",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "record_kind": "historical",
                    "availability": "unknown",
                    "is_latest": False,
                    "package_name": "torch",
                    "version": "2.14.0+rocm10.1.0",
                    "rocm_version": "10.1.0",
                    "source_id": "packages-stable-v1-release",
                    "first_observed_at": "2026-12-10T00:00:00Z",
                    "last_observed_at": "2026-12-10T00:00:00Z",
                    "observed_device_packages": {},
                    "artifacts": [],
                }
            )
            legacy_obs_path.write_text(json.dumps(legacy_obs, indent=2) + "\n", encoding="utf-8")
            write_catalog(legacy_repo)
            bundle = build_bundle(
                legacy_repo,
                root / "legacy-v2.zip",
                matrix_commit="a" * 40,
                generated_at="2026-12-12T00:00:00Z",
            )

            seeded_repo = root / "seeded"
            (seeded_repo / "schemas").mkdir(parents=True)
            for schema_file in repo_schemas.glob("*.json"):
                (seeded_repo / "schemas" / schema_file.name).write_bytes(schema_file.read_bytes())

            seed_mod.seed_history(bundle, seeded_repo)

            self.assertFalse((seeded_repo / "data/therock/snapshots/stable.json").exists())
            self.assertTrue((seeded_repo / "data/therock/snapshots/stable-windows.json").is_file())
            obs = json.loads((seeded_repo / "data/package-observations.json").read_text(encoding="utf-8"))
            self.assertIn("packages-stable-windows", obs["sources"])
            self.assertIn("packages-stable-v1-release", obs["sources"])
            self.assertEqual(obs["sources"]["packages-stable-v1-release"]["collection_status"], "not_collected")
            self.assertNotIn("packages-stable", obs["sources"])
            self.assertEqual(obs["packages"][0]["source_id"], "packages-stable-windows")
            write_catalog(seeded_repo)

            # Follow-up collection with new -windows source ID + build + catalog must succeed end-to-end.
            data = seeded_repo / "data"
            new_source = {
                "id": "stable-windows",
                "distribution_family": "therock",
                "channel": "stable",
                "platform": "windows",
                "retention": "forever",
                "url": "https://stable.repo.amd.com/rocm/whl-next/",
            }
            def fake_collect(source, **kwargs):
                return (
                    {
                        "schema_version": 1,
                        "run_id": kwargs["run_id"],
                        "root_response_sha256": "b" * 64,
                        "last_observed_at": "2026-12-13T00:00:00Z",
                        "source": source,
                        "gfx_targets": [],
                        "packages": {
                            "torch": [
                                {
                                    "version": "2.15.0+rocm10.2.0",
                                    "filename": "torch-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl",
                                    "url": "https://stable.repo.amd.com/rocm/whl-next/torch/torch-2.15.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl",
                                    "python_tag": "cp312",
                                    "abi_tag": "cp312",
                                    "platform_tag": "win_amd64",
                                }
                            ]
                        },
                    },
                    [],
                )

            collect_args = SimpleNamespace(
                documentation_output=data / "documentation.json",
                sources=None,
                output_dir=data / "therock/snapshots",
                observations_output=data / "package-observations.json",
                status_output=data / "therock/status.json",
                cache_dir=seeded_repo / "cache",
                source_manifest=data / "observations/source-responses.json",
                timeout=1,
                workers=1,
                gfx_targets=[],
            )
            doc = json.loads((data / "documentation.json").read_text(encoding="utf-8"))
            with patch(
                "rocm_evidence_matrix.collect.collect_documentation_sources", return_value=(doc, [])
            ), patch("rocm_evidence_matrix.collect.collect_source", side_effect=fake_collect):
                self.assertTrue(collect_therock(collect_args, {"documentation_sources": [], "artifact_sources": [new_source]}))

            build_args = SimpleNamespace(
                output_dir=data / "therock/snapshots",
                documentation_output=data / "documentation.json",
                observations_output=data / "package-observations.json",
                version_history_output=data / "version-history.json",
                status_output=data / "therock/status.json",
                matrix_output=data / "matrix.json",
                extension_history_output=data / "extension-version-history.json",
                extension_catalog_output=data / "extensions/catalog.json",
            )
            with patch("rocm_evidence_matrix.collect.render_outputs"):
                build_outputs(build_args)
            write_catalog(seeded_repo)


if __name__ == "__main__":
    unittest.main()
