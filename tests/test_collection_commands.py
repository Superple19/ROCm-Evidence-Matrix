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

    def test_stable_source_keeps_all_versions_while_nightly_keeps_latest_only(self):
        root = """
        <a href="torch/">torch</a>
        <a href="rocm-sdk-device-gfx1100/">rocm-sdk-device-gfx1100</a>
        """
        package_page = {
            "torch": (
                '<a href="torch-2.14.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl">a</a>'
                '<a href="torch-2.15.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl">b</a>'
            ),
            "rocm-sdk-device-gfx1100": (
                '<a href="rocm_sdk_device_gfx1100-10.1.0-py3-none-win_amd64.whl">a</a>'
                '<a href="rocm_sdk_device_gfx1100-10.2.0-py3-none-win_amd64.whl">b</a>'
            ),
        }

        def fetch(url):
            if url.rstrip("/") == "https://example.test":
                return root
            return package_page[url.rstrip("/").rsplit("/", 1)[-1]]

        stable_snapshot, _ = collect_source(
            {
                "id": "stable",
                "channel": "stable",
                "platform": "windows",
                "retention": "forever",
                "url": "https://example.test/",
            },
            fetch=fetch,
            workers=1,
        )
        nightly_snapshot, _ = collect_source(
            {
                "id": "nightly",
                "channel": "nightly",
                "platform": "windows",
                "retention": "rolling",
                "url": "https://example.test/",
            },
            fetch=fetch,
            workers=1,
        )

        self.assertEqual(
            sorted(item["version"] for item in stable_snapshot["packages"]["torch"]),
            ["2.14.0+rocm10.2.0", "2.15.0+rocm10.2.0"],
        )
        self.assertEqual(
            [item["version"] for item in nightly_snapshot["packages"]["torch"]],
            ["2.15.0+rocm10.2.0"],
        )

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

        def package_result(source, **_kwargs):
            seen_sources.append(source["id"])
            if source["id"] == "stable":
                raise OSError("offline")
            return (
                {
                    "schema_version": 1,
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


if __name__ == "__main__":
    unittest.main()
