"""Unit tests for Contract v2 observation builders and invariants."""

import unittest

from rocm_evidence_matrix.validation import (
    validate_package_observations,
    validate_v2_compatibility_matrix,
    validate_v2_documentation_snapshot,
    validate_v2_version_history,
)
from rocm_evidence_matrix.v2 import (
    build_package_observations,
    build_v2_documentation,
    build_v2_matrix,
    build_v2_version_history,
    migrate_stable_history_observations,
    parse_core_metadata,
)


def _snapshot(source_id, *, platform="windows", channel="stable", retention="forever", torch_versions=("2.15.0+rocm10.2.0",), observed_at="2026-12-11T00:00:00Z"):
    return {
        "schema_version": 1,
        "last_observed_at": observed_at,
        "source": {
            "id": source_id,
            "distribution_family": "therock",
            "platform": platform,
            "channel": channel,
            "url": f"https://{channel}.repo.amd.com/rocm/whl-next/",
            "retention": retention,
        },
        "gfx_targets": [
            {
                "gfx": "gfx1100",
                "device_packages": ["rocm-sdk-device-gfx1100", "amd-torch-device-gfx1100"],
                "all_device_packages_available": True,
            }
        ],
        "packages": {
            "torch": [
                {
                    "filename": f"torch-{ver}-cp312-cp312-win_amd64.whl",
                    "version": ver,
                    "python_tag": "cp312",
                    "abi_tag": "cp312",
                    "platform_tag": "win_amd64",
                    "url": f"https://{channel}.repo.amd.com/rocm/whl-next/torch/torch-{ver}-cp312-cp312-win_amd64.whl",
                }
                for ver in torch_versions
            ],
            "amd-torch-device-gfx1100": [
                {
                    "filename": f"amd_torch_device_gfx1100-{torch_versions[0]}-cp312-cp312-win_amd64.whl",
                    "version": torch_versions[0],
                    "python_tag": "cp312",
                    "abi_tag": "cp312",
                    "platform_tag": "win_amd64",
                    "url": f"https://{channel}.repo.amd.com/rocm/whl-next/amd-torch-device-gfx1100/a.whl",
                }
            ],
        },
    }


class ContractV2Tests(unittest.TestCase):
    def test_stable_append_only_and_pep440_is_latest_over_available(self):
        first = build_package_observations(
            None,
            [_snapshot("stable", torch_versions=("2.9.0+rocm10.0.0", "2.15.0+rocm10.2.0"))],
            {"packages-stable"},
            "2026-12-10T00:00:00Z",
        )
        by_ver = {p["version"]: p for p in first["packages"] if p["package_name"] == "torch"}
        # PEP 440: 2.15.0 > 2.9.0 (unlike lexicographic string comparison!)
        self.assertTrue(by_ver["2.15.0+rocm10.2.0"]["is_latest"])
        self.assertFalse(by_ver["2.9.0+rocm10.0.0"]["is_latest"])
        self.assertEqual(by_ver["2.9.0+rocm10.0.0"]["availability"], "available")
        # Device packages must also be included as first-class observations
        device_pkgs = [p for p in first["packages"] if p["package_name"] == "amd-torch-device-gfx1100"]
        self.assertEqual(len(device_pkgs), 1)
        self.assertEqual(len(device_pkgs[0]["artifacts"]), 1)

        # Next successful fetch removes 2.15.0 from index -> 2.15.0 stays append-only as unavailable,
        # and 2.9.0 becomes is_latest among currently available versions.
        second = build_package_observations(
            first,
            [_snapshot("stable", torch_versions=("2.9.0+rocm10.0.0",), observed_at="2026-12-11T00:00:00Z")],
            {"packages-stable"},
            "2026-12-11T00:00:00Z",
        )
        by_ver2 = {p["version"]: p for p in second["packages"] if p["package_name"] == "torch"}
        self.assertEqual(by_ver2["2.15.0+rocm10.2.0"]["availability"], "unavailable")
        self.assertFalse(by_ver2["2.15.0+rocm10.2.0"]["is_latest"])
        self.assertEqual(by_ver2["2.9.0+rocm10.0.0"]["availability"], "available")
        self.assertTrue(by_ver2["2.9.0+rocm10.0.0"]["is_latest"])

    def test_collection_failure_preserves_both_stable_and_nightly_as_unknown(self):
        initial = build_package_observations(
            None,
            [
                _snapshot("stable", channel="stable", retention="forever", torch_versions=("2.15.0+rocm10.2.0",)),
                _snapshot("nightly", channel="nightly", retention="rolling", torch_versions=("2.16.0a0+rocm10.4.0a20261210",)),
            ],
            {"packages-stable", "packages-nightly"},
            "2026-12-10T00:00:00Z",
        )
        # Partial failure: stable succeeds, nightly fails -> nightly MUST NOT be deleted!
        partial = build_package_observations(
            initial,
            [_snapshot("stable", channel="stable", retention="forever", torch_versions=("2.15.0+rocm10.2.0",), observed_at="2026-12-11T00:00:00Z")],
            {"packages-stable"},
            "2026-12-11T00:00:00Z",
            failed_source_ids={"packages-nightly"},
        )
        by_ch = {p["channel"]: p for p in partial["packages"] if p["package_name"] == "torch"}
        self.assertEqual(by_ch["stable"]["availability"], "available")
        self.assertIn("nightly", by_ch)
        self.assertEqual(by_ch["nightly"]["availability"], "unknown")
        self.assertEqual(partial["sources"]["packages-nightly"]["collection_status"], "failed")

        # Reverse partial failure: nightly succeeds, stable fails -> stable stays unknown (not unavailable!)
        reverse = build_package_observations(
            initial,
            [_snapshot("nightly", channel="nightly", retention="rolling", torch_versions=("2.16.0a0+rocm10.4.0a20261211",), observed_at="2026-12-11T00:00:00Z")],
            {"packages-nightly"},
            "2026-12-11T00:00:00Z",
            failed_source_ids={"packages-stable"},
        )
        by_ch2 = {p["channel"]: p for p in reverse["packages"] if p["package_name"] == "torch"}
        self.assertEqual(by_ch2["stable"]["availability"], "unknown")
        self.assertEqual(by_ch2["nightly"]["availability"], "available")
        self.assertEqual(by_ch2["nightly"]["version"], "2.16.0a0+rocm10.4.0a20261211")

    def test_metadata_is_attributed_per_artifact_preserving_markers(self):
        raw_meta = (
            "Metadata-Version: 2.3\n"
            "Name: torch\n"
            "Version: 2.15.0+rocm10.2.0\n"
            "Requires-Python: >=3.11\n"
            "Provides-Extra: device-gfx1100\n"
            "Requires-Dist: rocm[libraries]~=10.2.0\n"
            'Requires-Dist: amd-torch-device-gfx1100==2.15.0+rocm10.2.0; extra == "device-gfx1100"\n'
        )
        url = "https://stable.repo.amd.com/rocm/whl-next/torch/torch-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl"
        parsed = parse_core_metadata(raw_meta, url + ".metadata")
        self.assertEqual(parsed["requires_python"], ">=3.11")
        self.assertEqual(parsed["provides_extra"], ["device-gfx1100"])
        self.assertIn('amd-torch-device-gfx1100==2.15.0+rocm10.2.0; extra == "device-gfx1100"', parsed["requires_dist"])

        obs = build_package_observations(
            None,
            [_snapshot("stable")],
            {"packages-stable"},
            "2026-12-11T00:00:00Z",
            metadata_by_url={url: parsed},
        )
        torch_rec = next(p for p in obs["packages"] if p["package_name"] == "torch")
        artifact = torch_rec["artifacts"][0]
        self.assertEqual(artifact["metadata_status"], "collected")
        self.assertEqual(artifact["metadata"]["source_url"], url + ".metadata")

    def test_v2_projections_strip_top_level_windows_aliases(self):
        matrix_v1 = {
            "schema_version": 1,
            "generated_at": "2026-12-11T00:00:00Z",
            "sources": {},
            "targets": [
                {
                    "gfx": "gfx1100",
                    "products": ["RX 7900 XTX"],
                    "windows_release_support": None,
                    "therock_windows_status": None,
                    "package_channels": {},
                    "platforms": {"windows": {"package_channels": {}, "release_support": None, "therock_status": None}},
                }
            ],
        }
        m2 = build_v2_matrix(matrix_v1)
        self.assertEqual(m2["schema_version"], 2)
        self.assertNotIn("windows_release_support", m2["targets"][0])
        self.assertNotIn("therock_windows_status", m2["targets"][0])
        self.assertNotIn("package_channels", m2["targets"][0])

        doc_v1 = {
            "schema_version": 1,
            "last_observed_at": "2026-12-11T00:00:00Z",
            "sources": {},
            "products": [],
            "platforms": {"windows": {"release_support": [], "therock_status": []}, "linux": {"release_support": [], "therock_status": []}},
            "windows_release_support": [],
            "therock_windows_status": [],
            "framework_compatibility": [],
        }
        d2 = build_v2_documentation(doc_v1)
        self.assertEqual(d2["schema_version"], 2)
        self.assertNotIn("windows_release_support", d2)
        self.assertNotIn("therock_windows_status", d2)

        vh_v1 = {
            "schema_version": 1,
            "generated_at": "2026-12-11T00:00:00Z",
            "sources": {},
            "releases": [
                {
                    "id": "therock:10.2",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "platform_evidence": {"windows": {"support": "unknown", "package_available": True, "ci_verified": None, "documentation_status": "available", "documentation_url": "https://example.test/doc"}},
                    "version": "10.2",
                    "channel": "stable",
                    "release_date": "2026-11-18",
                    "lifecycle": "current",
                    "windows_support": "unknown",
                    "windows_package_available": True,
                    "windows_ci_verified": None,
                    "documentation_status": "available",
                    "documentation_url": "https://example.test/doc",
                    "source_ids": [],
                    "gpu_support_observations": 1,
                    "framework_support_observations": 0,
                    "package_artifacts": 10,
                    "first_observed_at": "2026-12-11T00:00:00Z",
                    "last_observed_at": "2026-12-11T00:00:00Z",
                }
            ],
            "therock_gpu_support": [],
        }
        v2_vh = build_v2_version_history(vh_v1)
        self.assertEqual(v2_vh["schema_version"], 2)
        rel = v2_vh["releases"][0]
        self.assertNotIn("windows_package_available", rel)
        self.assertEqual(rel["record_kind"], "active")
        self.assertEqual(rel["availability"], "available")
        self.assertTrue(rel["is_latest"])
        validate_v2_compatibility_matrix(m2)
        validate_v2_documentation_snapshot(d2)
        validate_v2_version_history(v2_vh)

    def test_v2_validator_rejects_inconsistent_metadata_status(self):
        obs = build_package_observations(
            None,
            [_snapshot("stable")],
            {"packages-stable"},
            "2026-12-11T00:00:00Z",
        )
        validate_package_observations(obs)
        obs["packages"][0]["artifacts"][0]["metadata_status"] = "collected"
        with self.assertRaisesRegex(ValueError, "Inconsistent artifact metadata status"):
            validate_package_observations(obs)

    def test_migrates_stable_history_without_fabricating_wheel_urls(self):
        obs = build_package_observations(
            None,
            [_snapshot("stable", torch_versions=("2.15.0+rocm10.2.0",), observed_at="2026-12-11T00:00:00Z")],
            {"packages-stable"},
            "2026-12-11T00:00:00Z",
        )
        history_v1 = {
            "sources": {"packages-stable": {"platform": "windows", "channel": "stable", "url": "https://stable.repo.amd.com/rocm/whl-next/", "observed_at": "2026-12-11T00:00:00Z"}},
            "candidates": [
                {
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "rocm_version": "10.0.0",
                    "torch_version": "2.13.0+rocm10.0.0",
                    "torchvision_version": "0.28.0+rocm10.0.0",
                    "torchaudio_version": "2.11.0.2+rocm10.0.0",
                    "python_tags": ["cp312", "cp313"],
                    "gfx_targets": ["gfx1100"],
                    "source_id": "packages-stable",
                    "first_observed_at": "2026-08-26T00:00:00Z",
                    "last_observed_at": "2026-12-11T00:00:00Z",
                }
            ],
        }
        migrated = migrate_stable_history_observations(obs, history_v1)
        validate_package_observations(migrated)
        by_id = {p["id"]: p for p in migrated["packages"]}
        hist_torch = by_id["therock:windows:stable:torch:2.13.0+rocm10.0.0"]
        self.assertEqual(hist_torch["record_kind"], "historical")
        self.assertEqual(hist_torch["availability"], "unknown")
        self.assertFalse(hist_torch["is_latest"])
        self.assertEqual(hist_torch["artifacts"], [])
        self.assertEqual(hist_torch["first_observed_at"], "2026-08-26T00:00:00Z")
        self.assertEqual(hist_torch["observed_python_tags"], ["cp312", "cp313"])

    def test_v2_version_history_uses_active_observations_for_availability(self):
        obs = build_package_observations(
            None,
            [_snapshot("stable", torch_versions=("2.15.0+rocm10.2.0",))],
            {"packages-stable"},
            "2026-12-11T00:00:00Z",
        )
        vh_v1 = {
            "schema_version": 1,
            "generated_at": "2026-12-11T00:00:00Z",
            "sources": {},
            "releases": [
                {
                    "id": "therock:7.14.1",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "platform_evidence": {"windows": {"support": "unknown", "package_available": True, "ci_verified": None, "documentation_status": "available", "documentation_url": "https://example.test/doc"}},
                    "version": "7.14.1",
                    "channel": "stable",
                    "release_date": "2026-08-31",
                    "lifecycle": "historical",
                    "documentation_status": "available",
                    "documentation_url": "https://example.test/doc",
                    "source_ids": [],
                    "gpu_support_observations": 1,
                    "framework_support_observations": 0,
                    "package_artifacts": 10,
                    "first_observed_at": "2026-08-31T00:00:00Z",
                    "last_observed_at": "2026-12-11T00:00:00Z",
                },
                {
                    "id": "therock:10.2",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "platform_evidence": {"windows": {"support": "unknown", "package_available": True, "ci_verified": None, "documentation_status": "available", "documentation_url": "https://example.test/doc"}},
                    "version": "10.2",
                    "channel": "stable",
                    "release_date": "2026-11-18",
                    "lifecycle": "current",
                    "documentation_status": "available",
                    "documentation_url": "https://example.test/doc",
                    "source_ids": [],
                    "gpu_support_observations": 1,
                    "framework_support_observations": 0,
                    "package_artifacts": 154,
                    "first_observed_at": "2026-11-18T00:00:00Z",
                    "last_observed_at": "2026-12-11T00:00:00Z",
                },
            ],
            "therock_gpu_support": [],
        }
        v2_vh = build_v2_version_history(vh_v1, package_observations=obs)
        validate_v2_version_history(v2_vh)
        by_id = {r["id"]: r for r in v2_vh["releases"]}
        self.assertEqual(by_id["therock:7.14.1"]["availability"], "unknown")
        self.assertEqual(by_id["therock:7.14.1"]["current_package_artifacts"], 0)
        self.assertEqual(by_id["therock:7.14.1"]["historical_package_artifacts"], 10)
        self.assertTrue(by_id["therock:7.14.1"]["platform_evidence"]["windows"]["package_observed"])
        self.assertNotIn("package_available", by_id["therock:7.14.1"]["platform_evidence"]["windows"])
        self.assertFalse(by_id["therock:7.14.1"]["is_latest"])
        self.assertEqual(by_id["therock:10.2"]["availability"], "available")
        self.assertEqual(by_id["therock:10.2"]["current_package_artifacts"], 2)
        self.assertEqual(by_id["therock:10.2"]["historical_package_artifacts"], 154)
        self.assertTrue(by_id["therock:10.2"]["platform_evidence"]["windows"]["package_observed"])
        self.assertTrue(by_id["therock:10.2"]["is_latest"])

        # Validator rejects inconsistent availability vs current_package_artifacts
        by_id["therock:10.2"]["current_package_artifacts"] = 0
        with self.assertRaisesRegex(ValueError, "Inconsistent availability and current_package_artifacts"):
            validate_v2_version_history(v2_vh)


if __name__ == "__main__":
    unittest.main()
