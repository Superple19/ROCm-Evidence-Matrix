import unittest

from rocm_evidence_matrix.integration import build_compatibility_matrix


class IntegrationTests(unittest.TestCase):
    def test_keeps_documentation_and_package_evidence_separate(self):
        documentation = {
            "sources": {"docs": {"id": "docs", "url": "https://example.test/docs", "observed_at": "2026-08-07T00:00:00Z"}},
            "products": [{"name": "Example GPU", "gfx": "gfx1201"}],
            "platforms": {
                "windows": {
                    "release_support": [{"gfx": "gfx1201", "source_id": "docs"}],
                    "therock_status": [],
                },
                "linux": {"release_support": [], "therock_status": []},
            },
        }
        package_snapshot = {
            "last_observed_at": "2026-08-07T00:00:00Z",
            "source": {
                "id": "nightly",
                "channel": "nightly",
                "platform": "windows",
                "url": "https://example.test/packages",
            },
            "gfx_targets": [{"gfx": "gfx1201", "all_device_packages_available": False}],
            "packages": {},
        }

        matrix = build_compatibility_matrix(documentation, [package_snapshot])
        target = matrix["targets"][0]

        self.assertEqual(matrix["schema_version"], 2)
        self.assertIsNotNone(target["platforms"]["windows"]["release_support"])
        self.assertFalse(target["platforms"]["windows"]["package_channels"]["nightly"]["all_device_packages_available"])
        self.assertIsNone(target["platforms"]["windows"]["package_channels"]["nightly"]["torch_device_version"])
        self.assertNotIn("windows_release_support", target)
        self.assertNotIn("package_channels", target)
        self.assertEqual(matrix["generated_at"], "2026-08-07T00:00:00Z")

    def test_rejects_snapshot_without_platform(self):
        documentation = {"sources": {}, "products": []}
        snapshot = {
            "last_observed_at": "2026-08-07T00:00:00Z",
            "source": {"id": "missing-platform", "channel": "stable", "url": "https://example.test/packages"},
            "gfx_targets": [],
            "packages": {},
        }

        with self.assertRaisesRegex(ValueError, "platform"):
            build_compatibility_matrix(documentation, [snapshot])

    def test_keeps_package_channels_separate_by_platform(self):
        documentation = {
            "sources": {},
            "products": [{"name": "Example GPU", "gfx": "gfx1201"}],
            "platforms": {
                "windows": {"release_support": [], "therock_status": []},
                "linux": {"release_support": [], "therock_status": []},
            },
        }
        snapshots = []
        for platform, source_id, rocm in (("windows", "stable", "7.14.0"), ("linux", "stable-linux", "7.2.4")):
            snapshots.append(
                {
                    "last_observed_at": "2026-08-07T00:00:00Z",
                    "source": {"id": source_id, "channel": "stable", "platform": platform, "url": "https://example.test/packages"},
                    "gfx_targets": [{"gfx": "gfx1201", "all_device_packages_available": True}],
                    "packages": {
                        "rocm-sdk-device-gfx1201": [{"version": rocm}],
                        "amd-torch-device-gfx1201": [{"version": f"2.0+rocm{rocm}"}],
                        "amd-torchvision-device-gfx1201": [{"version": f"0.1+rocm{rocm}"}],
                    },
                }
            )

        target = build_compatibility_matrix(documentation, snapshots)["targets"][0]
        self.assertEqual(target["platforms"]["windows"]["package_channels"]["stable"]["rocm_device_version"], "7.14.0")
        self.assertEqual(target["platforms"]["linux"]["package_channels"]["stable"]["rocm_device_version"], "7.2.4")

    def test_linux_only_target_does_not_invent_windows_aliases(self):
        documentation = {"sources": {}, "products": []}
        snapshot = {
            "last_observed_at": "2026-08-07T00:00:00Z",
            "source": {"id": "stable-linux", "channel": "stable", "platform": "linux", "url": "https://example.test/packages"},
            "gfx_targets": [{"gfx": "gfx1100", "all_device_packages_available": True}],
            "packages": {
                "rocm-sdk-device-gfx1100": [{"version": "7.2.4"}],
                "amd-torch-device-gfx1100": [{"version": "2.0+rocm7.2.4"}],
                "amd-torchvision-device-gfx1100": [{"version": "0.1+rocm7.2.4"}],
            },
        }

        target = build_compatibility_matrix(documentation, [snapshot])["targets"][0]

        self.assertNotIn("windows_release_support", target)
        self.assertNotIn("therock_windows_status", target)
        self.assertNotIn("package_channels", target)
        self.assertEqual(set(target["platforms"]), {"linux"})

    def test_unavailable_target_does_not_attach_fallback_torchaudio(self):
        documentation = {"sources": {}, "products": []}
        snapshot = {
            "last_observed_at": "2026-08-07T00:00:00Z",
            "source": {"id": "stable", "channel": "stable", "platform": "windows", "url": "https://example.test/packages"},
            "gfx_targets": [{"gfx": "gfx942", "all_device_packages_available": False}],
            "packages": {
                "rocm-sdk-device-gfx942": [],
                "amd-torch-device-gfx942": [],
                "amd-torchvision-device-gfx942": [],
                "torchaudio": [{"version": "2.11.1+rocm10.2.0"}],
            },
        }

        target = build_compatibility_matrix(documentation, [snapshot])["targets"][0]
        channel = target["platforms"]["windows"]["package_channels"]["stable"]

        self.assertIsNone(channel["rocm_device_version"])
        self.assertIsNone(channel["torchaudio_version"])


if __name__ == "__main__":
    unittest.main()
