import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from rocm_evidence_matrix.bundle import BundleError, build_bundle, verify_bundle
from rocm_evidence_matrix.catalog import write_catalog
from rocm_evidence_matrix.integration import build_compatibility_matrix
from scripts.seed_catalog_history import seed_history


class BundleTests(unittest.TestCase):
    def _root(self, directory):
        root = Path(directory)
        artifacts = [
            ("package_observations", "data/package-observations.json", 1),
            ("compatibility_matrix", "data/matrix.json", 2),
            ("documentation", "data/documentation.json", 2),
            ("version_history", "data/version-history.json", 2),
            ("extension_catalog", "data/extensions/catalog.json", 1),
            ("collection_status:therock", "data/therock/status.json", 1),
        ]
        (root / "data" / "extensions").mkdir(parents=True)
        (root / "schemas").mkdir()
        for _, path, schema_version in artifacts:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({"schema_version": schema_version, "path": path}), encoding="utf-8")
        (root / "data/therock/status.json").write_text(json.dumps({
            "schema_version": 1, "distribution_family": "therock",
            "started_at": "2026-09-07T00:00:00Z", "completed_at": "2026-09-07T00:00:00Z",
            "results": [],
        }), encoding="utf-8")
        documentation = {
            "schema_version": 2, "last_observed_at": "2026-09-07T00:00:00Z",
            "sources": {}, "products": [],
        }
        (root / "data/documentation.json").write_text(json.dumps(documentation), encoding="utf-8")
        (root / "data/matrix.json").write_text(
            json.dumps(build_compatibility_matrix(documentation, [])), encoding="utf-8"
        )
        write_catalog(root)
        for name in (
            "package-observations.schema.json",
            "compatibility-matrix-v2.schema.json",
            "documentation-snapshot-v2.schema.json",
            "version-history-v2.schema.json",
            "extension-catalog.schema.json",
        ):
            (root / "schemas" / name).write_text('{"type": "object"}', encoding="utf-8")
        schema = Path(__file__).resolve().parents[1] / "schemas" / "catalog-bundle-v2.schema.json"
        (root / "schemas" / schema.name).write_bytes(schema.read_bytes())
        return root

    def _bundle(self, root, output):
        return build_bundle(
            root,
            output,
            bundle_version="2026.09.07",
            matrix_commit="a" * 40,
            generated_at="2026-09-07T00:00:00Z",
        )

    def _rewrite(self, source, destination, transform):
        with (
            zipfile.ZipFile(source) as original,
            zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as rewritten,
        ):
            for name in original.namelist():
                content = original.read(name)
                if name == "manifest.json":
                    manifest = json.loads(content)
                    content = (json.dumps(transform(manifest), sort_keys=True, separators=(",", ":")) + "\n").encode()
                rewritten.writestr(name, content)

    def test_bundle_is_deterministic_and_verifies_digests(self):
        with TemporaryDirectory() as directory:
            root = self._root(directory)
            first = self._bundle(root, root / "first.zip")
            second = self._bundle(root, root / "second.zip")

            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(verify_bundle(first)["contract_version"], 2)

    def test_migration_rejects_seed_dropping_stable_history_before_writing(self):
        with TemporaryDirectory() as directory:
            root = self._root(directory)
            bundle = self._bundle(root, root / "bundle.zip")
            destination = root / "restore"
            baseline = {"packages": [{
                "id": "historical-record", "channel": "stable",
                "artifacts": [{"url": "https://example.test/retired.whl"}],
            }]}
            with self.assertRaisesRegex(ValueError, "omits Stable observations"):
                seed_history(bundle, destination, baseline=baseline)
            self.assertFalse(destination.exists())
            seed_history(bundle, destination, baseline={"packages": []})
            self.assertTrue((destination / "data/therock/status.json").is_file())

    def test_bundle_rejects_digest_mismatch(self):
        with TemporaryDirectory() as directory:
            root = self._root(directory)
            bundle = self._bundle(root, root / "bundle.zip")
            broken = root / "broken.zip"
            with zipfile.ZipFile(bundle) as original, zipfile.ZipFile(broken, "w") as rewritten:
                for name in original.namelist():
                    rewritten.writestr(name, b"tampered" if name == "data/matrix.json" else original.read(name))

            with self.assertRaises(BundleError):
                verify_bundle(broken)

    def test_bundle_rejects_path_traversal(self):
        with TemporaryDirectory() as directory:
            root = self._root(directory)
            bundle = self._bundle(root, root / "bundle.zip")
            broken = root / "broken.zip"

            def add_traversal(manifest):
                manifest["artifacts"][0]["path"] = "../escape.json"
                return manifest

            self._rewrite(bundle, broken, add_traversal)
            with self.assertRaises(BundleError):
                verify_bundle(broken)

    def test_bundle_rejects_noncanonical_member_alias(self):
        with TemporaryDirectory() as directory:
            root = self._root(directory)
            bundle = self._bundle(root, root / "bundle.zip")
            with zipfile.ZipFile(bundle, "a") as archive:
                archive.writestr("data//package-observations.json", "{}")
            with self.assertRaisesRegex(BundleError, "unsafe bundle path"):
                verify_bundle(bundle)

    def test_bundle_rejects_unknown_contract(self):
        with TemporaryDirectory() as directory:
            root = self._root(directory)
            bundle = self._bundle(root, root / "bundle.zip")
            broken = root / "broken.zip"

            def use_unknown_contract(manifest):
                manifest["contract_version"] = 99
                return manifest

            self._rewrite(bundle, broken, use_unknown_contract)
            with self.assertRaises(BundleError):
                verify_bundle(broken)


if __name__ == "__main__":
    unittest.main()
