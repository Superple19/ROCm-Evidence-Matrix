# ROCm Evidence Matrix — Data Contract & Invariants

## 1. Contract Versioning Policy
- **Additive, backward-compatible changes** (new optional fields that do not break existing required fields or artifact types) increment the individual artifact schema or remain within the current bundle contract version.
- **Breaking schema changes** (renaming/removing required fields, changing field types such as single tag string to required tag lists, or introducing breaking artifact shapes) **MUST increment `contract_version`** (e.g., `2 -> 3`) and update `manager_compatibility.min` in the bundle manifest so older Managers fail closed cleanly.

## 2. Distribution & Raw Evidence Retention Policy
- **Git Repository**: Tracks source code, specifications (`docs/SPECIFICATION.md`, `docs/architecture.md`, `docs/CONTRACT.md`), JSON Schemas, `config/sources.json`, CI workflows, tests, and audit scripts. Generated observation datasets (`data/`, `docs/generated/`) are **not** committed to Git (uncompressed full-index JSON exceeds GitHub's 100 MiB file limit).
- **GitHub Releases**: Immutable `ZIP_DEFLATED` catalog bundles (`dist/rocm-matrix-catalog-YYYY.MM.DD.zip`) are published as GitHub Release assets. On later runs, the publisher restores the most recent published Contract v2 catalog.
- **First Contract v2 publication**: Attach the verified v2 seed ZIP to a Release with a non-catalog tag, then dispatch the publisher on `main` with its exact `bootstrap_tag`, `bootstrap_asset`, and `bootstrap_sha256`. The publisher also requires the seed digest pinned in `scripts/seed_catalog_history.py`. That exact ZIP was checked against all 1,357 Stable records and 5,027 Stable artifact identities in the last Git-tracked Contract v2 dataset. If the preceding catalog release uses Contract v1, the publisher validates the v1 Stable snapshot and history digests and carries its Stable wheel URLs forward as historical observations with `unknown` availability. This supports the transition from [`catalog-2026.12.11`](https://github.com/Superple19/ROCm-Evidence-Matrix/releases/tag/catalog-2026.12.11).
- **Dry run**: Dispatch `catalog-publisher.yml` with `publish=false` and the same seed inputs. After the workflow validates the rebuilt bundle, dispatch with `publish=true` on `main`. A feature-branch push alone leaves the publication gate closed.
- **Raw Evidence Retention**: `data/observations/source-responses.json` (packaged inside every Release bundle) records every fetched URL's `sha256`, `etag`, `last_modified`, `observed_at`, and `encoding`. Raw response bodies under `.cache/sources/<sha256>` are uploaded as a GitHub Actions workflow artifact alongside each published Release bundle so responses remain independently verifiable after CI completes.

After the workflow change is merged into `main`, register the local v2 seed
under a non-catalog Release tag and run the publication dry run:

```powershell
$seed = "dist/rocm-matrix-catalog-2026.12.11.zip"
$tag = "v2-migration-seed"
$asset = Split-Path -Leaf $seed
$sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $seed).Hash.ToLowerInvariant()
gh release create $tag $seed --target main --prerelease --title "Contract v2 migration seed" --notes "Verified bootstrap input for the first Contract v2 catalog."
gh workflow run catalog-publisher.yml --ref main -f publish=false -f "bootstrap_tag=$tag" -f "bootstrap_asset=$asset" -f "bootstrap_sha256=$sha"
```

After the dry run passes, use the same workflow inputs with `publish=true`.
Later runs discover the published v2 catalog automatically.

## 3. Collection Run Binding (`run_id`)
- Every collection run assigns a `run_id` recorded in `data/therock/status.json`, each written snapshot (`data/therock/snapshots/<id>.json`), and links `snapshot_sha256` and `root_response_sha256`.
- Live collection and offline normalization write the same per-source status and snapshot bindings. A source-limited run retains status entries for untouched sources, and each entry binds its own run ID.
- `build` derives availability from the per-source binding in `status.json`. `catalog`, `bundle`, `verify-bundle`, and `check` enforce the same binding and require the published observations and matrix to match it. A recorded failed source can retain observations with `unknown` availability.

## 4. Artifact Observation Model
- **Dynamic Discovery**: Every package linked from a configured Simple index is collected (no hardcoded `BASE_PACKAGES` allowlist).
- **Standard Parsing**:
  - `wheel`: parsed via `packaging.utils.parse_wheel_filename`; preserves full multi-tag arrays (`python_tags`, `abi_tags`, `platform_tags`) plus canonical primary tags (`python_tag`, `abi_tag`, `platform_tag`) and `build_tag`.
  - `sdist`: parsed via `packaging.utils.parse_sdist_filename`.
  - `unparseable`: explicitly preserved with `filename`, `url`, and `parse_error` (never silently dropped).
  - Simple Repository API attributes preserved on every artifact: `requires_python`, `yanked`, `core_metadata`, `sha256`.
  - Non-PEP-440 versions are never silently coerced to `0+invalid`.

## 5. Retention & Availability Invariants
- **Stable (`retention: "forever"`)**: 100% live-index observation; append-only history. Previously observed `active` artifacts genuinely absent from a `passed` full-index collection become `availability: "unavailable"`. Pre-`whl-next` records remain `record_kind: "historical"`, `availability: "unknown"`.
- **Nightly (`retention: "rolling"`)**: **100% live-index observation** (never truncated to `latest_artifacts`). Rolling applies strictly to replacing prior collection runs when the new run succeeds; on failure, prior records are preserved with `availability: "unknown"`.
- **`availability` Semantics**:
  - `available`: observed in latest `passed` run whose `snapshot_sha256` matches `status.json`.
  - `unavailable`: `active` record absent from a `passed` full-index collection of its own source.
  - `unknown`: source `failed`, status/snapshot mismatch, uncollected, or `historical` record.
- **`is_latest`**: PEP 440 maximum among `availability == "available"` records only; display hint only, never restricts selection.
- **Target Identifiers**: Official docs preserve `raw_target` verbatim and classify `target_kind` (`hardware_isa` vs `build_alias`).
