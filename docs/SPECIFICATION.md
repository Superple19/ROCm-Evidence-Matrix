# ROCm Evidence Matrix — Product Specification

> **Status**: Authoritative Specification (Source of Truth)  
> **Scope**: `rocm-evidence-matrix` (Observation & Immutable Catalog Publisher)

## 1. Purpose
`rocm-evidence-matrix` observes official AMD ROCm (TheRock) Python package indexes, official ROCm/TheRock documentation, and configured ComfyUI extension package sources, and publishes deterministic, integrity-verified catalog bundles that strictly separate observation facts, operational provenance, derived summaries, and unverified claims.

## 2. What Matrix Observes (In-Scope)
1. **AMD Official TheRock Simple Repository Indexes** (`stable.repo.amd.com/rocm/whl-next/`, `nightly.repo.amd.com/rocm/whl-next/`):
   - **100% of packages, versions, and artifacts** currently published on each configured index (no hardcoded package allowlists, no live-index truncation).
   - Standard PEP 503/592/658 metadata attributes (`data-requires-python`, `data-yanked`, `data-core-metadata`/`data-dist-info-metadata`, `#sha256`).
   - Multi-tag wheels (`packaging.utils.parse_wheel_filename`), sdists (`parse_sdist_filename`), and explicitly recorded unparseable entries.
2. **Official ROCm / TheRock Documentation**:
   - `SUPPORTED_GPUS.md`, `RELEASES.md`, `gpu-specs.rst`, `compatibility-matrix.html`, GitHub TheRock releases, `version.json`.
   - Raw target identifiers preserved verbatim alongside `target_kind` (`hardware_isa` vs `build_alias`).
3. **External Extension Sources**: PyPI JSON API sources declared in `config/sources.json`.
4. **Operational Provenance**: Collection run ID (`run_id`), raw upstream response SHA-256/ETag/Last-Modified (`source-responses.json`), snapshot SHA-256, and per-source collection status (`status.json`).

## 3. Non-Goals (Out-of-Scope)
- Generating package compatibility combinations (Cartesian products).
- Owning application installation policy (ComfyUI profiles live in `rocm-stack-manager`).
- Collecting Legacy ROCm / HIP SDK (pre-TheRock; preserved under tag `archive/v1-legacy-last`).
- Implementing a dependency resolver or HTTP Range ZIP metadata scraper.
- Promoting artifact observation to resolver, runtime, or hardware compatibility.

## 4. Acceptance Criteria (Maintenance Transition Gate)
1. Independent upstream audit (`scripts/audit_upstream_completeness.py`) reports 100% package discovery and 100% artifact parity (raw upstream ↔ snapshot ↔ `package-observations.json` ↔ final bundle) for both Stable and Nightly.
2. New packages, versions, compressed wheel tags, unparseable files, and new GPU targets (including hyphenated/aliased targets) are observed with **zero code changes**.
3. Partial collection failures propagate `unknown`/`failed` through `status.json` across offline `build`, `catalog`, and `bundle`.
4. Unit tests, architecture guardrails (`test_architecture.py`), data contract tests, `ruff`, `pyright`, `rocm-matrix check`, and `verify-bundle` all pass with 0 errors and 0 warnings.
5. Hardware/runtime verification remains explicitly `not_collected` when not executed on target AMD GPU hardware.
