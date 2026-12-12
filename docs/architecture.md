# ROCm Evidence Matrix — Architecture & Data Flow

## 1. Responsibility Boundary
- **Upstream (AMD / GitHub / PyPI)**: Publishes wheels, wheel `METADATA` (`Requires-Dist`, `Provides-Extra`), and official docs.
- **Matrix (`rocm-evidence-matrix`)**: Discovers all packages dynamically, parses with `packaging.utils`, binds raw responses + snapshots + collection status via `run_id`, normalizes observations, builds derived views, and publishes deterministic immutable bundles.
- **Manager (`rocm-stack-manager`)**: Consumes bundles, owns application policy (ComfyUI), invokes `pip` for resolution, stages with URL/filename/SHA-256 parity, manages ownership-reverified install and verified rollback, and runs target runtime probes.
- **`pip`**: Resolves dependencies via single `--index-url` and installs from hash-verified local wheelhouses.

## 2. End-to-End Data Flow
```
Upstream (AMD Simple Indexes, Docs, PyPI)
  └─> 1. Raw Cache & Run State (source_cache.py, source_adapter.py)
        outputs: .cache/sources/<sha256>, data/observations/source-responses.json,
                 data/therock/status.json (run_id + snapshot_sha256 + root_response_sha256)
  └─> 2. Standard Parsing (simple_index.py, documentation.py, version_history.py)
        uses: packaging.utils.parse_wheel_filename / parse_sdist_filename + PEP 503/592/658 attrs
  └─> 3. Full Live Observation (sources/therock/packages.py)
        outputs: data/therock/snapshots/*.json (100% of live Stable & Nightly indexes)
                 data/documentation.json (raw_target + target_kind)
  └─> 4. Normalization & History (collect.py, provenance.py, v2.py)
        live collection and offline normalization persist the same per-source bindings
        build reads status.json and validates snapshot SHA-256, run ID, and root response SHA-256
        outputs: data/package-observations.json (Stable append-only; Nightly rolling historical runs only)
  └─> 5. Derived Views (integration.py, v2.py, render.py, matrix_render.py)
        outputs: data/matrix.json, data/version-history.json, docs/generated/*.md
  └─> 6. Catalog & Immutable Bundle (v2.py, bundle.py, check.py, provenance.py)
        catalog, bundle, verification, and check validate the same source and artifact identities
        outputs: data/catalog.json, dist/rocm-matrix-catalog-YYYY.MM.DD.zip
```

## 3. Architectural Guardrails
Enforced by `tests/test_architecture.py`:
- Zero circular dependencies across `rocm_evidence_matrix` modules.
- Zero cross-module private (`_name`) imports.
- No new frameworks or custom dependency solvers.
