# ROCm Evidence Matrix

ROCm Evidence Matrix is an unofficial, community-maintained catalog of package
observations and documentation for ROCm on Windows and Linux. It collects all
published packages, versions, and artifacts for the configured TheRock Stable
and Nightly indexes. Stable history is append-only. Nightly retains the entire
current index and replaces the previous successful run when collection succeeds.

The Matrix publishes upstream observations and documented support separately.
Dependency resolution, installation, runtime checks, and hardware testing are
performed locally by consumers such as ROCm Stack Manager. See the
[product specification](docs/SPECIFICATION.md), [data contract](docs/CONTRACT.md),
[architecture](docs/architecture.md), and [sources](docs/sources.md).
Legacy ROCm and HIP SDK evidence is preserved in the archive tag
`archive/v1-legacy-last`.

The collector reads configured public sources. Local diagnostics, credentials,
and GPU results stay outside the published catalog.

## Development environment

Install `uv`, then synchronize the repository environment from `pyproject.toml`
and the committed `uv.lock`:

```powershell
uv sync
uv run rocm-matrix --help
```

For Python development and the full quality toolset:

```powershell
uv sync --extra dev
```

`uv` manages the repository-local `.venv` and keeps dependency resolution in
`uv.lock`. The collector does not install ROCm, PyTorch, or other
target-environment packages into the project environment.

## Collect and rebuild

```powershell
uv run --locked rocm-matrix collect therock
uv run --locked rocm-matrix collect extensions
uv run --locked rocm-matrix build
uv run --locked rocm-matrix catalog
uv run --locked rocm-matrix check
```

To rebuild from cached responses, replace the collection commands with
`normalize therock` and `normalize extensions`, then run the same downstream
commands. To collect one complete package source, pass `--source nightly` to
`collect therock`. Failed sources retain prior observations with `unknown`
availability, and their failures are recorded in `data/therock/status.json`.

Raw response bytes are cached under `.cache/sources/<sha256>`. The
`data/observations/source-manifest.json` records response hashes, validator
headers, and observation times. Generated JSON is written to `data/` and
Markdown to `docs/generated/`. Git tracks the code, schemas, and publication
workflow. GitHub Releases distribute the generated JSON in catalog ZIPs.

## Immutable catalog bundles

After building the catalog, choose a bundle version in `YYYY.MM.DD` format:

```powershell
$version = "YYYY.MM.DD"
$bundle = "dist/rocm-matrix-catalog-$version.zip"
uv run --locked rocm-matrix bundle --output $bundle --bundle-version $version
uv run --locked rocm-matrix verify-bundle $bundle
```

Contract v2 bundles contain the manifest, catalog, evidence, and schemas.
Consumers should use a pinned Release ZIP. See the
[consumer contract](docs/consumer-contract.md) and
[release transition notes](docs/CONTRACT.md#2-distribution--raw-evidence-retention-policy)
for the transition from the published Contract v1 assets.

## Development quality checks

Install and enable the `prek` commit-message hook once per checkout:

```powershell
uv sync --extra dev
uv run prek install --force
```

Commit messages require a Conventional Commit subject, one blank separator
line, and consecutive `-` body bullets.

Run the required lint check and the advisory analyses separately:

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run deptry .
uv run vulture rocm_evidence_matrix tests --min-confidence 100
```

`ruff check` and `pyright` are required CI gates. Formatting, dependency
analysis, and dead-code analysis remain advisory. Do not
run `ruff format --fix` across the repository as part of a functional change;
formatting cleanup must be reviewed as a separate diff. Vulture findings may
be false positives for CLI entry points, dynamic adapters, and data-driven
imports, so they require manual review before deleting code. These tools are
development-only and are not installed for users who install the runtime
package without the `dev` extra. Import Linter remains intentionally deferred;
it can be added later without changing runtime code.

## Run tests

```powershell
uv run --locked python -m unittest discover -s tests -v
```
