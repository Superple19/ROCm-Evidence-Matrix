import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from .bundle import build_bundle, verify_bundle
from .extension_catalog import rebuild_extension_catalog, render_extension_catalog
from .extension_sources import collect_extension_sources, rebuild_extension_catalog_from_sources
from .extensions import rebuild_extension_history, render_extension_history
from .integration import build_compatibility_matrix
from .matrix_render import write_compatibility_document
from .paths import EXTENSION_ARTIFACT_HISTORY, EXTENSION_CATALOG, EXTENSION_SNAPSHOTS, THEROCK_SNAPSHOTS, THEROCK_STATUS
from .persistence import atomic_write_json, atomic_write_text
from .render import write_rendered_document
from .source_adapter import collection_status, run_source_adapter, utc_now
from .source_cache import CachedSourceReader, SourceCache
from .sources.therock import collect_documentation_sources, collect_source
from .v2 import (
    build_package_observations,
    build_v2_documentation,
    build_v2_matrix,
    build_v2_version_history,
    write_v2_catalog,
)
from .validation import (
    validate_collection_status,
    validate_extension_catalog,
    validate_package_observations,
    validate_snapshot,
    validate_v2_compatibility_matrix,
    validate_v2_documentation_snapshot,
    validate_v2_version_history,
)
from .version_history import collect_therock_version_history, render_version_history


USER_AGENT = "rocm-evidence-matrix/0.2 (+https://github.com/Superple19/rocm-evidence-matrix)"


def fetch_text(url, timeout):
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json, application/json;q=0.9, text/html;q=0.8"})
    with urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def memoized_reader(reader):
    responses = {}

    def read(url):
        if url not in responses:
            responses[url] = reader(url)
        return responses[url]

    return read


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported source configuration schema")
    return config


def write_snapshot(snapshot, path):
    validate_snapshot(snapshot)
    write_json(snapshot, path)


def write_json(value, path):
    atomic_write_json(value, path)


def add_config_path(parser):
    parser.add_argument("--config", default="config/sources.json")


def add_cache_paths(parser):
    parser.add_argument("--cache-dir", default=".cache/sources")
    parser.add_argument("--source-manifest", default="data/observations/source-manifest.json")


def add_auxiliary_paths(parser):
    parser.add_argument("--extension-history-output", default="data/extension-history.json")
    parser.add_argument("--extension-catalog-output", default=EXTENSION_CATALOG)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Collect and build platform-aware ROCm compatibility evidence.")
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser("collect", help="Collect one distribution family from official sources.")
    families = collect_parser.add_subparsers(dest="family", required=True)

    therock = families.add_parser("therock", help="Collect TheRock documentation and package indexes.")
    add_config_path(therock)
    add_cache_paths(therock)
    add_auxiliary_paths(therock)
    therock.add_argument("--output-dir", default=THEROCK_SNAPSHOTS)
    therock.add_argument("--documentation-output", default="data/documentation.json")
    therock.add_argument("--observations-output", default="data/package-observations.json")
    therock.add_argument("--version-history-output", default="data/version-history.json")
    therock.add_argument("--status-output", default=THEROCK_STATUS)
    therock.add_argument("--source", action="append", dest="sources", help="Collect only the named package source. Repeat to select multiple sources.")
    therock.add_argument("--timeout", type=int, default=20)
    therock.add_argument("--workers", type=int, default=8)

    extensions = families.add_parser("extensions", help="Collect external ComfyUI extension package artifacts.")
    add_config_path(extensions)
    add_cache_paths(extensions)
    extensions.add_argument("--output-dir", default=EXTENSION_SNAPSHOTS)
    extensions.add_argument("--catalog-output", default=EXTENSION_CATALOG)
    extensions.add_argument("--history-output", default=EXTENSION_ARTIFACT_HISTORY)
    extensions.add_argument("--status-output", default="data/extensions/status.json")
    extensions.add_argument("--source", action="append", dest="sources", help="Collect only the named extension source. Repeat to select multiple sources.")
    extensions.add_argument("--timeout", type=int, default=20)

    normalize_parser = commands.add_parser("normalize", help="Rebuild normalized evidence from cached source responses without network access.")
    normalizers = normalize_parser.add_subparsers(dest="family", required=True)

    normalize_therock = normalizers.add_parser("therock", help="Normalize cached TheRock documentation and package indexes.")
    add_config_path(normalize_therock)
    add_cache_paths(normalize_therock)
    add_auxiliary_paths(normalize_therock)
    normalize_therock.add_argument("--output-dir", default=THEROCK_SNAPSHOTS)
    normalize_therock.add_argument("--documentation-output", default="data/documentation.json")
    normalize_therock.add_argument("--observations-output", default="data/package-observations.json")
    normalize_therock.add_argument("--version-history-output", default="data/version-history.json")
    normalize_therock.add_argument("--source", action="append", dest="sources", help="Normalize only the named package source. Repeat to select multiple sources.")
    normalize_therock.add_argument("--workers", type=int, default=8)

    normalize_extensions = normalizers.add_parser("extensions", help="Normalize cached external extension sources without network access.")
    add_config_path(normalize_extensions)
    add_cache_paths(normalize_extensions)
    add_auxiliary_paths(normalize_extensions)
    normalize_extensions.add_argument("--output-dir", default=EXTENSION_SNAPSHOTS)
    normalize_extensions.add_argument("--catalog-output", default=EXTENSION_CATALOG)
    normalize_extensions.add_argument("--history-output", default=EXTENSION_ARTIFACT_HISTORY)

    integrate = commands.add_parser("integrate", help="Build the integrated matrix from normalized evidence without network access.")
    integrate.add_argument("--output-dir", default=THEROCK_SNAPSHOTS)
    integrate.add_argument("--documentation-output", default="data/documentation.json")
    integrate.add_argument("--matrix-output", default="data/matrix.json")
    integrate.add_argument("--status-output", default=THEROCK_STATUS)

    render = commands.add_parser("render", help="Render documentation from normalized and integrated data without network access.")
    render.add_argument("--output-dir", default=THEROCK_SNAPSHOTS)
    render.add_argument("--version-history-output", default="data/version-history.json")
    render.add_argument("--matrix-output", default="data/matrix.json")
    render.add_argument("--docs-output", default="docs/generated/package-availability.md")
    render.add_argument("--matrix-docs-output", default="docs/generated/compatibility-matrix.md")
    render.add_argument("--version-history-docs-output", default="docs/generated/version-history.md")
    add_auxiliary_paths(render)

    build = commands.add_parser("build", help="Build Contract v2 JSON and Markdown from collected data without network access.")
    build.add_argument("--output-dir", default=THEROCK_SNAPSHOTS)
    build.add_argument("--documentation-output", default="data/documentation.json")
    build.add_argument("--observations-output", default="data/package-observations.json")
    build.add_argument("--version-history-output", default="data/version-history.json")
    build.add_argument("--docs-output", default="docs/generated/package-availability.md")
    build.add_argument("--matrix-output", default="data/matrix.json")
    build.add_argument("--matrix-docs-output", default="docs/generated/compatibility-matrix.md")
    build.add_argument("--version-history-docs-output", default="docs/generated/version-history.md")
    build.add_argument("--status-output", default=THEROCK_STATUS)
    add_auxiliary_paths(build)

    catalog = commands.add_parser("catalog", help="Write the machine-readable Contract v2 artifact catalog without network access.")
    catalog.add_argument("--root", default=".")
    catalog.add_argument("--output", default="data/catalog.json")

    bundle = commands.add_parser("bundle", help="Build a deterministic immutable Contract v2 catalog bundle without network access.")
    bundle.add_argument("--root", default=".")
    bundle.add_argument("--output", required=True)
    bundle.add_argument("--bundle-version")
    bundle.add_argument("--matrix-commit")
    bundle.add_argument("--generated-at")
    bundle.add_argument("--manager-min", default="0.2.0")
    bundle.add_argument("--contract-version", type=int, choices=(2,), default=2)

    verify = commands.add_parser("verify-bundle", help="Verify a catalog bundle manifest, paths, and artifact digests.")
    verify.add_argument("bundle_path")

    check = commands.add_parser("check", help="Validate committed evidence and generated documentation without network access.")
    check.add_argument("--root", default=".")
    return parser.parse_args(argv)


def read_json(path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_required_json(path) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def write_status(family, started_at, results, path, *, run_id=None):
    status = collection_status(family, started_at, results, run_id=run_id)
    validate_collection_status(status)
    write_json(status, path)
    return status


def _canonical_file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _status_provenance_for_snapshots(
    status_doc: dict | None,
    snapshot_paths: list[Path],
    package_snapshots: list[dict],
) -> tuple[set[str], set[str], dict[str, dict]]:
    """Fail-closed provenance derivation from persisted status.json with mandatory snapshot SHA-256 check."""

    snap_by_source_id: dict[str, tuple[Path, dict]] = {}
    for path, snap in zip(snapshot_paths, package_snapshots):
        src_id = snap.get("source", {}).get("id")
        if src_id:
            snap_by_source_id[src_id] = (path, snap)

    if not isinstance(status_doc, dict) or not isinstance(status_doc.get("results"), list):
        return set(), {f"packages-{src_id}" for src_id in snap_by_source_id}, {}

    passed_ids: set[str] = set()
    failed_ids: set[str] = set()
    provenance: dict[str, dict] = {}
    known_snapshot_ids = set(snap_by_source_id)
    status_by_id = {
        item.get("source_id"): item
        for item in status_doc["results"]
        if isinstance(item, dict) and isinstance(item.get("source_id"), str)
    }

    for src_id, (path, snap) in snap_by_source_id.items():
        sid = f"packages-{src_id}"
        entry = status_by_id.get(src_id)
        if entry is None or entry.get("status") != "passed":
            failed_ids.add(sid)
            continue
        recorded_sha = entry.get("snapshot_sha256")
        actual_sha = _canonical_file_sha256(path)
        if not isinstance(recorded_sha, str) or not recorded_sha or recorded_sha != actual_sha:
            failed_ids.add(sid)
            continue
        passed_ids.add(sid)
        provenance[sid] = {
            "run_id": entry.get("run_id") or status_doc.get("run_id") or snap.get("run_id"),
            "snapshot_path": entry.get("snapshot_path") or path.as_posix(),
            "snapshot_sha256": actual_sha,
            "root_response_sha256": entry.get("root_response_sha256") or snap.get("root_response_sha256"),
        }

    # Also propagate failed package sources whose snapshot does not exist on disk yet.
    for src_id, entry in status_by_id.items():
        if src_id in known_snapshot_ids:
            continue
        if entry.get("status") == "failed" and (entry.get("snapshot_path") or str(entry.get("url", "")).endswith("/whl-next/")):
            failed_ids.add(f"packages-{src_id}")

    return passed_ids, failed_ids, provenance


def auxiliary_paths(args):
    output_dir = Path(getattr(args, "output_dir", THEROCK_SNAPSHOTS))
    default_dir = output_dir.parent
    extension_path = getattr(args, "extension_history_output", None) or default_dir / "extension-history.json"
    return Path(extension_path)


def normalize_therock_sources(args, config, source_reader, observed_at, status_output=None):
    source_reader = memoized_reader(source_reader)
    started_at = utc_now()
    run_id = f"therock-{started_at}"
    existing_documentation = read_json(args.documentation_output)
    documentation, results = collect_documentation_sources(
        config["documentation_sources"],
        source_reader,
        existing=existing_documentation,
        observed_at=observed_at,
    )
    documentation_v2 = build_v2_documentation(documentation)
    if any(result["status"] == "passed" for result in results):
        validate_v2_documentation_snapshot(documentation_v2)
        write_json(documentation_v2, args.documentation_output)
        print(f"Wrote {args.documentation_output}")
    for result in results:
        if result["status"] == "failed":
            print(f"Failed {result['source_id']}: {result['error']}")

    selected = set(args.sources or [])
    sources = [
        source
        for source in config["artifact_sources"]
        if (not selected or source["id"] in selected) and (source.get("enabled", True) or source["id"] in selected)
    ]
    missing = selected - {source["id"] for source in sources}
    if missing:
        raise SystemExit(f"Unknown sources: {', '.join(sorted(missing))}")

    output_dir = Path(args.output_dir)
    successful_sources = []
    failed_sources = []
    source_provenance: dict[str, dict] = {}
    for source in sources:
        print(f"Processing {source['id']} from {source['url']}")
        collected, result = run_source_adapter(
            source,
            lambda source=source: collect_source(
                source,
                timeout=getattr(args, "timeout", 20),
                workers=args.workers,
                framework_compatibility=documentation_v2["framework_compatibility"],
                fetch=source_reader,
                observed_at=observed_at,
                run_id=run_id,
            ),
        )
        result["run_id"] = run_id
        if collected is None:
            results.append(result)
            failed_sources.append(source)
            print(f"Failed {source['id']}: {result['error']}")
            continue
        snapshot, _observations = collected
        snapshot_path = output_dir / f"{source['id']}.json"
        write_snapshot(snapshot, snapshot_path)
        snap_sha = _canonical_file_sha256(snapshot_path)
        result["snapshot_path"] = snapshot_path.as_posix()
        result["snapshot_sha256"] = snap_sha
        if snapshot.get("root_response_sha256"):
            result["root_response_sha256"] = snapshot["root_response_sha256"]
        results.append(result)
        successful_sources.append(source)
        source_provenance[f"packages-{source['id']}"] = {
            "run_id": run_id,
            "snapshot_path": snapshot_path.as_posix(),
            "snapshot_sha256": snap_sha,
            "root_response_sha256": snapshot.get("root_response_sha256"),
        }
        print(f"Wrote {snapshot_path}")

    observations = None
    observations_path = Path(getattr(args, "observations_output", "data/package-observations.json"))
    if successful_sources or failed_sources:
        package_snapshots = []
        if output_dir.is_dir() and any(output_dir.glob("*.json")):
            _, raw_snapshots = load_package_snapshots(output_dir)
            package_snapshots = [snap for snap in raw_snapshots if snap is not None]
        passed_source_ids = {f"packages-{source['id']}" for source in successful_sources}
        failed_source_ids = {f"packages-{source['id']}" for source in failed_sources}
        obs_time = max((snapshot["last_observed_at"] for snapshot in package_snapshots), default=observed_at)
        observations = build_package_observations(
            read_json(observations_path),
            package_snapshots,
            passed_source_ids,
            obs_time,
            failed_source_ids=failed_source_ids,
            source_provenance=source_provenance,
        )
        validate_package_observations(observations)
        write_json(observations, observations_path)
        print(f"Wrote {observations_path}")

    version_config = config.get("version_history_sources", {}).get("therock")
    if version_config:
        version_history_path = getattr(args, "version_history_output", "data/version-history.json")
        current_status = {
            "windows": documentation_v2.get("platforms", {}).get("windows", {}).get("therock_status", []),
            "linux": documentation_v2.get("platforms", {}).get("linux", {}).get("therock_status", []),
        }
        version_history, version_results = collect_therock_version_history(
            version_config,
            source_reader,
            current_status,
            existing=read_json(version_history_path),
            observed_at=observed_at,
        )
        results.extend(version_results)
        if any(result["status"] == "passed" for result in version_results):
            vh_v2 = build_v2_version_history(
                version_history,
                package_observations=observations or read_json(observations_path),
            )
            validate_v2_version_history(vh_v2)
            write_json(vh_v2, version_history_path)
            print(f"Wrote {version_history_path}")

    if successful_sources:
        extension_path = auxiliary_paths(args)
        rebuild_extension_history(args.output_dir, extension_path, observed_at, read_json, write_json)
        extension_catalog_output = getattr(args, "extension_catalog_output", None)
        if extension_catalog_output is None:
            extension_catalog_output = str(Path(args.output_dir).parent / "extensions" / "catalog.json")
        extension_catalog = rebuild_extension_catalog(
            args.output_dir,
            extension_catalog_output,
            observed_at,
            read_json,
            extension_snapshot_dir=Path(extension_catalog_output).parent / "snapshots",
            history_path=Path(extension_catalog_output).parent / "history.json",
        )
        validate_extension_catalog(extension_catalog)
        print(f"Wrote {extension_path}")
        print(f"Wrote {extension_catalog_output}")

    if status_output:
        status = write_status("therock", started_at, results, status_output, run_id=run_id)
        print(f"Wrote {status_output}")
        results = status["results"]
    return all(result["status"] == "passed" for result in results)


def collect_therock(args, config):
    source_cache = SourceCache(args.cache_dir, args.source_manifest, args.timeout)
    success = normalize_therock_sources(args, config, source_cache, source_cache.generated_at, args.status_output)
    source_cache.write_manifest()
    print(f"Wrote {args.source_manifest}")
    return success


def collect_extensions(args, config):
    sources = config.get("extension_sources", [])
    selected = set(args.sources or [])
    unknown = selected - {source["id"] for source in sources}
    if unknown:
        raise SystemExit(f"Unknown extension sources: {', '.join(sorted(unknown))}")
    sources = [source for source in sources if source.get("enabled", True) or source["id"] in selected]
    source_cache = SourceCache(args.cache_dir, args.source_manifest, args.timeout)
    started_at = utc_now()
    results = collect_extension_sources(sources, source_cache, args.output_dir, source_cache.generated_at)
    for result in results:
        if result["status"] == "failed":
            print(f"Failed {result['source_id']}: {result['error']}")
        else:
            print(f"Collected {result['source_id']}: {result['artifact_count']} artifacts")
    status_results = [
        {
            "source_id": result["source_id"],
            "status": result["status"],
            "error": result["error"],
            **({"details": result["details"]} if result.get("details") else {}),
        }
        for result in results
    ]
    write_status("external", started_at, status_results, args.status_output)
    print(f"Wrote {args.status_output}")
    document = rebuild_extension_catalog_from_sources(
        args.output_dir,
        args.catalog_output,
        source_cache.generated_at,
        read_json,
        history_path=args.history_output,
    )
    validate_extension_catalog(document)
    print(f"Wrote {args.catalog_output}")
    source_cache.write_manifest()
    print(f"Wrote {args.source_manifest}")
    return all(result["status"] == "passed" for result in results)


def normalize_extensions(args, config):
    sources = config.get("extension_sources", [])
    source_reader = CachedSourceReader(args.cache_dir, args.source_manifest)
    urls = [source["url"] for source in sources if source.get("enabled", True)]
    observed_at = source_reader.latest_observed_at(urls)
    results = collect_extension_sources(
        [source for source in sources if source.get("enabled", True)],
        source_reader,
        args.output_dir,
        observed_at,
    )
    document = rebuild_extension_catalog_from_sources(
        args.output_dir,
        args.catalog_output,
        observed_at,
        read_json,
        history_path=args.history_output,
    )
    validate_extension_catalog(document)
    print(f"Wrote {args.catalog_output}")
    return all(result["status"] == "passed" for result in results)


def normalize_therock(args, config):
    source_reader = CachedSourceReader(args.cache_dir, args.source_manifest)
    selected = set(args.sources or [])
    artifact_sources = [
        source
        for source in config["artifact_sources"]
        if (not selected or source["id"] in selected) and (source.get("enabled", True) or source["id"] in selected)
    ]
    doc_urls = [source["url"] for source in config["documentation_sources"]]
    version_sources = config.get("version_history_sources", {}).get("therock")
    if version_sources:
        doc_urls.extend(
            (
                version_sources["releases"]["url"],
                version_sources["version"]["url"],
                version_sources["current_support"]["url"],
            )
        )
    observed_at = source_reader.latest_observed_at(doc_urls, [source["url"] for source in artifact_sources])
    return normalize_therock_sources(args, config, source_reader, observed_at)


def load_package_snapshots(output_dir):
    snapshot_paths = []
    for path in sorted(Path(output_dir).glob("*.json")):
        snapshot = read_required_json(path)
        if snapshot.get("source", {}).get("enabled", True) is False:
            continue
        snapshot_paths.append(path)
    if not snapshot_paths:
        raise SystemExit("Package snapshots are required")
    package_snapshots = [read_json(path) for path in snapshot_paths]
    for snapshot in package_snapshots:
        validate_snapshot(snapshot)
    return snapshot_paths, package_snapshots


def integrate_outputs(args):
    documentation = read_json(args.documentation_output)
    if documentation is None:
        raise SystemExit("Normalized documentation evidence is required before integration")
    documentation_v2 = build_v2_documentation(documentation)
    validate_v2_documentation_snapshot(documentation_v2)
    snapshot_paths, raw_snapshots = load_package_snapshots(args.output_dir)
    package_snapshots = [snap for snap in raw_snapshots if snap is not None]
    status_path = Path(getattr(args, "status_output", THEROCK_STATUS))
    passed_source_ids, _, _ = _status_provenance_for_snapshots(
        read_json(status_path), snapshot_paths, package_snapshots
    )
    verified_snapshots = [
        snap for snap in package_snapshots if f"packages-{snap['source']['id']}" in passed_source_ids
    ]
    matrix = build_v2_matrix(build_compatibility_matrix(documentation_v2, verified_snapshots))
    validate_v2_compatibility_matrix(matrix)
    write_json(matrix, args.matrix_output)
    print(f"Wrote {args.matrix_output}")


def render_outputs(args):
    matrix = read_json(args.matrix_output)
    version_history = read_json(args.version_history_output)
    if matrix is None or version_history is None:
        raise SystemExit("Integrated matrix and version history are required before rendering")
    validate_v2_compatibility_matrix(matrix)
    validate_v2_version_history(version_history)
    snapshot_paths, _ = load_package_snapshots(args.output_dir)
    extension_path = auxiliary_paths(args)
    extension_history = read_json(extension_path) or {"schema_version": 1, "generated_at": matrix["generated_at"], "sources": {}, "extensions": []}
    extension_catalog_output = getattr(args, "extension_catalog_output", None)
    if extension_catalog_output is None:
        extension_catalog_output = str(Path(args.output_dir).parent / "extensions" / "catalog.json")
    extension_catalog = read_json(extension_catalog_output) or {"schema_version": 1, "generated_at": matrix["generated_at"], "sources": {}, "extensions": []}

    write_rendered_document(snapshot_paths, args.docs_output)
    write_compatibility_document(matrix, args.matrix_docs_output)
    version_history_path = Path(args.version_history_docs_output)
    version_history_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(version_history_path, render_version_history(version_history))
    atomic_write_text("docs/generated/extension-history.md", render_extension_history(extension_history))
    atomic_write_text("docs/generated/extension-catalog.md", render_extension_catalog(extension_catalog))
    validate_extension_catalog(extension_catalog)
    for path in (
        args.docs_output,
        args.matrix_docs_output,
        args.version_history_docs_output,
        "docs/generated/extension-history.md",
        "docs/generated/extension-catalog.md",
    ):
        print(f"Wrote {path}")


def build_outputs(args):
    integrate_outputs(args)
    snapshot_paths, raw_snapshots = load_package_snapshots(args.output_dir)
    package_snapshots = [snap for snap in raw_snapshots if snap is not None]
    snapshot_times = [snap["last_observed_at"] for snap in package_snapshots]
    observed_at = max(snapshot_times) if snapshot_times else utc_now()

    status_path = Path(getattr(args, "status_output", THEROCK_STATUS))
    status_doc = read_json(status_path)
    passed_source_ids, failed_source_ids, source_provenance = _status_provenance_for_snapshots(
        status_doc, snapshot_paths, package_snapshots
    )
    obs_path = Path(getattr(args, "observations_output", Path(args.matrix_output).parent / "package-observations.json"))
    observations = build_package_observations(
        read_json(obs_path),
        package_snapshots,
        passed_source_ids,
        observed_at,
        failed_source_ids=failed_source_ids,
        source_provenance=source_provenance,
    )
    validate_package_observations(observations)
    write_json(observations, obs_path)
    print(f"Wrote {obs_path}")

    extension_path = auxiliary_paths(args)
    rebuild_extension_history(args.output_dir, extension_path, observed_at, read_json, write_json)
    extension_catalog_output = getattr(args, "extension_catalog_output", None)
    if extension_catalog_output is None:
        extension_catalog_output = str(Path(args.output_dir).parent / "extensions" / "catalog.json")
    extension_catalog = rebuild_extension_catalog(
        args.output_dir,
        extension_catalog_output,
        observed_at,
        read_json,
        extension_snapshot_dir=Path(extension_catalog_output).parent / "snapshots",
        history_path=Path(extension_catalog_output).parent / "history.json",
    )
    validate_extension_catalog(extension_catalog)

    version_history = read_json(args.version_history_output)
    if version_history is not None:
        vh_v2 = build_v2_version_history(version_history, package_observations=observations)
        validate_v2_version_history(vh_v2)
        write_json(vh_v2, args.version_history_output)
        print(f"Updated {args.version_history_output} with package observations")

    render_outputs(args)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "build":
        build_outputs(args)
        return
    if args.command == "catalog":
        print(f"Wrote {write_v2_catalog(args.root, args.output)}")
        return
    if args.command == "bundle":
        print(
            f"Wrote {build_bundle(args.root, args.output, bundle_version=args.bundle_version, matrix_commit=args.matrix_commit, generated_at=args.generated_at, manager_min=args.manager_min, contract_version=args.contract_version)}"
        )
        return
    if args.command == "verify-bundle":
        manifest = verify_bundle(args.bundle_path)
        print(f"BUNDLE VERIFIED: {manifest['bundle_version']} contract {manifest['contract_version']}")
        return
    if args.command == "check":
        from .check import run_check

        run_check(args.root)
        return
    if args.command == "integrate":
        integrate_outputs(args)
        return
    if args.command == "render":
        render_outputs(args)
        return
    config = load_config(args.config)
    if args.command == "collect":
        if args.family == "therock":
            success = collect_therock(args, config)
        else:
            success = collect_extensions(args, config)
    else:
        if args.family == "therock":
            success = normalize_therock(args, config)
        else:
            success = normalize_extensions(args, config)
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
