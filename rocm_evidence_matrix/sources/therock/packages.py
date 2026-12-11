"""TheRock package-index collection adapter."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from urllib.request import Request, urlopen

from ...simple_index import (
    discover_gfx_targets,
    discover_packages,
    package_names_for_target,
    parse_package_artifacts_with_unparseable,
)


DEVICE_ALIAS_PREFIXES = ("amd-torch-device-", "amd-torchvision-device-")
USER_AGENT = "rocm-evidence-matrix/0.2 (+https://github.com/Superple19/rocm-evidence-matrix)"


def fetch_text(url, timeout):
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html, application/xhtml+xml;q=0.9"})
    with urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def package_url(index_url, package_name):
    return index_url.rstrip("/") + "/" + package_name + "/"


def collect_source(
    source,
    timeout=20,
    workers=8,
    requested_gfx=(),
    framework_compatibility=(),
    fetch=None,
    observed_at=None,
    run_id=None,
):
    """Collect 100% of packages currently published on one TheRock Simple index."""
    platform = source.get("platform")
    if platform not in {"windows", "linux"}:
        raise ValueError(f"Source {source.get('id', 'unknown')} requires an explicit Windows or Linux platform")
    fetch = fetch or (lambda url: fetch_text(url, timeout))
    index_url = source["url"]
    root_html = fetch(index_url)
    root_response_sha256 = hashlib.sha256(root_html.encode("utf-8")).hexdigest()
    available_packages = discover_packages(root_html, index_url)
    available_set = set(available_packages)
    discovered_gfx = discover_gfx_targets(available_packages)

    if requested_gfx:
        unknown = sorted(set(requested_gfx) - set(discovered_gfx))
        if unknown:
            raise ValueError(f"Source {source['id']} does not list requested targets: {', '.join(unknown)}")
        gfx_targets = sorted(set(requested_gfx))
        package_names = set()
        for gfx in gfx_targets:
            package_names.update(name for name in package_names_for_target(gfx) if name in available_set)
            package_names.update(
                name
                for name in available_packages
                if any(name.startswith(prefix) for prefix in DEVICE_ALIAS_PREFIXES) and name.endswith(f"-{gfx}")
            )
    else:
        gfx_targets = discovered_gfx
        # Observe 100% of packages published on the live index without any hardcoded allowlist.
        package_names = set(available_packages)

    all_packages: dict[str, list[dict]] = {}
    unparseable_by_pkg: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(fetch, package_url(index_url, name)): name
            for name in sorted(package_names)
        }
        for future in as_completed(futures):
            name = futures[future]
            html = future.result()
            artifacts, unparseable = parse_package_artifacts_with_unparseable(html, package_url(index_url, name), name, platform)
            all_packages[name] = artifacts
            if unparseable:
                unparseable_by_pkg[name] = unparseable

    packages = {name: all_packages[name] for name in sorted(all_packages)}
    target_rows = []
    for gfx in gfx_targets:
        required = package_names_for_target(gfx, available_set)
        target_rows.append(
            {
                "gfx": gfx,
                "device_packages": list(required),
                "all_device_packages_available": all(packages.get(name) for name in required),
            }
        )

    snapshot = {
        "schema_version": 1,
        "last_observed_at": observed_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "source": {**source, "platform": platform},
        "root_response_sha256": root_response_sha256,
        "gfx_targets": target_rows,
        "packages": packages,
    }
    if run_id is not None:
        snapshot["run_id"] = run_id
    if unparseable_by_pkg:
        snapshot["unparseable_artifacts"] = {k: unparseable_by_pkg[k] for k in sorted(unparseable_by_pkg)}
    return snapshot, []
