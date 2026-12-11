import json
import re
from datetime import datetime
from urllib.error import HTTPError
from urllib.parse import urljoin

from .documentation import parse_html_tables, parse_therock_status
from .simple_index import version_key
from .source_adapter import monotonic_generated_at, run_source_adapter, utc_now


def version_series(version):
    match = re.match(r"(\d+\.\d+)", version)
    return match.group(1) if match else None


def parse_release_date(value):
    for pattern in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(value, pattern).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"Invalid ROCm release date: {value}")


def parse_rocm_release_history(html, base_url, source_id):
    releases = []
    for table in parse_html_tables(html):
        if not table["rows"]:
            continue
        headers = [cell["text"] for cell in table["rows"][0]["cells"]]
        if headers[:2] != ["Version", "Release date"]:
            continue
        for row in table["rows"][1:]:
            cells = row["cells"]
            if len(cells) < 2 or not re.fullmatch(r"\d+(?:\.\d+){1,2}", cells[0]["text"]):
                continue
            links = cells[0].get("links", [])
            releases.append(
                {
                    "version": cells[0]["text"],
                    "release_date": parse_release_date(cells[1]["text"]),
                    "documentation_url": urljoin(base_url, links[0]) if links else None,
                    "source_id": source_id,
                }
            )
    if not releases:
        raise ValueError("Could not find ROCm release history table")
    return sorted(releases, key=lambda item: version_key(item["version"]))


def parse_therock_releases(value, source_id):
    releases = []
    payload = json.loads(value)
    if not isinstance(payload, list):
        raise ValueError("TheRock releases response is not a list")
    for release in payload:
        match = re.fullmatch(r"therock-(\d+(?:\.\d+){1,2})", release.get("tag_name", ""))
        if not match:
            continue
        version = match.group(1)
        releases.append(
            {
                "version": version,
                "release_date": release.get("published_at", "")[:10] or None,
                "documentation_url": f"https://raw.githubusercontent.com/ROCm/TheRock/{release['tag_name']}/SUPPORTED_GPUS.md",
                "source_id": source_id,
            }
        )
    return sorted(releases, key=lambda item: version_key(item["version"]))


def parse_therock_version(value, source_id):
    version = json.loads(value).get("rocm-version")
    if not isinstance(version, str) or not re.fullmatch(r"\d+(?:\.\d+){1,2}", version):
        raise ValueError("TheRock version.json has no valid rocm-version")
    return {"version": version, "source_id": source_id}


def parse_documentation_branches(value, source_id):
    versions = []
    payload = json.loads(value)
    if not isinstance(payload, list):
        raise ValueError("Windows documentation branches response is not a list")
    for branch in payload:
        match = re.fullmatch(r"docs/(\d+(?:\.\d+){1,2})", branch.get("name", ""))
        if match:
            versions.append({"version": match.group(1), "source_id": source_id})
    if not versions:
        raise ValueError("No versioned Windows documentation branches found")
    return sorted(versions, key=lambda item: version_key(item["version"]))


def documentation_branch(version, branches):
    exact = next((item for item in branches if item["version"] == version), None)
    if exact:
        return exact["version"]
    series = version_series(version)
    matching = [item["version"] for item in branches if version_series(item["version"]) == series]
    return max(matching, key=version_key) if matching else None


def matching_release(version, releases):
    exact = next((item for item in releases if item["version"] == version), None)
    if exact:
        return exact
    series = version_series(version)
    matching = [item for item in releases if version_series(item["version"]) == series]
    return max(matching, key=lambda item: version_key(item["version"])) if matching else None


def release_record(family, version, observed_at, **values):
    platform = values.get("platform")
    if platform not in {"windows", "linux", "macos", "unknown"}:
        raise ValueError("Version history release requires an explicit platform")
    support_key = f"{platform}_support" if platform != "unknown" else None
    package_key = f"{platform}_package_available" if platform != "unknown" else None
    ci_key = f"{platform}_ci_verified" if platform != "unknown" else None
    evidence = {
        "support": values.get(support_key, "unknown") if support_key else "unknown",
        "package_available": values.get(package_key, False) if package_key else False,
        "ci_verified": values.get(ci_key) if ci_key else None,
        "documentation_status": values.get(
            f"{platform}_documentation_status",
            values.get("documentation_status", "unknown") if platform == "windows" else "not_collected",
        ),
        "documentation_url": values.get(
            f"{platform}_documentation_url",
            values.get("documentation_url") if platform == "windows" else None,
        ),
    }
    platform_evidence = values.get("platform_evidence")
    if not isinstance(platform_evidence, dict):
        platform_evidence = {platform: evidence}
    else:
        platform_evidence = {key: dict(item) for key, item in platform_evidence.items()}
        platform_evidence[platform] = {**evidence, **platform_evidence.get(platform, {})}
    empty_evidence = {
        "support": "unknown",
        "package_available": False,
        "ci_verified": None,
        "documentation_status": "not_collected",
        "documentation_url": None,
    }
    for evidence_platform in ("windows", "linux"):
        platform_evidence[evidence_platform] = {
            **empty_evidence,
            **platform_evidence.get(evidence_platform, {}),
        }
    windows_evidence = platform_evidence.get(
        "windows",
        {"support": "unknown", "package_available": False, "ci_verified": None},
    )
    channel = values.get("channel", "stable")
    if platform == "windows":
        record_id = f"{family}:{version}" if channel == "stable" else f"{family}:{channel}:{version}"
    else:
        record_id = f"{family}:{platform}:{version}" if channel == "stable" else f"{family}:{platform}:{channel}:{version}"
    return {
        "id": record_id,
        "distribution_family": family,
        "platform": platform,
        "platform_evidence": platform_evidence,
        "version": version,
        "channel": channel,
        "release_date": values.get("release_date"),
        "windows_support": windows_evidence["support"],
        "windows_package_available": windows_evidence["package_available"],
        "windows_ci_verified": windows_evidence["ci_verified"],
        "documentation_status": evidence["documentation_status"],
        "documentation_url": evidence["documentation_url"],
        "source_ids": sorted(set(values.get("source_ids", []))),
        "gpu_support_observations": values.get("gpu_support_observations", 0),
        "framework_support_observations": values.get("framework_support_observations", 0),
        "package_artifacts": values.get("package_artifacts", 0),
        "first_observed_at": observed_at,
        "last_observed_at": observed_at,
    }


def merge_version_history(existing, family, releases, gpu_support, sources, observed_at):
    existing = existing or {"schema_version": 1, "sources": {}, "releases": [], "therock_gpu_support": []}
    records = {}
    for item in existing.get("releases", []):
        item = dict(item)
        item.setdefault("platform", "unknown")
        item.setdefault(
            "platform_evidence",
            {"windows": {
                "support": item.get("windows_support", "unknown"),
                "package_available": item.get("windows_package_available", False),
                "ci_verified": item.get("windows_ci_verified"),
                "documentation_status": item.get("documentation_status", "unknown"),
                "documentation_url": item.get("documentation_url"),
            }},
        )
        empty_evidence = {
            "support": "unknown",
            "package_available": False,
            "ci_verified": None,
            "documentation_status": "not_collected",
            "documentation_url": None,
        }
        for evidence_platform in ("windows", "linux"):
            evidence_record = {
                **empty_evidence,
                **item["platform_evidence"].get(evidence_platform, {}),
            }
            if "documentation_status" not in item["platform_evidence"].get(evidence_platform, {}):
                evidence_record["documentation_status"] = (
                    item.get("documentation_status", "unknown")
                    if evidence_platform == item.get("platform")
                    else "not_collected"
                )
            if "documentation_url" not in item["platform_evidence"].get(evidence_platform, {}):
                evidence_record["documentation_url"] = (
                    item.get("documentation_url") if evidence_platform == item.get("platform") else None
                )
            item["platform_evidence"][evidence_platform] = evidence_record
        item.setdefault("channel", "stable")
        item.setdefault("windows_package_available", item.get("package_artifacts", 0) > 0)
        item.setdefault("windows_ci_verified", None)
        item_platform = item.get("platform", "unknown")
        item_channel = item.get("channel", "stable")
        if item_channel != "stable":
            expected_id = (
                f"{item['distribution_family']}:{item_channel}:{item['version']}"
                if item_platform == "windows"
                else f"{item['distribution_family']}:{item_platform}:{item_channel}:{item['version']}"
            )
            item["id"] = expected_id
        records[item["id"]] = item
    for release in releases:
        current = records.get(release["id"])
        if current:
            release["first_observed_at"] = current["first_observed_at"]
            release["release_date"] = release["release_date"] or current["release_date"]
            release["source_ids"] = sorted(set(release["source_ids"]) | set(current["source_ids"]))
        records[release["id"]] = release
        if family == "therock":
            records.pop(f"legacy:{release['version']}", None)
    exact_records = {
        (item.get("platform"), item.get("channel"), version_series(item["version"])): item
        for item in records.values()
        if item.get("distribution_family") == family and len(item["version"].split(".")) >= 3
    }
    for key, item in list(records.items()):
        if item.get("distribution_family") != family or len(item["version"].split(".")) != 2:
            continue
        exact = exact_records.get((item.get("platform"), item.get("channel"), version_series(item["version"])))
        if exact:
            exact["source_ids"] = sorted(set(exact["source_ids"]) | set(item["source_ids"]))
            exact["release_date"] = exact["release_date"] or item["release_date"]
            for field in ("gpu_support_observations", "framework_support_observations", "package_artifacts"):
                exact[field] = max(exact[field], item[field])
            if exact["documentation_status"] == "archive_missing" and item["documentation_status"] == "available":
                exact["documentation_status"] = item["documentation_status"]
                exact["documentation_url"] = item["documentation_url"]
            records.pop(key, None)
    exact_versions = {(release.get("platform"), release.get("channel"), release["version"]) for release in releases}
    exact_series = {(release.get("platform"), release.get("channel"), version_series(release["version"])) for release in releases}
    records = {
        key: item
        for key, item in records.items()
        if item.get("distribution_family") != family
        or (item.get("platform"), item.get("channel"), item["version"]) not in exact_series
        or (item.get("platform"), item.get("channel"), item["version"]) in exact_versions
    }
    latest = {}
    for item in records.values():
        if item["distribution_family"] == "legacy":
            continue
        item_family = (item["distribution_family"], item["platform"], item["channel"])
        version = version_key(item["version"])
        if item_family not in latest or version > latest[item_family]:
            latest[item_family] = version
    for item in records.values():
        if item["distribution_family"] == "legacy":
            item["lifecycle"] = "historical"
        else:
            item["lifecycle"] = "current" if version_key(item["version"]) == latest[(item["distribution_family"], item["platform"], item["channel"])] else "historical"
    updated_gpu_versions = {item["version"] for item in gpu_support}
    existing_gpu = [
        item
        for item in existing.get("therock_gpu_support", [])
        if item["distribution_family"] != family or item["version"] not in updated_gpu_versions
    ]
    merged_sources = dict(existing.get("sources", {}))
    merged_sources.update(sources)
    return {
        "schema_version": 1,
        "generated_at": monotonic_generated_at(existing, observed_at),
        "sources": {key: merged_sources[key] for key in sorted(merged_sources)},
        "releases": sorted(records.values(), key=lambda item: (item["distribution_family"], version_key(item["version"]))),
        "therock_gpu_support": sorted(existing_gpu + gpu_support, key=lambda item: (version_key(item["version"]), item["gfx"])),
    }


def _matches_release_version(observed_version, release_version):
    if not observed_version or not release_version:
        return False
    base = re.match(r"(\d+(?:\.\d+){1,2})", str(observed_version))
    if not base:
        return False
    observed_base = base.group(1)
    if observed_base == release_version:
        return True
    if len(release_version.split(".")) == 2 and version_series(observed_base) == release_version:
        return True
    if len(observed_base.split(".")) == 2 and version_series(release_version) == observed_base:
        return True
    return False


def attach_therock_package_evidence(version_history, package_snapshots=(), history=None):
    if not version_history:
        return version_history
    candidates = [
        item
        for item in (history or {}).get("candidates", [])
        if item.get("distribution_family") == "therock"
    ]
    active_source_ids = set()
    snapshot_artifacts = {}
    for snapshot in package_snapshots or ():
        source = snapshot.get("source") or {}
        if source.get("distribution_family", "therock") != "therock":
            continue
        platform = source.get("platform")
        channel = source.get("channel")
        if not platform or not channel:
            continue
        if source.get("id"):
            active_source_ids.add(f"packages-{source['id']}")
        for artifacts in (snapshot.get("packages") or {}).values():
            for artifact in artifacts or ():
                ver = artifact.get("version")
                rocm_match = re.search(r"(?:^|[.+-])rocm(\d+(?:\.\d+)+(?:[a-z]+\d+)?)", str(ver or ""))
                rocm_ver = rocm_match.group(1) if rocm_match else ver
                if rocm_ver:
                    snapshot_artifacts.setdefault((platform, channel), []).append(rocm_ver)

    for release in version_history.get("releases", []):
        if release.get("distribution_family") == "legacy":
            release["lifecycle"] = "historical"
            continue
        if release.get("distribution_family") != "therock":
            continue
        platform = release.get("platform")
        channel = release.get("channel")
        version = release.get("version")
        if platform not in {"windows", "linux"}:
            continue
        matching_candidates = [
            item
            for item in candidates
            if item.get("platform") == platform
            and item.get("channel") == channel
            and _matches_release_version(item.get("rocm_version"), version)
        ]
        active_matching_candidates = [
            item
            for item in matching_candidates
            if not active_source_ids or item.get("source_id") in active_source_ids
        ]
        matching_snapshot_count = sum(
            1
            for observed_ver in snapshot_artifacts.get((platform, channel), ())
            if _matches_release_version(observed_ver, version)
        )
        available = any(item.get("artifact_available") for item in active_matching_candidates) or matching_snapshot_count > 0
        artifact_count = max(matching_snapshot_count, len(matching_candidates))
        if artifact_count > 0 or available:
            release["package_artifacts"] = max(release.get("package_artifacts", 0), artifact_count)
        platform_evidence = release.setdefault("platform_evidence", {})
        entry = platform_evidence.setdefault(
            platform,
            {
                "support": "unknown",
                "package_available": False,
                "ci_verified": None,
                "documentation_status": release.get("documentation_status", "unknown"),
                "documentation_url": release.get("documentation_url"),
            },
        )
        entry["package_available"] = available
        if platform == "windows":
            release["windows_package_available"] = available
    return version_history


def collect_therock_version_history(config, fetch_text, current_status, existing=None, observed_at=None):
    observed_at = observed_at or utc_now()
    results = []
    source_records = {}

    if isinstance(current_status, dict):
        current_by_platform = {
            "windows": list(current_status.get("windows", [])),
            "linux": list(current_status.get("linux", [])),
        }
    else:
        current_by_platform = {"windows": list(current_status or []), "linux": []}

    def collect(source, parser):
        value, result = run_source_adapter(source, lambda: parser(fetch_text(source["url"]), source["id"]), observed_at)
        results.append(result)
        if value is not None:
            source_records[source["id"]] = {**source, "observed_at": observed_at}
        return value

    releases = collect(config["releases"], parse_therock_releases) or []
    current = collect(config["version"], parse_therock_version)
    records = []
    gpu_support = []
    previous = {item["id"]: item for item in (existing or {}).get("releases", [])}
    for release in releases:
        source_id = f"therock-supported-gpus-{release['version']}"
        source = {"id": source_id, "url": release["documentation_url"]}
        status_by_platform = None
        try:
            status_by_platform = parse_therock_status(fetch_text(source["url"]), source_id)
            source_records[source_id] = {**source, "observed_at": observed_at}
            results.append({"source_id": source_id, "url": source["url"], "status": "passed", "observed_at": observed_at, "error": None})
            documentation_status = "available"
        except HTTPError as error:
            if error.code != 404:
                raise
            documentation_status = "archive_missing"
            results.append({"source_id": source_id, "url": source["url"], "status": "passed", "observed_at": observed_at, "error": None})
        except OSError:
            old = previous.get(f"therock:{release['version']}")
            documentation_status = old["documentation_status"] if old else "unknown"
            if old is None or documentation_status != "archive_missing":
                results.append({"source_id": source_id, "url": source["url"], "status": "failed", "observed_at": observed_at, "error": "OSError: historical support document is unavailable"})
        except ValueError as error:
            old = previous.get(f"therock:{release['version']}")
            documentation_status = old["documentation_status"] if old else "unknown"
            results.append({"source_id": source_id, "url": source["url"], "status": "failed", "observed_at": observed_at, "error": f"ValueError: {error}"})
        windows_status = status_by_platform.get("windows", []) if status_by_platform else None
        linux_status = status_by_platform.get("linux", []) if status_by_platform else None
        if windows_status:
            for item in windows_status:
                gpu_support.append({**item, "version": release["version"], "distribution_family": "therock"})
        records.append(
            release_record(
                "therock",
                release["version"],
                observed_at,
                platform="windows",
                release_date=release["release_date"],
                channel="stable",
                documentation_status=documentation_status,
                documentation_url=release["documentation_url"],
                source_ids=[release["source_id"], source_id] if windows_status else [release["source_id"]],
                gpu_support_observations=len(windows_status) if windows_status is not None else (previous.get(f"therock:{release['version']}") or {}).get("gpu_support_observations", 0),
            )
        )
        linux_doc_status = "available" if linux_status else documentation_status
        records.append(
            release_record(
                "therock",
                release["version"],
                observed_at,
                platform="linux",
                release_date=release["release_date"],
                channel="stable",
                linux_documentation_status=linux_doc_status,
                linux_documentation_url=release["documentation_url"] if linux_doc_status == "available" else None,
                source_ids=[release["source_id"], source_id] if linux_status else [release["source_id"]],
                gpu_support_observations=len(linux_status) if linux_status is not None else (previous.get(f"therock:linux:{release['version']}") or {}).get("gpu_support_observations", 0),
            )
        )
    if current:
        current_source = config["current_support"]
        source_records[current_source["id"]] = {**current_source, "observed_at": observed_at}
        for platform in ("windows", "linux"):
            platform_status = current_by_platform.get(platform, [])
            if platform == "linux" and not platform_status:
                continue
            doc_kwargs = (
                {"documentation_status": "available", "documentation_url": current_source["url"]}
                if platform == "windows"
                else {"linux_documentation_status": "available", "linux_documentation_url": current_source["url"]}
            )
            records.append(
                release_record(
                    "therock",
                    current["version"],
                    observed_at,
                    platform=platform,
                    source_ids=[current["source_id"], current_source["id"]],
                    gpu_support_observations=len(platform_status),
                    channel="nightly",
                    **doc_kwargs,
                )
            )
        gpu_support.extend({**item, "version": current["version"], "distribution_family": "therock"} for item in current_by_platform["windows"])
    return merge_version_history(existing, "therock", records, gpu_support, source_records, observed_at), results


def collect_legacy_version_history(config, fetch_text, legacy, existing=None, observed_at=None, legacy_linux=None):
    observed_at = observed_at or utc_now()
    results = []
    source_records = dict(legacy["sources"])
    legacy_linux = legacy_linux or {}
    source_records.update(legacy_linux.get("sources", {}))

    def collect(source, parser):
        value, result = run_source_adapter(source, lambda: parser(fetch_text(source["url"]), source["url"], source["id"]), observed_at)
        results.append(result)
        if value is not None:
            source_records[source["id"]] = {**source, "observed_at": observed_at}
        return value

    release_history = collect(config["rocm_releases"], parse_rocm_release_history) or []
    branches_source = config["documentation_branches"]
    branches, result = run_source_adapter(branches_source, lambda: parse_documentation_branches(fetch_text(branches_source["url"]), branches_source["id"]), observed_at)
    results.append(result)
    branches = branches or []
    if branches:
        source_records[branches_source["id"]] = {**branches_source, "observed_at": observed_at}
    releases_by_version = {item["version"]: item for item in release_history}
    support_by_series = {item["rocm_series"]: item["windows_support"] for item in legacy["hip_sdk_releases"]}
    series_evidence = set(support_by_series)
    series_evidence.update(item["rocm_series"] for item in legacy["hip_sdk_gpu_support"])
    exact_evidence = {item["rocm_version"] for item in legacy["pytorch_windows_support"]}
    exact_evidence.update(item["release_id"] for item in legacy["artifact_releases"])
    versions = series_evidence | exact_evidence
    versions.update(
        item["version"]
        for item in release_history
        if version_series(item["version"]) in series_evidence or item["version"] in exact_evidence
    )
    # A legacy evidence source may identify a series while the release table
    # contains exact patch rows. Keep those rows, but never create a family
    # record from the generic release table alone.
    exact_series = {version_series(item["version"]) for item in release_history}
    versions = {version for version in versions if version not in exact_series or version in releases_by_version}
    records = []
    for version in sorted(versions, key=version_key):
        series = version_series(version)
        release = releases_by_version.get(version) or matching_release(version, release_history)
        branch = documentation_branch(version, branches)
        support = support_by_series.get(series)
        gpu_count = sum(item["rocm_series"] == series for item in legacy["hip_sdk_gpu_support"])
        framework_count = sum(item["rocm_version"] == version for item in legacy["pytorch_windows_support"])
        package_count = sum(len(item["artifacts"]) for item in legacy["artifact_releases"] if item["release_id"] == version)
        source_ids = []
        if release:
            source_ids.append(release["source_id"])
        source_ids.extend(item["source_id"] for item in legacy["hip_sdk_releases"] if item["rocm_series"] == series)
        source_ids.extend(item["source_id"] for item in legacy["hip_sdk_gpu_support"] if item["rocm_series"] == series)
        source_ids.extend(item["source_id"] for item in legacy["pytorch_windows_support"] if item["rocm_version"] == version)
        source_ids.extend(item["source_id"] for item in legacy["artifact_releases"] if item["release_id"] == version)
        records.append(
            release_record(
                "legacy",
                version,
                observed_at,
                platform="windows",
                release_date=release["release_date"] if release else None,
                channel="stable",
                windows_support="supported" if support is True else "unsupported" if support is False else "unknown",
                documentation_status="available" if branch else "archive_missing",
                documentation_url=f"https://rocm.docs.amd.com/projects/install-on-windows/en/docs-{branch}/" if branch else None,
                source_ids=source_ids,
                gpu_support_observations=gpu_count,
                framework_support_observations=framework_count,
                package_artifacts=package_count,
                windows_package_available=package_count > 0,
            )
        )
    existing = existing or {"schema_version": 1, "sources": {}, "releases": [], "therock_gpu_support": []}
    existing_releases = [
        item
        for item in existing.get("releases", [])
        if item.get("distribution_family") != "legacy"
        or any(source_id != config["rocm_releases"]["id"] for source_id in item.get("source_ids", []))
    ]
    existing_for_merge = {**existing, "releases": existing_releases}
    windows_records = records
    linux_records = []
    linux_artifacts = {
        item["release_id"]: item
        for item in legacy_linux.get("artifact_releases", [])
    }
    for version, artifact_release in sorted(linux_artifacts.items(), key=lambda item: version_key(item[0])):
        release = releases_by_version.get(version) or matching_release(version, release_history)
        package_count = len(artifact_release.get("artifacts", []))
        source_ids = [artifact_release.get("source_id")]
        if release:
            source_ids.append(release["source_id"])
        linux_records.append(
            release_record(
                "legacy",
                version,
                observed_at,
                platform="linux",
                release_date=release["release_date"] if release else None,
                channel="stable",
                source_ids=sorted(source_id for source_id in source_ids if source_id),
                package_artifacts=package_count,
                linux_package_available=package_count > 0,
            )
        )
    return merge_version_history(existing_for_merge, "legacy", windows_records + linux_records, [], source_records, observed_at), results


def render_version_history(document):
    lines = [
        "<!-- Generated by rocm_evidence_matrix.collect. Do not edit manually. -->",
        "",
        "# ROCm version history",
        "",
        "Platform support, documentation availability, and observed package or test evidence are independent fields. Availability reflects only the currently observed index scope; a missing archive is not an unsupported release.",
        "",
        "| Distribution | Platform | Version | Channel | Availability | Latest | Platform support | Package observed | CI verified | Documentation | GPU observations | Framework observations | Current artifacts | Historical artifacts |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in sorted(document["releases"], key=lambda item: version_key(item["version"]), reverse=True):
        platform = item.get("platform", "unknown")
        evidence = item.get("platform_evidence", {}).get(platform, {})
        availability = item.get("availability", item.get("lifecycle", "unknown"))
        is_latest = item.get("is_latest", False)
        package_observed = evidence.get("package_observed", evidence.get("package_available", False))
        current_artifacts = item.get("current_package_artifacts", item.get("package_artifacts", 0))
        historical_artifacts = item.get("historical_package_artifacts", item.get("package_artifacts", 0))
        lines.append(
            f"| {item['distribution_family']} | {platform} | `{item['version']}` | {item['channel']} | {availability} | {is_latest} | {evidence.get('support', 'unknown')} | "
            f"{package_observed} | {evidence.get('ci_verified')} | {item['documentation_status']} | {item['gpu_support_observations']} | {item['framework_support_observations']} | {current_artifacts} | {historical_artifacts} |"
        )
    return "\n".join(lines).rstrip() + "\n"
