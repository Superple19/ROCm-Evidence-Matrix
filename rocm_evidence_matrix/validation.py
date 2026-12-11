from .simple_index import package_names_for_target, version_key


def validate_snapshot(snapshot):
    if snapshot.get("schema_version") != 1:
        raise ValueError("Unsupported package snapshot schema")

    observed_at = snapshot.get("last_observed_at")
    if not isinstance(observed_at, str) or not observed_at.endswith("Z"):
        raise ValueError("last_observed_at must be a UTC timestamp")

    source = snapshot.get("source")
    required_source_fields = {"id", "distribution_family", "channel", "url", "platform"}
    if not isinstance(source, dict) or not required_source_fields.issubset(source):
        raise ValueError("source must contain id, distribution_family, channel, url, and platform")
    if source.get("distribution_family", "therock") not in {"therock", "legacy"}:
        raise ValueError(f"Unsupported distribution family: {source.get('distribution_family')}")
    platform = source["platform"]
    if platform not in {"windows", "linux", "macos", "unknown"}:
        raise ValueError(f"Unsupported platform: {source.get('platform')}")
    if source["channel"] not in {"stable", "nightly", "staging"}:
        raise ValueError(f"Unsupported channel: {source['channel']}")
    if not source["url"].startswith("https://"):
        raise ValueError("source url must use HTTPS")

    packages = snapshot.get("packages")
    if not isinstance(packages, dict):
        raise ValueError("packages must be an object")
    for package_name, artifacts in packages.items():
        if not isinstance(artifacts, list):
            raise ValueError(f"Package artifacts must be a list: {package_name}")
        for artifact in artifacts:
            required = {"filename", "version", "python_tag", "abi_tag", "platform_tag", "url"}
            allowed = required | {
                "artifact_kind",
                "build_tag",
                "python_tags",
                "abi_tags",
                "platform_tags",
                "sha256",
                "requires_python",
                "yanked",
                "core_metadata",
                "platform",
            }
            if not required.issubset(artifact) or not set(artifact).issubset(allowed):
                raise ValueError(f"Invalid artifact fields for {package_name}")
            platform_tags = [str(t).lower() for t in (artifact.get("platform_tags") or (artifact["platform_tag"],))]
            if platform == "windows" and not any(t.startswith("win") or t in {"any", "source"} for t in platform_tags):
                raise ValueError(f"Artifact is not applicable to Windows: {package_name}")
            if platform == "linux" and not any(
                t.startswith(("linux", "manylinux", "musllinux")) or t in {"any", "source"} for t in platform_tags
            ):
                raise ValueError(f"Artifact is not applicable to Linux: {package_name}")
            if platform in {"macos", "unknown"} and not any(t in {"any", "source"} for t in platform_tags):
                raise ValueError(
                    f"Platform-specific artifact cannot be classified for {platform}: {package_name}"
                )
            if not artifact["url"].startswith("https://"):
                raise ValueError(f"Artifact URL must use HTTPS: {package_name}")

    gfx_targets = snapshot.get("gfx_targets")
    if not isinstance(gfx_targets, list):
        raise ValueError("gfx_targets must be a list")
    for target in gfx_targets:
        expected_names = list(package_names_for_target(target["gfx"], packages))
        if not expected_names:
            raise ValueError(f"Missing device packages for {target['gfx']}")
        if target["device_packages"] != expected_names:
            raise ValueError(f"Unexpected device package names for {target['gfx']}")
        expected_available = all(packages.get(name) for name in expected_names)
        if target["all_device_packages_available"] != expected_available:
            raise ValueError(f"Incorrect device package availability for {target['gfx']}")


def validate_extension_history(document):
    if document.get("schema_version") != 1 or not document.get("generated_at", "").endswith("Z"):
        raise ValueError("Unsupported extension history schema")
    ids = set()
    latest = {}
    required = {"id", "distribution_family", "extension", "package_name", "platform", "channel", "lifecycle", "rocm_version", "version", "python_tags", "artifact_available", "source_id", "first_observed_at", "last_observed_at"}
    for extension in document.get("extensions", []):
        if set(extension) != required:
            raise ValueError(f"Invalid extension fields: {extension.get('id', 'unknown')}")
        if extension["id"] in ids:
            raise ValueError(f"Duplicate extension evidence: {extension['id']}")
        ids.add(extension["id"])
        if extension["distribution_family"] not in {"therock", "legacy"} or extension["platform"] not in {"windows", "linux", "macos", "unknown"}:
            raise ValueError(f"Invalid extension dimensions: {extension['id']}")
        if extension["channel"] not in {"stable", "nightly", "staging"} or extension["lifecycle"] not in {"current", "historical"}:
            raise ValueError(f"Invalid extension lifecycle: {extension['id']}")
        if not extension["python_tags"] or not extension["source_id"]:
            raise ValueError(f"Extension evidence lacks package details: {extension['id']}")
        if not extension["first_observed_at"].endswith("Z") or not extension["last_observed_at"].endswith("Z"):
            raise ValueError(f"Invalid extension observation time: {extension['id']}")
        key = (extension["distribution_family"], extension["extension"], extension["platform"], extension["channel"])
        current = latest.get(key)
        version = version_key(extension["rocm_version"])
        if current is None or version > current:
            latest[key] = version
    for extension in document.get("extensions", []):
        key = (extension["distribution_family"], extension["extension"], extension["platform"], extension["channel"])
        expected = "current" if version_key(extension["rocm_version"]) == latest[key] else "historical"
        if extension["lifecycle"] != expected:
            raise ValueError(f"Incorrect extension lifecycle: {extension['id']}")


def validate_extension_catalog(document):
    """Validate normalized extension artifact evidence and lifecycle labels."""

    if document.get("schema_version") != 1 or not document.get("generated_at", "").endswith("Z"):
        raise ValueError("Unsupported extension catalog schema")
    sources = document.get("sources", {})
    if not isinstance(sources, dict):
        raise ValueError("Extension catalog sources must be an object")
    for source_id, source in sources.items():
        required = {"id", "url", "distribution_family", "platform", "channel", "observed_at"}
        if set(source) != required or source.get("id") != source_id:
            raise ValueError(f"Invalid extension catalog source: {source_id}")
        if not source["url"].startswith("https://") or not source["observed_at"].endswith("Z"):
            raise ValueError(f"Invalid extension catalog source metadata: {source_id}")
    required = {
        "id", "extension", "package_name", "distribution_family", "platform", "channel",
        "lifecycle", "version", "python_tags", "abi_tags", "platform_tags", "artifacts", "artifact_urls", "candidate_ids", "source_id",
        "rocm_version", "torch_constraints", "hip_constraints", "gfx_targets", "artifact_available",
        "evidence_status", "first_observed_at", "last_observed_at", "requires_dist", "build_tags", "rocm_constraints",
    }
    ids = set()
    latest = {}
    for item in document.get("extensions", []):
        if set(item) != required:
            raise ValueError(f"Invalid extension catalog fields: {item.get('id', 'unknown')}")
        if item["id"] in ids:
            raise ValueError(f"Duplicate extension catalog artifact: {item['id']}")
        ids.add(item["id"])
        if item["source_id"] not in sources:
            raise ValueError(f"Unknown extension catalog source: {item['id']}")
        if item["distribution_family"] not in {"therock", "legacy", "external"}:
            raise ValueError(f"Invalid extension catalog family: {item['id']}")
        if item["platform"] not in {"windows", "linux", "macos", "unknown"}:
            raise ValueError(f"Invalid extension catalog platform: {item['id']}")
        if item["channel"] not in {"stable", "nightly", "staging", "external"}:
            raise ValueError(f"Invalid extension catalog channel: {item['id']}")
        if item["lifecycle"] not in {"current", "historical"}:
            raise ValueError(f"Invalid extension catalog lifecycle: {item['id']}")
        if not item["python_tags"] or not item["abi_tags"] or not item["platform_tags"] or not item["artifacts"] or not item["artifact_urls"]:
            raise ValueError(f"Extension catalog artifact lacks wheel metadata: {item['id']}")
        if sorted(set(item["abi_tags"])) != sorted({artifact.get("abi_tag", "unknown") for artifact in item["artifacts"]}):
            raise ValueError(f"Extension catalog ABI metadata disagrees with artifacts: {item['id']}")
        for artifact in item["artifacts"]:
            allowed_artifact_fields = {
                "filename", "version", "python_tag", "abi_tag", "platform_tag", "url",
                "candidate_id", "build_tag", "requires_dist", "sha256",
            }
            if set(artifact) != allowed_artifact_fields:
                raise ValueError(f"Invalid extension catalog wheel metadata: {item['id']}")
            if artifact["version"] != item["version"] or not artifact["url"].startswith("https://"):
                raise ValueError(f"Extension catalog wheel metadata disagrees with record: {item['id']}")
            if artifact.get("candidate_id") not in item["candidate_ids"]:
                raise ValueError(f"Extension candidate ID is not linked to its artifact: {item['id']}")
        if not all(url.startswith("https://") for url in item["artifact_urls"]):
            raise ValueError(f"Extension catalog artifact URL must use HTTPS: {item['id']}")
        if item["artifact_available"] != (item["evidence_status"] == "artifact_available"):
            raise ValueError(f"Extension artifact status is inconsistent: {item['id']}")
        if not item["first_observed_at"].endswith("Z") or not item["last_observed_at"].endswith("Z"):
            raise ValueError(f"Invalid extension catalog observation time: {item['id']}")
        key = (item["extension"], item["package_name"], item["distribution_family"], item["platform"], item["channel"])
        current = latest.get(key)
        if current is None or version_key(item["version"]) > version_key(current["version"]):
            latest[key] = item
    for item in document.get("extensions", []):
        key = (item["extension"], item["package_name"], item["distribution_family"], item["platform"], item["channel"])
        expected = "current" if item["id"] == latest[key]["id"] else "historical"
        if item["lifecycle"] != expected:
            raise ValueError(f"Incorrect extension catalog lifecycle: {item['id']}")


def validate_extension_snapshot(snapshot):
    """Validate one external extension package observation."""

    if snapshot.get("schema_version") != 1 or not snapshot.get("last_observed_at", "").endswith("Z"):
        raise ValueError("Unsupported extension snapshot schema")
    source = snapshot.get("source") or {}
    required_source = {"id", "distribution_family", "platform", "channel", "url"}
    if set(source) != required_source or not source["url"].startswith("https://"):
        raise ValueError("Invalid extension snapshot source")
    if source["distribution_family"] not in {"therock", "legacy", "external"}:
        raise ValueError("Invalid extension snapshot distribution family")
    if source["platform"] not in {"windows", "linux", "macos", "unknown"}:
        raise ValueError("Invalid extension snapshot platform")
    if source["channel"] not in {"stable", "nightly", "staging", "external"}:
        raise ValueError("Invalid extension snapshot channel")
    if snapshot.get("gfx_targets") != []:
        raise ValueError("Extension snapshots cannot claim GFX targets")
    packages = snapshot.get("packages")
    if not isinstance(packages, dict) or not packages:
        raise ValueError("Extension snapshot packages are required")
    required_artifact = {"filename", "version", "python_tag", "abi_tag", "platform_tag", "url"}
    for package_name, artifacts in packages.items():
        if not isinstance(artifacts, list):
            raise ValueError(f"Extension artifacts must be a list: {package_name}")
        for artifact in artifacts:
            allowed_artifact = required_artifact | {"build_tag", "requires_dist", "sha256"}
            if not set(artifact).issubset(allowed_artifact) or not required_artifact.issubset(artifact) or not artifact["url"].startswith("https://"):
                raise ValueError(f"Invalid extension artifact: {package_name}")


def validate_documentation_snapshot(snapshot):
    if snapshot.get("schema_version") != 1:
        raise ValueError("Unsupported documentation snapshot schema")
    if not snapshot.get("last_observed_at", "").endswith("Z"):
        raise ValueError("Documentation observation time must be UTC")
    sources = snapshot.get("sources", {})
    source_ids = set(sources)
    for source in sources.values():
        required = {"id", "url", "preferred_url", "fallback_used", "observed_at"}
        if set(source) != required:
            raise ValueError(f"Invalid documentation source record: {source.get('id', 'unknown')}")
        if not source["url"].startswith("https://") or not source["preferred_url"].startswith("https://"):
            raise ValueError(f"Documentation source URLs must use HTTPS: {source['id']}")
        if not source["observed_at"].endswith("Z"):
            raise ValueError(f"Documentation source observation time must be UTC: {source['id']}")
    for collection in ("products", "windows_release_support", "therock_windows_status", "framework_compatibility"):
        if not isinstance(snapshot.get(collection), list):
            raise ValueError(f"{collection} must be a list")
        for item in snapshot[collection]:
            if item.get("source_id") not in source_ids:
                raise ValueError(f"Unknown source id in {collection}")
            if collection != "framework_compatibility" and not item.get("gfx", "").startswith("gfx"):
                raise ValueError(f"Invalid GFX target in {collection}")
    for item in snapshot["windows_release_support"]:
        if not item["windows_versions"]:
            raise ValueError(f"Missing Windows version for {item['gfx']}")
    platforms = snapshot.get("platforms", {})
    if not isinstance(platforms, dict) or not all(platform in platforms for platform in ("windows", "linux")):
        raise ValueError("Documentation snapshot must keep Windows and Linux platform evidence separate")
    windows = platforms.get("windows", {})
    if windows.get("release_support", snapshot["windows_release_support"]) != snapshot["windows_release_support"]:
        raise ValueError("Windows release support must match the platform evidence group")
    if windows.get("therock_status", snapshot["therock_windows_status"]) != snapshot["therock_windows_status"]:
        raise ValueError("TheRock Windows status must match the platform evidence group")
    linux = platforms.get("linux", {})
    for item in linux.get("therock_status", []):
        if item.get("source_id") not in source_ids:
            raise ValueError("Unknown source id in linux therock_status")
        if not item.get("gfx", "").startswith("gfx"):
            raise ValueError("Invalid GFX target in linux therock_status")


def validate_compatibility_matrix(matrix):
    if matrix.get("schema_version") != 1:
        raise ValueError("Unsupported compatibility matrix schema")
    if not matrix.get("generated_at", "").endswith("Z"):
        raise ValueError("Compatibility matrix generation time must be UTC")
    source_ids = set(matrix.get("sources", {}))
    seen = set()
    for target in matrix.get("targets", []):
        gfx = target.get("gfx")
        if not gfx or gfx in seen:
            raise ValueError("Compatibility matrix targets must have unique GFX identifiers")
        seen.add(gfx)
        platforms = target.get("platforms", {})
        if not isinstance(platforms, dict):
            raise ValueError(f"Compatibility matrix platforms must be an object for {gfx}")
        windows = platforms.get("windows", {})
        support = target.get("windows_release_support")
        status = target.get("therock_windows_status")
        if not isinstance(windows, dict):
            raise ValueError(f"Windows platform evidence must be an object for {gfx}")
        if support is not None and windows.get("release_support") != support:
            raise ValueError(f"Windows platform evidence does not match legacy matrix fields for {gfx}")
        if status is not None and windows.get("therock_status") != status:
            raise ValueError(f"Windows platform evidence does not match legacy matrix fields for {gfx}")
        if support and support["source_id"] not in source_ids:
            raise ValueError(f"Unknown release support source for {gfx}")
        if status and status["source_id"] not in source_ids:
            raise ValueError(f"Unknown TheRock source for {gfx}")
        legacy_channels = target.get("package_channels", {})
        if not isinstance(legacy_channels, dict):
            raise ValueError(f"Legacy package channels must be an object for {gfx}")
        for packages in legacy_channels.values():
            if packages["source_id"] not in source_ids:
                raise ValueError(f"Unknown package source for {gfx}")
        for platform, platform_data in platforms.items():
            if not isinstance(platform_data, dict):
                raise ValueError(f"Invalid {platform} platform evidence for {gfx}")
            for packages in platform_data.get("package_channels", {}).values():
                if packages["source_id"] not in source_ids:
                    raise ValueError(f"Unknown {platform} package source for {gfx}")


def validate_history(history):
    if history.get("schema_version") != 2:
        raise ValueError("Unsupported history schema")
    if not history.get("generated_at", "").endswith("Z"):
        raise ValueError("History generation time must be UTC")
    source_ids = set(history.get("sources", {}))
    candidate_ids = set()
    latest = {}
    evidence_values = {
        "artifact": {"artifact_available", "artifact_stale", "not_collected"},
        "documentation": {"documented", "not_applicable", "unsupported", "unknown", "not_collected"},
        "ci": {"ci_verified", "ci_failed", "partial", "not_collected"},
        "resolver": {"resolver_verified", "resolver_failed", "partial", "not_applicable", "not_collected"},
        "runtime": {"runtime_verified", "runtime_failed", "not_applicable", "not_collected"},
        "hardware": {"hardware_verified", "hardware_failed", "not_applicable", "not_collected"},
    }
    for candidate in history.get("candidates", []):
        if candidate["id"] in candidate_ids:
            raise ValueError(f"Duplicate history candidate: {candidate['id']}")
        candidate_ids.add(candidate["id"])
        if candidate["source_id"] not in source_ids:
            raise ValueError(f"Unknown history source: {candidate['source_id']}")
        if candidate["channel"] not in {"stable", "nightly", "staging"}:
            raise ValueError(f"Unsupported history channel: {candidate['channel']}")
        if candidate.get("distribution_family") not in {"therock", "legacy"}:
            raise ValueError(f"Unsupported distribution family: {candidate['id']}")
        if candidate.get("platform") not in {"windows", "linux", "macos", "unknown"}:
            raise ValueError(f"Unsupported candidate platform: {candidate['id']}")
        if candidate.get("framework_compatibility") not in {None, "verified", "unknown", "not_collected", "incompatible"}:
            raise ValueError(f"Unsupported framework compatibility state: {candidate['id']}")
        if candidate.get("gfx_support", "known") not in {"known", "unknown"}:
            raise ValueError(f"Unsupported GFX support state: {candidate['id']}")
        support_scope = candidate.get("gfx_support_scope")
        if support_scope not in {None, "release", "series"}:
            raise ValueError(f"Unsupported GFX support scope: {candidate['id']}")
        support_refs = candidate.get("gfx_support_refs", [])
        if not isinstance(support_refs, list) or not all(isinstance(item, str) for item in support_refs):
            raise ValueError(f"Invalid GFX support references: {candidate['id']}")
        if support_scope and not support_refs:
            raise ValueError(f"Scoped GFX support lacks evidence references: {candidate['id']}")
        if any(reference not in source_ids for reference in support_refs):
            raise ValueError(f"Unknown GFX support evidence: {candidate['id']}")
        if candidate.get("lifecycle") not in {"current", "historical"}:
            raise ValueError(f"Unsupported lifecycle: {candidate['id']}")
        evidence = candidate.get("evidence_status")
        if not isinstance(evidence, dict):
            raise ValueError(f"Missing evidence status: {candidate['id']}")
        for name, values in evidence_values.items():
            if evidence.get(name) not in values:
                raise ValueError(f"Invalid {name} evidence status: {candidate['id']}")
        if not set(candidate["available_gfx_targets"]).issubset(candidate["gfx_targets"]):
            raise ValueError(f"Available targets are not known for {candidate['id']}")
        if candidate.get("gfx_support", "known") == "unknown":
            if candidate["available_gfx_targets"]:
                raise ValueError(f"Unknown GFX support cannot have available targets: {candidate['id']}" )
        elif candidate["artifact_available"] != bool(candidate["available_gfx_targets"]):
            raise ValueError(f"Incorrect artifact availability for {candidate['id']}")
        if candidate["artifact_available"] and evidence["artifact"] != "artifact_available":
            raise ValueError(f"Available artifact has inconsistent evidence status: {candidate['id']}")
        if not candidate["artifact_available"] and evidence["artifact"] == "artifact_available":
            raise ValueError(f"Unavailable artifact has available evidence status: {candidate['id']}")
        if not candidate["python_tags"]:
            raise ValueError(f"Missing Python tags for {candidate['id']}")
        if candidate["distribution_family"] != "legacy":
            key = (candidate["distribution_family"], candidate["platform"], candidate["channel"])
            version = version_key(candidate["rocm_version"])
            if key not in latest or version > latest[key]:
                latest[key] = version
    for candidate in history.get("candidates", []):
        if candidate["distribution_family"] == "legacy":
            expected = "historical"
        else:
            key = (candidate["distribution_family"], candidate["platform"], candidate["channel"])
            expected = "current" if version_key(candidate["rocm_version"]) == latest[key] else "historical"
        if candidate["lifecycle"] != expected:
            raise ValueError(f"Incorrect lifecycle for {candidate['id']}")


def validate_legacy_windows(document):
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported legacy Windows schema")
    if not document.get("generated_at", "").endswith("Z"):
        raise ValueError("Legacy Windows generation time must be UTC")
    source_ids = set(document.get("sources", {}))
    for collection in ("hip_sdk_releases", "hip_sdk_gpu_support", "pytorch_windows_support", "artifact_releases"):
        if not isinstance(document.get(collection), list):
            raise ValueError(f"{collection} must be a list")
        for item in document[collection]:
            if item["source_id"] not in source_ids:
                raise ValueError(f"Unknown legacy source in {collection}: {item['source_id']}")
    for product in document["hip_sdk_gpu_support"]:
        if not product["gfx"].startswith("gfx"):
            raise ValueError(f"Invalid legacy GFX target: {product['gfx']}")
        if product["runtime_status"] not in {"supported", "deprecated", "unsupported", "unknown"}:
            raise ValueError(f"Invalid runtime status: {product['runtime_status']}")
        if product["hip_sdk_status"] not in {"supported", "deprecated", "unsupported", "unknown"}:
            raise ValueError(f"Invalid HIP SDK status: {product['hip_sdk_status']}")
    for release in document["artifact_releases"]:
        for artifact in release["artifacts"]:
            if not artifact["url"].startswith(release["url"]):
                raise ValueError(f"Artifact outside legacy release index: {artifact['url']}")


def validate_legacy_linux(document):
    if document.get("schema_version") != 1 or document.get("distribution_family") != "legacy" or document.get("platform") != "linux":
        raise ValueError("Unsupported legacy Linux schema")
    if not document.get("generated_at", "").endswith("Z"):
        raise ValueError("Legacy Linux generation time must be UTC")
    source_ids = set(document.get("sources", {}))
    for release in document.get("artifact_releases", []):
        if release.get("source_id") not in source_ids:
            raise ValueError(f"Unknown legacy Linux source: {release.get('source_id')}")
        if not release.get("url", "").startswith("https://"):
            raise ValueError(f"Invalid legacy Linux release URL: {release.get('release_id')}")
        for artifact in release.get("artifacts", []):
            if not artifact.get("url", "").startswith(release["url"]):
                raise ValueError(f"Artifact outside legacy Linux release index: {artifact.get('url')}")


def validate_collection_status(document):
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported collection status schema")
    if document.get("distribution_family") not in {"therock", "legacy", "external"}:
        raise ValueError("Invalid collection distribution family")
    for field in ("started_at", "completed_at"):
        if not document.get(field, "").endswith("Z"):
            raise ValueError(f"{field} must be a UTC timestamp")
    source_ids = set()
    for result in document.get("results", []):
        if result["source_id"] in source_ids:
            raise ValueError(f"Duplicate collection result: {result['source_id']}")
        source_ids.add(result["source_id"])
        if result["status"] not in {"passed", "failed"}:
            raise ValueError(f"Invalid collection result: {result['status']}")
        if result["status"] == "passed" and result["error"] is not None:
            raise ValueError(f"Passed source has an error: {result['source_id']}")
        if result["status"] == "failed" and not result["error"]:
            raise ValueError(f"Failed source lacks an error: {result['source_id']}")
        details = result.get("details") or {}
        if details.get("pages_fetched", 0) < 0 or details.get("items_fetched", 0) < 0:
            raise ValueError(f"Invalid collection pagination details: {result['source_id']}")
        if details.get("max_pages") is not None and details["max_pages"] < 1:
            raise ValueError(f"Invalid collection page limit: {result['source_id']}")
        if details.get("reason") not in {None, "page_fetch_failed", "invalid_payload", "pagination_limit"}:
            raise ValueError(f"Invalid collection failure reason: {result['source_id']}")
        if details.get("source_status") not in {None, "fresh", "revalidated", "cached", "not_cached"}:
            raise ValueError(f"Invalid collection source status: {result['source_id']}")
        if details.get("cache_age_seconds") is not None and details["cache_age_seconds"] < 0:
            raise ValueError(f"Invalid collection cache age: {result['source_id']}")


def validate_version_history(document):
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported version history schema")
    if not document.get("generated_at", "").endswith("Z"):
        raise ValueError("Version history generation time must be UTC")
    source_ids = set(document.get("sources", {}))
    release_ids = set()
    latest = {}
    for release in document.get("releases", []):
        if release["id"] in release_ids:
            raise ValueError(f"Duplicate version history release: {release['id']}")
        release_ids.add(release["id"])
        if release["distribution_family"] not in {"therock", "legacy"}:
            raise ValueError(f"Invalid version history family: {release['id']}")
        if release.get("platform") not in {"windows", "linux", "macos", "unknown"}:
            raise ValueError(f"Invalid version history platform: {release['id']}")
        platform_evidence = release.get("platform_evidence")
        if not isinstance(platform_evidence, dict):
            raise ValueError(f"Missing platform evidence: {release['id']}")
        platform = release.get("platform")
        evidence = platform_evidence.get(platform)
        if platform in {"windows", "linux", "macos"}:
            if not isinstance(evidence, dict):
                raise ValueError(f"Missing {platform} evidence: {release['id']}")
            if evidence.get("support") not in {"supported", "unsupported", "unknown"}:
                raise ValueError(f"Invalid {platform} support status: {release['id']}")
            if not isinstance(evidence.get("package_available"), bool):
                raise ValueError(f"Invalid {platform} package status: {release['id']}")
            if evidence.get("ci_verified") not in {True, False, None}:
                raise ValueError(f"Invalid {platform} CI status: {release['id']}")
        for evidence_platform in ("windows", "linux"):
            platform_record = platform_evidence.get(evidence_platform)
            if not isinstance(platform_record, dict):
                raise ValueError(f"Missing {evidence_platform} evidence: {release['id']}")
            if platform_record.get("documentation_status") not in {"available", "archive_missing", "unknown", "not_collected"}:
                raise ValueError(f"Invalid {evidence_platform} documentation status: {release['id']}")
            if platform_record.get("documentation_status") == "available" and not platform_record.get("documentation_url"):
                raise ValueError(f"Available {evidence_platform} documentation has no URL: {release['id']}")
        if platform == "windows":
            if not isinstance(evidence, dict):
                raise ValueError(f"Missing windows evidence: {release['id']}")
            if "windows_support" in release and evidence.get("support") != release["windows_support"]:
                raise ValueError(f"Windows support evidence mismatch: {release['id']}")
            if "windows_package_available" in release and evidence.get("package_available") != release["windows_package_available"]:
                raise ValueError(f"Windows package evidence mismatch: {release['id']}")
            if "windows_ci_verified" in release and evidence.get("ci_verified") != release["windows_ci_verified"]:
                raise ValueError(f"Windows CI evidence mismatch: {release['id']}")
        if release.get("channel") not in {"stable", "nightly", "staging", "unknown"}:
            raise ValueError(f"Invalid release channel: {release['id']}")
        if "windows_support" in release and release["windows_support"] not in {"supported", "unsupported", "unknown"}:
            raise ValueError(f"Invalid Windows support status: {release['id']}")
        if release["documentation_status"] not in {"available", "archive_missing", "unknown", "not_collected"}:
            raise ValueError(f"Invalid documentation status: {release['id']}")
        if release["documentation_status"] == "available" and not release["documentation_url"]:
            raise ValueError(f"Available documentation has no URL: {release['id']}")
        if not set(release["source_ids"]).issubset(source_ids):
            raise ValueError(f"Unknown version history source: {release['id']}")
        if not release["first_observed_at"].endswith("Z") or not release["last_observed_at"].endswith("Z"):
            raise ValueError(f"Invalid version history observation time: {release['id']}")
        if release["distribution_family"] != "legacy":
            family = (release["distribution_family"], release["platform"], release["channel"])
            version = version_key(release["version"])
            if family not in latest or version > latest[family]:
                latest[family] = version
    for release in document.get("releases", []):
        if release["distribution_family"] == "legacy":
            expected = "historical"
        else:
            expected = "current" if version_key(release["version"]) == latest[(release["distribution_family"], release["platform"], release["channel"])] else "historical"
        if release["lifecycle"] != expected:
            raise ValueError(f"Incorrect version lifecycle: {release['id']}")
    seen_gpu = set()
    for support in document.get("therock_gpu_support", []):
        key = (support["version"], support["gfx"])
        if key in seen_gpu:
            raise ValueError(f"Duplicate TheRock GPU history: {support['version']} {support['gfx']}")
        seen_gpu.add(key)
        if support["distribution_family"] != "therock" or support["source_id"] not in source_ids:
            raise ValueError(f"Invalid TheRock GPU history source: {support['version']} {support['gfx']}")


def validate_source_manifest(document):
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported source manifest schema")
    if not document.get("generated_at", "").endswith("Z"):
        raise ValueError("Source manifest generation time must be UTC")
    urls = set()
    for response in document.get("responses", []):
        if response["url"] in urls:
            raise ValueError(f"Duplicate source response: {response['url']}")
        urls.add(response["url"])
        if not response["url"].startswith("https://"):
            raise ValueError(f"Source response URL must use HTTPS: {response['url']}")
        if len(response["sha256"]) != 64 or any(character not in "0123456789abcdef" for character in response["sha256"]):
            raise ValueError(f"Invalid source response hash: {response['url']}")
        if not response["observed_at"].endswith("Z"):
            raise ValueError(f"Source response observation time must be UTC: {response['url']}")


def validate_package_observations(document):
    """Validate cross-field and semantic invariants for Contract v2 package observations."""

    if document.get("schema_version") != 1:
        raise ValueError("Unsupported package observations schema")
    source_ids = set(document.get("sources", {}))
    seen_ids = set()
    latest = {}
    for record in document.get("packages", []):
        rec_id = record["id"]
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate package observation: {rec_id}")
        seen_ids.add(rec_id)
        if record["source_id"] not in source_ids:
            raise ValueError(f"Unknown package observation source: {record['source_id']}")
        if record["distribution_family"] == "legacy" and record["record_kind"] != "historical":
            raise ValueError(f"Legacy package observation must be historical: {rec_id}")
        artifacts = record.get("artifacts", ())
        if record.get("availability") == "available" and not artifacts:
            raise ValueError(f"Available package observation must include artifacts: {rec_id}")
        for artifact in artifacts:
            has_meta = artifact.get("metadata") is not None
            if (artifact.get("metadata_status") == "collected") != has_meta:
                raise ValueError(f"Inconsistent artifact metadata status: {rec_id}")
        if record.get("availability") == "available":
            scope = (record["distribution_family"], record["platform"], record["channel"], record["package_name"])
            ver = version_key(record["version"])
            if scope not in latest or ver > latest[scope]:
                latest[scope] = ver
    for record in document.get("packages", []):
        scope = (record["distribution_family"], record["platform"], record["channel"], record["package_name"])
        expected_latest = (
            record.get("availability") == "available"
            and scope in latest
            and version_key(record["version"]) == latest[scope]
        )
        if record.get("is_latest") != expected_latest:
            raise ValueError(f"Incorrect is_latest flag for {record['id']}")


def validate_v2_compatibility_matrix(matrix):
    """Validate semantic invariants for Contract v2 compatibility matrix."""

    if matrix.get("schema_version") != 2:
        raise ValueError("Unsupported v2 compatibility matrix schema")
    source_ids = set(matrix.get("sources", {}))
    seen = set()
    for target in matrix.get("targets", []):
        gfx = target.get("gfx")
        if not gfx or gfx in seen:
            raise ValueError("Compatibility matrix targets must have unique GFX identifiers")
        seen.add(gfx)
        for alias in ("windows_release_support", "therock_windows_status", "package_channels"):
            if alias in target:
                raise ValueError(f"Contract v2 matrix forbids top-level Windows alias: {alias}")
        for platform_data in (target.get("platforms") or {}).values():
            for field in ("release_support", "therock_status"):
                entry = platform_data.get(field)
                if entry and entry.get("source_id") not in source_ids:
                    raise ValueError(f"Unknown {field} source for {gfx}")
            for packages in (platform_data.get("package_channels") or {}).values():
                if packages["source_id"] not in source_ids:
                    raise ValueError(f"Unknown package source for {gfx}")


def validate_v2_documentation_snapshot(snapshot):
    """Validate semantic invariants for Contract v2 documentation snapshot."""

    if snapshot.get("schema_version") != 2:
        raise ValueError("Unsupported v2 documentation snapshot schema")
    for alias in ("windows_release_support", "therock_windows_status"):
        if alias in snapshot:
            raise ValueError(f"Contract v2 documentation forbids top-level Windows alias: {alias}")
    source_ids = set(snapshot.get("sources", {}))
    for item in snapshot.get("products", ()):
        if item.get("source_id") not in source_ids:
            raise ValueError("Unknown source id in products")
    for platform_data in (snapshot.get("platforms") or {}).values():
        for field in ("release_support", "therock_status"):
            for item in platform_data.get(field, ()):
                if item.get("source_id") not in source_ids:
                    raise ValueError(f"Unknown source id in {field}")


def validate_v2_version_history(document):
    """Validate semantic invariants for Contract v2 version history."""

    if document.get("schema_version") != 2:
        raise ValueError("Unsupported v2 version history schema")
    source_ids = set(document.get("sources", {}))
    seen_ids = set()
    latest = {}
    for release in document.get("releases", ()):
        rel_id = release["id"]
        if rel_id in seen_ids:
            raise ValueError(f"Duplicate v2 version history release: {rel_id}")
        seen_ids.add(rel_id)
        for alias in ("windows_support", "windows_package_available", "windows_ci_verified", "lifecycle", "package_artifacts"):
            if alias in release:
                raise ValueError(f"Contract v2 version history forbids legacy field: {alias}")
        for ev_platform, ev_data in (release.get("platform_evidence") or {}).items():
            if "package_available" in ev_data:
                raise ValueError(f"Contract v2 platform_evidence forbids package_available: {rel_id} ({ev_platform})")
        current_count = release.get("current_package_artifacts", 0)
        if (release.get("availability") == "available") != (current_count > 0):
            raise ValueError(f"Inconsistent availability and current_package_artifacts: {rel_id}")
        plat_ev = (release.get("platform_evidence") or {}).get(release.get("platform")) or {}
        if release.get("availability") == "available" and not plat_ev.get("package_observed"):
            raise ValueError(f"Available release must have package_observed=True: {rel_id}")
        if not set(release.get("source_ids", ())).issubset(source_ids):
            raise ValueError(f"Unknown version history source: {rel_id}")
        if release.get("documentation_status") == "available" and not release.get("documentation_url"):
            raise ValueError(f"Available documentation has no URL: {rel_id}")
        if release["distribution_family"] == "legacy":
            if release["record_kind"] != "historical":
                raise ValueError(f"Legacy version history release must be historical: {rel_id}")
            if release["availability"] != "unknown":
                raise ValueError(f"Legacy version history release must have unknown availability: {rel_id}")
        if release.get("availability") == "available":
            scope = (release["distribution_family"], release["platform"], release["channel"])
            ver = version_key(release["version"])
            if scope not in latest or ver > latest[scope]:
                latest[scope] = ver
    for release in document.get("releases", ()):
        scope = (release["distribution_family"], release["platform"], release["channel"])
        expected_latest = (
            release.get("availability") == "available"
            and scope in latest
            and version_key(release["version"]) == latest[scope]
        )
        if release.get("is_latest") != expected_latest:
            raise ValueError(f"Incorrect v2 is_latest flag: {release['id']}")
    seen_gpu = set()
    for support in document.get("therock_gpu_support", ()):
        key = (support["version"], support["gfx"])
        if key in seen_gpu:
            raise ValueError(f"Duplicate TheRock GPU history: {support['version']} {support['gfx']}")
        seen_gpu.add(key)
        if support.get("source_id") not in source_ids:
            raise ValueError(f"Invalid TheRock GPU history source: {support['version']} {support['gfx']}")
