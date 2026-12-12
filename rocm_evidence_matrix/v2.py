"""Contract v2 observation-only builders and catalog index."""

from __future__ import annotations

from collections.abc import Collection
from email.parser import Parser
import hashlib
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from packaging.version import Version

from .persistence import atomic_write_json
from .simple_index import version_key
from .source_adapter import monotonic_generated_at, utc_now


V2_REQUIRED_ARTIFACT_IDS = frozenset(
    {
        "package_observations",
        "compatibility_matrix",
        "documentation",
        "version_history",
        "extension_catalog",
    }
)

_ROCM_VERSION_RE = re.compile(r"(?:^|[.+-])rocm(\d+(?:\.\d+)+(?:[a-z]+\d+)?)", re.IGNORECASE)
_DEVICE_PREFIX_BY_PACKAGE = {
    "rocm": "rocm-sdk-device-",
    "rocm-sdk-core": "rocm-sdk-device-",
    "rocm-sdk-libraries": "rocm-sdk-device-",
    "torch": "amd-torch-device-",
    "torchvision": "amd-torchvision-device-",
}


def parse_core_metadata(raw_text: str, source_url: str) -> dict:
    """Parse plain-text PEP 658 METADATA preserving raw Requires-Dist and markers."""

    message = Parser().parsestr(raw_text)
    requires_python = message.get("Requires-Python")
    provides_extra = sorted({value.strip() for value in (message.get_all("Provides-Extra") or ()) if value.strip()})
    requires_dist = [value.strip() for value in (message.get_all("Requires-Dist") or ()) if value.strip()]
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    return {
        "source_url": source_url,
        "metadata_sha256": digest,
        "requires_python": requires_python.strip() if isinstance(requires_python, str) and requires_python.strip() else None,
        "provides_extra": provides_extra,
        "requires_dist": requires_dist,
    }


def _artifact_sha256(url: str) -> str | None:
    fragment = parse_qs(urlparse(url).fragment)
    values = fragment.get("sha256") or ()
    candidate = values[0].lower() if values else ""
    if len(candidate) == 64 and all(ch in "0123456789abcdef" for ch in candidate):
        return candidate
    return None


def _rocm_version_for(package_name: str, version: str) -> str | None:
    match = _ROCM_VERSION_RE.search(str(version or ""))
    if match:
        return match.group(1)
    if package_name in {"rocm", "rocm-sdk-core", "rocm-sdk-libraries", "rocm-sdk-devel"} or package_name.startswith("rocm-sdk-device-"):
        return str(version)
    return None


def _observed_device_packages(snapshot: dict, package_name: str) -> dict[str, list[str]]:
    prefix = _DEVICE_PREFIX_BY_PACKAGE.get(package_name)
    if not prefix:
        return {}
    packages = snapshot.get("packages") or {}
    observed: dict[str, list[str]] = {}
    for target in snapshot.get("gfx_targets") or ():
        gfx = target.get("gfx")
        if not gfx:
            continue
        names = [
            name
            for name in target.get("device_packages") or ()
            if name.startswith(prefix) and packages.get(name)
        ]
        if names:
            observed[gfx] = sorted(names)
    return {gfx: observed[gfx] for gfx in sorted(observed)}


def _assign_is_latest(records: list[dict]) -> None:
    """Set is_latest using PEP 440 comparison over currently available versions only."""

    latest: dict[tuple[str, str, str, str], tuple[int, Version, str]] = {}
    for record in records:
        if record.get("availability") != "available":
            continue
        scope = (
            record["distribution_family"],
            record["platform"],
            record["channel"],
            record["package_name"],
        )
        ver = version_key(record["version"])
        if scope not in latest or ver > latest[scope]:
            latest[scope] = ver
    for record in records:
        scope = (
            record["distribution_family"],
            record["platform"],
            record["channel"],
            record["package_name"],
        )
        record["is_latest"] = (
            record.get("availability") == "available"
            and scope in latest
            and version_key(record["version"]) == latest[scope]
        )


def build_package_observations(
    existing: dict | None,
    package_snapshots: list[dict],
    passed_source_ids: Collection[str],
    observed_at: str,
    *,
    failed_source_ids: Collection[str] = frozenset(),
    metadata_by_url: dict[str, dict] | None = None,
    source_provenance: dict[str, dict] | None = None,
) -> dict:
    """Build observation-only per-package records without generating candidate combinations."""

    existing = existing or {"schema_version": 1, "sources": {}, "packages": []}
    metadata_by_url = metadata_by_url or {}
    source_provenance = source_provenance or {}
    unparseable_records: list[dict] = []
    records: dict[str, dict] = {
        item["id"]: {
            **item,
            "artifacts": [dict(art) for art in item.get("artifacts", ())],
            "observed_device_packages": {k: list(v) for k, v in (item.get("observed_device_packages") or {}).items()},
        }
        for item in existing.get("packages", ())
    }
    sources: dict[str, dict] = {k: dict(v) for k, v in (existing.get("sources") or {}).items()}

    rolling_passed_ids: set[str] = set()
    for snapshot in package_snapshots:
        src = snapshot["source"]
        sid = f"packages-{src['id']}"
        if sid in passed_source_ids and src.get("retention") == "rolling":
            rolling_passed_ids.add(sid)

    # Rolling sources only replace prior records when that exact source succeeded.
    for rec_id in list(records):
        if records[rec_id]["source_id"] in rolling_passed_ids:
            del records[rec_id]

    # Mark prior records according to whether their source passed or failed.
    for record in records.values():
        sid = record["source_id"]
        if sid in failed_source_ids:
            record["availability"] = "unknown"
            for artifact in record["artifacts"]:
                artifact["availability"] = "unknown"
        elif sid in passed_source_ids:
            if record.get("record_kind") == "historical":
                record["availability"] = "unknown"
            else:
                record["availability"] = "unavailable"
                for artifact in record["artifacts"]:
                    artifact["availability"] = "unavailable"

    for sid in sorted(failed_source_ids):
        if sid in sources:
            sources[sid]["collection_status"] = "failed"

    for snapshot in package_snapshots:
        src = snapshot["source"]
        sid = f"packages-{src['id']}"
        if sid not in passed_source_ids:
            continue
        family = src.get("distribution_family", "therock")
        platform = src["platform"]
        channel = src["channel"]
        snap_observed = snapshot.get("last_observed_at") or observed_at
        source_entry = {
            "id": sid,
            "distribution_family": family,
            "platform": platform,
            "channel": channel,
            "url": src["url"],
            "observed_at": snap_observed,
            "collection_status": "passed",
        }
        if src.get("retention") in {"forever", "rolling"}:
            source_entry["retention"] = src["retention"]
        prov = source_provenance.get(sid) or {}
        for pkey in ("run_id", "snapshot_path", "snapshot_sha256", "root_response_sha256"):
            val = prov.get(pkey) or snapshot.get(pkey)
            if val is not None:
                source_entry[pkey] = val
        sources[sid] = source_entry

        for pkg_name, raw_unparseable in sorted((snapshot.get("unparseable_artifacts") or {}).items()):
            for uitem in raw_unparseable or ():
                unparseable_records.append(
                    {
                        "source_id": sid,
                        "package_name": pkg_name,
                        **{k: v for k, v in uitem.items() if v is not None},
                    }
                )

        for package_name, raw_artifacts in sorted((snapshot.get("packages") or {}).items()):
            if not raw_artifacts:
                continue
            by_version: dict[str, list[dict]] = {}
            for art in raw_artifacts:
                ver = art.get("version")
                if ver:
                    by_version.setdefault(ver, []).append(art)

            device_pkgs = _observed_device_packages(snapshot, package_name)
            for ver, ver_artifacts in sorted(by_version.items(), key=lambda pair: version_key(pair[0])):
                rec_id = f"{family}:{platform}:{channel}:{package_name}:{ver}"
                prior = records.get(rec_id)
                prior_arts = {a["url"]: a for a in prior["artifacts"]} if prior else {}
                merged_arts: dict[str, dict] = {
                    url: {**art, "availability": "unavailable"} for url, art in prior_arts.items()
                }
                for art in ver_artifacts:
                    url = art["url"]
                    meta = metadata_by_url.get(url)
                    prior_art = prior_arts.get(url)
                    if meta is not None:
                        meta_status = "collected"
                    elif prior_art and prior_art.get("metadata_status") == "collected" and prior_art.get("metadata"):
                        meta = prior_art["metadata"]
                        meta_status = "collected"
                    else:
                        meta_status = "not_published"
                    art_entry = {
                        "filename": art["filename"],
                        "url": url,
                        "sha256": art.get("sha256") or _artifact_sha256(url) or (prior_art.get("sha256") if prior_art else None),
                        "python_tag": art["python_tag"],
                        "abi_tag": art["abi_tag"],
                        "platform_tag": art["platform_tag"],
                        "availability": "available",
                        "metadata_status": meta_status,
                        "metadata": meta,
                    }
                    for opt_key in (
                        "artifact_kind",
                        "build_tag",
                        "python_tags",
                        "abi_tags",
                        "platform_tags",
                        "requires_python",
                        "yanked",
                        "core_metadata",
                    ):
                        if art.get(opt_key) is not None:
                            art_entry[opt_key] = art[opt_key]
                    merged_arts[url] = art_entry
                artifacts_list = sorted(merged_arts.values(), key=lambda a: (a["filename"], a["url"]))
                records[rec_id] = {
                    "id": rec_id,
                    "distribution_family": family,
                    "platform": platform,
                    "channel": channel,
                    "record_kind": "historical" if family == "legacy" else "active",
                    "availability": "available",
                    "is_latest": False,
                    "package_name": package_name,
                    "version": ver,
                    "rocm_version": _rocm_version_for(package_name, ver),
                    "source_id": sid,
                    "first_observed_at": prior["first_observed_at"] if prior else snap_observed,
                    "last_observed_at": snap_observed,
                    "artifacts": artifacts_list,
                    "observed_device_packages": device_pkgs,
                }

    package_list = sorted(
        records.values(),
        key=lambda r: (
            r["distribution_family"],
            r["platform"],
            r["channel"],
            r["package_name"],
            version_key(r["version"]),
            r["id"],
        ),
    )
    _assign_is_latest(package_list)
    result_doc = {
        "schema_version": 1,
        "generated_at": monotonic_generated_at(existing, observed_at),
        "sources": {k: sources[k] for k in sorted(sources)},
        "packages": package_list,
    }
    if unparseable_records:
        result_doc["unparseable_artifacts"] = sorted(
            unparseable_records, key=lambda r: (r["source_id"], r["package_name"], r["filename"], r["url"])
        )
    return result_doc


def migrate_stable_history_observations(observations: dict, history_v1: dict | None) -> dict:
    """Backfill historical TheRock Stable versions and first_observed_at without fabricating wheel URLs."""

    if not history_v1:
        return observations
    sources = {k: dict(v) for k, v in (observations.get("sources") or {}).items()}
    records = {item["id"]: dict(item) for item in observations.get("packages", ())}
    history_sources = history_v1.get("sources") or {}

    grouped: dict[tuple[str, str, str, str], dict] = {}
    for cand in history_v1.get("candidates", ()):
        if cand.get("distribution_family") != "therock" or cand.get("channel") != "stable":
            continue
        platform = cand.get("platform")
        if platform not in {"windows", "linux"}:
            continue
        sid = cand.get("source_id")
        if not sid:
            continue
        first_at = cand.get("first_observed_at")
        last_at = cand.get("last_observed_at")
        py_tags = list(cand.get("python_tags") or ())
        gfx_targets = list(cand.get("gfx_targets") or ())
        pairs = (
            ("torch", cand.get("torch_version")),
            ("torchvision", cand.get("torchvision_version")),
            ("torchaudio", cand.get("torchaudio_version")),
            ("rocm", cand.get("rocm_version")),
        )
        for pkg_name, ver in pairs:
            if not ver:
                continue
            key = (platform, "stable", pkg_name, ver)
            entry = grouped.get(key)
            if entry is None:
                grouped[key] = {
                    "source_id": sid,
                    "rocm_version": cand.get("rocm_version"),
                    "first_observed_at": first_at,
                    "last_observed_at": last_at,
                    "python_tags": set(py_tags),
                    "gfx_targets": set(gfx_targets),
                }
            else:
                if first_at and (not entry["first_observed_at"] or first_at < entry["first_observed_at"]):
                    entry["first_observed_at"] = first_at
                if last_at and (not entry["last_observed_at"] or last_at > entry["last_observed_at"]):
                    entry["last_observed_at"] = last_at
                entry["python_tags"].update(py_tags)
                entry["gfx_targets"].update(gfx_targets)

    for (platform, channel, pkg_name, ver), info in grouped.items():
        rec_id = f"therock:{platform}:{channel}:{pkg_name}:{ver}"
        existing_rec = records.get(rec_id)
        if existing_rec is not None:
            if info["first_observed_at"] and info["first_observed_at"] < existing_rec["first_observed_at"]:
                existing_rec["first_observed_at"] = info["first_observed_at"]
            continue
        sid = info["source_id"]
        if sid not in sources:
            hsrc = history_sources.get(sid) or {}
            sources[sid] = {
                "id": sid,
                "distribution_family": "therock",
                "platform": hsrc.get("platform", platform),
                "channel": hsrc.get("channel", channel),
                "url": hsrc.get("url", "https://stable.repo.amd.com/rocm/whl-next/"),
                "observed_at": hsrc.get("observed_at") or info["last_observed_at"] or observations["generated_at"],
                "collection_status": "not_collected",
            }
        records[rec_id] = {
            "id": rec_id,
            "distribution_family": "therock",
            "platform": platform,
            "channel": channel,
            "record_kind": "historical",
            "availability": "unknown",
            "is_latest": False,
            "package_name": pkg_name,
            "version": ver,
            "rocm_version": info["rocm_version"],
            "source_id": sid,
            "first_observed_at": info["first_observed_at"] or observations["generated_at"],
            "last_observed_at": info["last_observed_at"] or observations["generated_at"],
            "artifacts": [],
            "observed_device_packages": {},
            "observed_python_tags": sorted(info["python_tags"]),
            "observed_gfx_targets": sorted(info["gfx_targets"]),
        }

    package_list = sorted(
        records.values(),
        key=lambda r: (
            r["distribution_family"],
            r["platform"],
            r["channel"],
            r["package_name"],
            version_key(r["version"]),
            r["id"],
        ),
    )
    _assign_is_latest(package_list)
    return {
        **observations,
        "sources": {k: sources[k] for k in sorted(sources)},
        "packages": package_list,
    }


def build_v2_matrix(matrix_v1: dict) -> dict:
    """Project compatibility matrix into Contract v2 without top-level Windows aliases."""

    targets = []
    for row in matrix_v1.get("targets", ()):
        targets.append(
            {
                "gfx": row["gfx"],
                "products": list(row.get("products", ())),
                "platforms": {
                    plat: {
                        "package_channels": dict(pdata.get("package_channels", {})),
                        **({"release_support": pdata["release_support"]} if "release_support" in pdata else {}),
                        **({"therock_status": pdata["therock_status"]} if "therock_status" in pdata else {}),
                    }
                    for plat, pdata in sorted((row.get("platforms") or {}).items())
                },
            }
        )
    return {
        "schema_version": 2,
        "generated_at": matrix_v1["generated_at"],
        "sources": dict(matrix_v1.get("sources", {})),
        "targets": targets,
    }


def build_v2_documentation(documentation_v1: dict) -> dict:
    """Project documentation snapshot into Contract v2 without top-level Windows aliases."""

    return {
        "schema_version": 2,
        "last_observed_at": documentation_v1["last_observed_at"],
        "sources": dict(documentation_v1.get("sources", {})),
        "products": list(documentation_v1.get("products", ())),
        "platforms": {
            plat: {
                "release_support": list(pdata.get("release_support", ())),
                "therock_status": list(pdata.get("therock_status", ())),
            }
            for plat, pdata in sorted((documentation_v1.get("platforms") or {}).items())
        },
        "framework_compatibility": list(documentation_v1.get("framework_compatibility", ())),
    }


def _matches_release_rocm(observed_rocm: str | None, release_version: str) -> bool:
    if not observed_rocm or not release_version:
        return False
    base = re.match(r"(\d+(?:\.\d+){1,2})", str(observed_rocm))
    if not base:
        return False
    observed_base = base.group(1)
    if observed_base == release_version:
        return True
    obs_series = ".".join(observed_base.split(".")[:2])
    rel_series = ".".join(release_version.split(".")[:2])
    if len(release_version.split(".")) == 2 and obs_series == release_version:
        return True
    if len(observed_base.split(".")) == 2 and rel_series == observed_base:
        return True
    return False


def build_v2_version_history(version_history_v1: dict, package_observations: dict | None = None) -> dict:
    """Project version history into Contract v2 with clear current vs historical observation semantics."""

    active_artifacts_by_scope: dict[tuple[str, str], list[tuple[str, int]]] = {}
    observed_series: dict[tuple[str, str, str], dict] = {}
    if package_observations is not None:
        for pkg in package_observations.get("packages", ()):
            if (
                pkg.get("distribution_family") == "therock"
                and pkg.get("record_kind") == "active"
                and pkg.get("availability") == "available"
                and pkg.get("rocm_version")
            ):
                avail_count = sum(1 for a in pkg.get("artifacts", ()) if a.get("availability") == "available")
                if avail_count > 0:
                    scope = (pkg["platform"], pkg["channel"])
                    rocm_ver = str(pkg["rocm_version"])
                    active_artifacts_by_scope.setdefault(scope, []).append((rocm_ver, avail_count))
                    base_match = re.match(r"(\d+(?:\.\d+){1,2})", rocm_ver)
                    if base_match:
                        base_ver = base_match.group(1)
                        key = (pkg["platform"], pkg["channel"], base_ver)
                        info = observed_series.setdefault(
                            key,
                            {
                                "current_count": 0,
                                "source_ids": set(),
                                "first_observed_at": None,
                                "last_observed_at": None,
                            },
                        )
                        info["current_count"] += avail_count
                        if pkg.get("source_id"):
                            info["source_ids"].add(pkg["source_id"])
                        first_at = pkg.get("first_observed_at")
                        last_at = pkg.get("last_observed_at")
                        if first_at and (info["first_observed_at"] is None or first_at < info["first_observed_at"]):
                            info["first_observed_at"] = first_at
                        if last_at and (info["last_observed_at"] is None or last_at > info["last_observed_at"]):
                            info["last_observed_at"] = last_at

    releases = []
    for item in version_history_v1.get("releases", ()):
        family = item["distribution_family"]
        if family == "legacy":
            continue
        platform = item["platform"]
        channel = item["channel"]
        version = item["version"]
        raw_platform_evidence = item.get("platform_evidence") or {}
        historical_count = int(
            item.get("historical_package_artifacts", item.get("package_artifacts", 0))
        )
        if package_observations is not None:
            current_count = sum(
                count
                for obs_rocm, count in active_artifacts_by_scope.get((platform, channel), ())
                if _matches_release_rocm(obs_rocm, version)
            )
            # Latest-version-only snapshots cannot prove absence on older or legacy indexes.
            availability = "available" if current_count > 0 else "unknown"
            record_kind = "active"
        else:
            plat_ev = raw_platform_evidence.get(platform) or {}
            if "current_package_artifacts" in item:
                current_count = int(item.get("current_package_artifacts", 0))
            else:
                current_count = historical_count if plat_ev.get("package_available") else 0
            availability = "available" if current_count > 0 else "unknown"
            record_kind = "active"

        v2_platform_evidence = {}
        for ev_platform, ev_data in raw_platform_evidence.items():
            observed = bool(ev_data.get("package_observed", ev_data.get("package_available")))
            if ev_platform == platform and (current_count > 0 or historical_count > 0):
                observed = True
            v2_platform_evidence[ev_platform] = {
                "support": ev_data.get("support", "unknown"),
                "package_observed": observed,
                "ci_verified": ev_data.get("ci_verified"),
                "documentation_status": ev_data.get("documentation_status", "not_collected"),
                "documentation_url": ev_data.get("documentation_url"),
            }

        releases.append(
            {
                "id": item["id"],
                "distribution_family": family,
                "platform": platform,
                "platform_evidence": v2_platform_evidence,
                "version": version,
                "channel": channel,
                "release_date": item.get("release_date"),
                "record_kind": record_kind,
                "availability": availability,
                "is_latest": False,
                "documentation_status": item["documentation_status"],
                "documentation_url": item.get("documentation_url"),
                "source_ids": list(item.get("source_ids", ())),
                "gpu_support_observations": item.get("gpu_support_observations", 0),
                "framework_support_observations": item.get("framework_support_observations", 0),
                "current_package_artifacts": current_count,
                "historical_package_artifacts": historical_count,
                "first_observed_at": item["first_observed_at"],
                "last_observed_at": item["last_observed_at"],
            }
        )

    merged_sources = dict(version_history_v1.get("sources", {}))
    obs_sources = (package_observations or {}).get("sources") or {}
    existing_ids = {rel["id"] for rel in releases}
    fallback_ts = version_history_v1["generated_at"]
    for (obs_platform, obs_channel, base_ver), info in sorted(observed_series.items()):
        if any(
            rel["distribution_family"] == "therock"
            and rel["platform"] == obs_platform
            and rel["channel"] == obs_channel
            and _matches_release_rocm(base_ver, rel["version"])
            for rel in releases
        ):
            continue
        candidate_id = f"therock:{base_ver}" if obs_platform == "windows" else f"therock:{obs_platform}:{base_ver}"
        if candidate_id in existing_ids:
            candidate_id = f"therock:{obs_platform}:{obs_channel}:{base_ver}"
        existing_ids.add(candidate_id)
        for sid in info["source_ids"]:
            if sid not in merged_sources and sid in obs_sources:
                merged_sources[sid] = dict(obs_sources[sid])
        synth_source_ids = sorted(sid for sid in info["source_ids"] if sid in merged_sources)
        synth_platform_evidence = {
            plat: {
                "support": "unknown",
                "package_observed": plat == obs_platform,
                "ci_verified": None,
                "documentation_status": "not_collected",
                "documentation_url": None,
            }
            for plat in ("linux", "windows")
        }
        releases.append(
            {
                "id": candidate_id,
                "distribution_family": "therock",
                "platform": obs_platform,
                "platform_evidence": synth_platform_evidence,
                "version": base_ver,
                "channel": obs_channel,
                "release_date": None,
                "record_kind": "active",
                "availability": "available",
                "is_latest": False,
                "documentation_status": "not_collected",
                "documentation_url": None,
                "source_ids": synth_source_ids,
                "gpu_support_observations": 0,
                "framework_support_observations": 0,
                "current_package_artifacts": info["current_count"],
                "historical_package_artifacts": 0,
                "first_observed_at": info["first_observed_at"] or fallback_ts,
                "last_observed_at": info["last_observed_at"] or fallback_ts,
            }
        )

    releases.sort(
        key=lambda item: (
            item["distribution_family"],
            version_key(item["version"]),
            item["platform"],
            item["channel"],
            item["id"],
        )
    )

    latest: dict[tuple[str, str, str], tuple[int, Version, str]] = {}
    for rel in releases:
        if rel["availability"] != "available":
            continue
        scope = (rel["distribution_family"], rel["platform"], rel["channel"])
        ver = version_key(rel["version"])
        if scope not in latest or ver > latest[scope]:
            latest[scope] = ver
    for rel in releases:
        scope = (rel["distribution_family"], rel["platform"], rel["channel"])
        rel["is_latest"] = (
            rel["availability"] == "available"
            and scope in latest
            and version_key(rel["version"]) == latest[scope]
        )

    return {
        "schema_version": 2,
        "generated_at": version_history_v1["generated_at"],
        "sources": {k: merged_sources[k] for k in sorted(merged_sources)},
        "releases": releases,
        "therock_gpu_support": list(version_history_v1.get("therock_gpu_support", ())),
    }


V2_ARTIFACTS = (
    ("package_observations", "data/package-observations.json", "schemas/package-observations.schema.json"),
    ("compatibility_matrix", "data/matrix.json", "schemas/compatibility-matrix-v2.schema.json"),
    ("documentation", "data/documentation.json", "schemas/documentation-snapshot-v2.schema.json"),
    ("version_history", "data/version-history.json", "schemas/version-history-v2.schema.json"),
    ("package_snapshots", "data/therock/snapshots", "schemas/package-snapshot.schema.json"),
    ("extension_history", "data/extension-version-history.json", "schemas/extension-history.schema.json"),
    ("extension_catalog", "data/extensions/catalog.json", "schemas/extension-catalog.schema.json"),
    ("extension_artifact_history", "data/extensions/artifact-history.json", "schemas/extension-catalog.schema.json"),
    ("extension_snapshots", "data/extensions/snapshots", "schemas/extension-snapshot.schema.json"),
    ("extension_status", "data/extensions/status.json", "schemas/collection-status.schema.json"),
    ("source_manifest", "data/observations/source-responses.json", "schemas/source-manifest.schema.json"),
    ("collection_status:therock", "data/therock/status.json", "schemas/collection-status.schema.json"),
)


def _canonical_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def build_v2_catalog(root: str | Path = ".") -> dict:
    """Build Contract v2 machine-readable catalog index (excludes application profiles)."""

    import json

    root = Path(root)
    artifacts = []
    platforms = set()
    families = set()
    channels = set()
    timestamps = []
    for artifact_id, relative_path, schema in V2_ARTIFACTS:
        path = root / relative_path
        paths = sorted(path.glob("*.json")) if path.is_dir() else ([path] if path.exists() else [])
        for item in paths:
            value = json.loads(item.read_text(encoding="utf-8"))
            if path.is_dir() and value.get("source", {}).get("enabled", True) is False:
                continue
            timestamp = value.get("generated_at") or value.get("last_observed_at")
            if timestamp:
                timestamps.append(timestamp)
            source = value.get("source", {})
            for container in (value, source):
                if container.get("distribution_family"):
                    families.add(container["distribution_family"])
                if container.get("platform"):
                    platforms.add(container["platform"])
                if container.get("channel"):
                    channels.add(container["channel"])
            records = list(value.get("releases") or ())
            if isinstance(value.get("packages"), list):
                records.extend(value["packages"])
            for record in records:
                if isinstance(record, dict):
                    if record.get("platform"):
                        platforms.add(record["platform"])
                    if record.get("distribution_family"):
                        families.add(record["distribution_family"])
                    if record.get("channel"):
                        channels.add(record["channel"])
            artifacts.append(
                {
                    "id": artifact_id if not path.is_dir() else f"{artifact_id}:{item.stem}",
                    "path": item.relative_to(root).as_posix(),
                    "schema": schema,
                    "schema_version": value.get("schema_version"),
                    "sha256": hashlib.sha256(_canonical_bytes(item)).hexdigest(),
                }
            )
    if any(item["id"] == "package_observations" for item in artifacts):
        from .provenance import validate_publication

        validate_publication(
            lambda name: (root / name).read_bytes(),
            {item["path"]: item["id"] for item in artifacts},
        )
    return {
        "schema_version": 2,
        "generated_at": max(timestamps) if timestamps else utc_now(),
        "dimensions": {
            "distribution_families": sorted(families),
            "platforms": sorted(platforms),
            "channels": sorted(channels),
        },
        "artifacts": artifacts,
    }


def write_v2_catalog(root: str | Path = ".", output: str | Path = "data/catalog.json") -> Path:
    path = Path(root) / output
    catalog = build_v2_catalog(root)
    required = V2_REQUIRED_ARTIFACT_IDS | {"collection_status:therock"}
    if missing := required - {item["id"] for item in catalog["artifacts"]}:
        raise ValueError(f"Catalog is missing required publication evidence: {', '.join(sorted(missing))}")
    atomic_write_json(catalog, path)
    return path
