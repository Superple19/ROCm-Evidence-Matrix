"""Independent upstream completeness audit for rocm-evidence-matrix.

Fetches raw upstream HTML/Markdown directly (without reusing Matrix parsers) and
verifies 100% package discovery and artifact parity across raw upstream, snapshots,
normalized package-observations.json, and the final Contract v2 bundle.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen
import zipfile

from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename

REPO_ROOT = Path(__file__).resolve().parents[1]
UA = "rocm-matrix-independent-audit/1.0"


def _fetch_raw(url: str, timeout: int = 30) -> str:
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=timeout) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read().decode(charset, errors="replace")


class _RawAnchorParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[dict] = []
        self._cur: dict | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        if tag.lower() == "a":
            attr_map = {k.lower(): v for k, v in attrs}
            self._cur = {"href": attr_map.get("href", ""), "attrs": attr_map}
            self._text = []

    def handle_data(self, data: str):
        if self._cur is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str):
        if tag.lower() == "a" and self._cur is not None:
            self._cur["text"] = "".join(self._text).strip()
            self.links.append(self._cur)
            self._cur = None
            self._text = []


def _parse_links(html: str, base_url: str) -> list[dict]:
    parser = _RawAnchorParser()
    parser.feed(html)
    return [{**item, "url": urljoin(base_url, item["href"])} for item in parser.links if item["href"]]


def audit_index(label: str, index_url: str, snap_win_path: Path, snap_lin_path: Path) -> dict:
    root_html = _fetch_raw(index_url)
    links = _parse_links(root_html, index_url)
    upstream_pkgs = sorted(
        {
            canonicalize_name(unquote(item["text"] or PurePosixPath(urlparse(item["url"]).path.rstrip("/")).name).strip("/"))
            for item in links
            if (item["text"] or item["href"]).strip("/") not in {"", ".", ".."}
        }
    )

    snap_win = json.loads(snap_win_path.read_text(encoding="utf-8"))
    snap_lin = json.loads(snap_lin_path.read_text(encoding="utf-8"))
    matrix_pkgs = sorted({canonicalize_name(k) for k in set(snap_win["packages"]) | set(snap_lin["packages"])})
    missing_pkgs = sorted(set(upstream_pkgs) - set(matrix_pkgs))

    upstream_win_total = 0
    upstream_lin_total = 0
    diffs = []

    def fetch_pkg(pkg: str):
        url = index_url.rstrip("/") + "/" + pkg + "/"
        return pkg, url, _fetch_raw(url)

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(fetch_pkg, pkg) for pkg in upstream_pkgs]
        for fut in as_completed(futs):
            pkg, purl, phtml = fut.result()
            win_files: set[str] = set()
            lin_files: set[str] = set()
            for link in _parse_links(phtml, purl):
                fname = unquote(PurePosixPath(urlparse(link["url"]).path).name)
                if fname.lower().endswith(".whl"):
                    try:
                        name, _v, _b, tags = parse_wheel_filename(fname)
                    except Exception:
                        continue
                    if canonicalize_name(str(name)) != pkg:
                        continue
                    plats = {t.platform.lower() for t in tags}
                    if "any" in plats or any(p.startswith("win") for p in plats):
                        win_files.add(fname)
                    if "any" in plats or any(p.startswith(("linux", "manylinux", "musllinux")) for p in plats):
                        lin_files.add(fname)
                elif fname.lower().endswith((".tar.gz", ".zip")):
                    try:
                        name, _v = parse_sdist_filename(fname)
                    except Exception:
                        continue
                    if canonicalize_name(str(name)) == pkg:
                        win_files.add(fname)
                        lin_files.add(fname)

            upstream_win_total += len(win_files)
            upstream_lin_total += len(lin_files)
            m_win = {a["filename"] for a in snap_win["packages"].get(pkg, ())}
            m_lin = {a["filename"] for a in snap_lin["packages"].get(pkg, ())}
            if win_files != m_win or lin_files != m_lin:
                diffs.append(
                    {
                        "package": pkg,
                        "missing_win": len(win_files - m_win),
                        "extra_win": len(m_win - win_files),
                        "missing_lin": len(lin_files - m_lin),
                        "extra_lin": len(m_lin - lin_files),
                    }
                )

    return {
        "label": label,
        "index_url": index_url,
        "upstream_packages": len(upstream_pkgs),
        "matrix_packages": len(matrix_pkgs),
        "missing_packages": missing_pkgs,
        "upstream_win_artifacts": upstream_win_total,
        "matrix_win_artifacts": sum(len(v) for v in snap_win["packages"].values()),
        "upstream_lin_artifacts": upstream_lin_total,
        "matrix_lin_artifacts": sum(len(v) for v in snap_lin["packages"].values()),
        "artifact_diffs_count": len(diffs),
        "artifact_diffs_sample": diffs[:15],
    }


def _snapshot_artifact_identities(snaps: list[dict]) -> set[tuple[str, str, str, str, str]]:
    identities: set[tuple[str, str, str, str, str]] = set()
    for snap in snaps:
        sid = f"packages-{snap['source']['id']}"
        for pkg_name, artifacts in (snap.get("packages") or {}).items():
            norm_pkg = canonicalize_name(pkg_name)
            for art in artifacts or ():
                identities.add((sid, norm_pkg, str(art["version"]), str(art["filename"]), str(art["url"])))
    return identities


def _observation_artifact_identities(obs: dict) -> set[tuple[str, str, str, str, str]]:
    identities: set[tuple[str, str, str, str, str]] = set()
    for rec in obs.get("packages") or ():
        if rec.get("record_kind") != "active":
            continue
        sid = str(rec["source_id"])
        norm_pkg = canonicalize_name(rec["package_name"])
        ver = str(rec["version"])
        for art in rec.get("artifacts") or ():
            if art.get("availability") == "available":
                identities.add((sid, norm_pkg, ver, str(art["filename"]), str(art["url"])))
    return identities


def audit_bundle_parity(root: Path, bundle_path: Path | None) -> dict:
    from rocm_evidence_matrix.bundle import BundleError, verify_bundle

    obs = json.loads((root / "data/package-observations.json").read_text(encoding="utf-8"))
    snaps = [
        json.loads((root / f"data/therock/snapshots/{name}.json").read_text(encoding="utf-8"))
        for name in ("stable-windows", "stable-linux", "nightly-windows", "nightly-linux")
    ]
    snap_ids = _snapshot_artifact_identities(snaps)
    obs_ids = _observation_artifact_identities(obs)
    missing_in_obs = len(snap_ids - obs_ids)
    extra_in_obs = len(obs_ids - snap_ids)

    bundle_ok = True
    bundle_info: dict | None = None
    if bundle_path is not None:
        if not bundle_path.is_file():
            bundle_ok = False
            bundle_info = {"path": str(bundle_path), "exists": False, "error": "bundle file not found"}
        else:
            try:
                manifest = verify_bundle(bundle_path)
                with zipfile.ZipFile(bundle_path) as zf:
                    bundle_obs = json.loads(zf.read("data/package-observations.json"))
                bundle_obs_ids = _observation_artifact_identities(bundle_obs)
                bundle_ok = bundle_obs_ids == snap_ids and bundle_obs == obs
                bundle_info = {
                    "path": str(bundle_path),
                    "exists": True,
                    "contract_version": manifest["contract_version"],
                    "artifacts_count": len(manifest["artifacts"]),
                    "observations_match_data": bundle_obs == obs,
                    "bundle_identity_diffs": len(bundle_obs_ids ^ snap_ids),
                }
            except (BundleError, OSError, KeyError, json.JSONDecodeError, zipfile.BadZipFile) as err:
                bundle_ok = False
                bundle_info = {"path": str(bundle_path), "exists": True, "error": f"{type(err).__name__}: {err}"}

    return {
        "snapshots_total_artifacts": len(snap_ids),
        "observations_available_artifacts": len(obs_ids),
        "missing_in_observations": missing_in_obs,
        "extra_in_observations": extra_in_obs,
        "parity_ok": (missing_in_obs == 0 and extra_in_obs == 0),
        "bundle_ok": bundle_ok,
        "bundle": bundle_info,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent upstream completeness audit.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--bundle", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()

    stable = audit_index(
        "stable",
        "https://stable.repo.amd.com/rocm/whl-next/",
        root / "data/therock/snapshots/stable-windows.json",
        root / "data/therock/snapshots/stable-linux.json",
    )
    nightly = audit_index(
        "nightly",
        "https://nightly.repo.amd.com/rocm/whl-next/",
        root / "data/therock/snapshots/nightly-windows.json",
        root / "data/therock/snapshots/nightly-linux.json",
    )
    parity = audit_bundle_parity(root, args.bundle)
    report = {"stable": stable, "nightly": nightly, "parity": parity}
    print(json.dumps(report, indent=2))

    ok = (
        not stable["missing_packages"]
        and stable["artifact_diffs_count"] == 0
        and not nightly["missing_packages"]
        and nightly["artifact_diffs_count"] == 0
        and parity["parity_ok"]
        and parity["bundle_ok"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
