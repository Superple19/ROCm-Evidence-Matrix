import re
from html.parser import HTMLParser
from pathlib import PurePosixPath
from urllib.parse import parse_qs, unquote, urljoin, urlparse

from packaging.utils import InvalidSdistFilename, InvalidWheelFilename, parse_sdist_filename, parse_wheel_filename
from packaging.version import InvalidVersion, Version

PACKAGE_SEPARATOR = re.compile(r"[-_.]+")
DEVICE_PACKAGE_PREFIXES = (
    "rocm-sdk-device-",
    "amd-torch-device-",
    "amd-torchvision-device-",
)


def gfx_key(gfx):
    match = re.fullmatch(r"gfx(\d+)([a-z0-9_-]*)", gfx.lower())
    if not match:
        return (-1, "", gfx.lower())
    digits, suffix = match.groups()
    numeric = int(digits)
    if suffix and suffix.isalnum():
        numeric = numeric * 10 + int(suffix, 36)
    return (numeric, gfx.lower())


class AnchorParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self.entries: list[dict] = []
        self._href: str | None = None
        self._attrs: dict[str, str | None] = {}
        self._text: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return
        attr_map = {k.lower(): v for k, v in attrs}
        self._href = attr_map.get("href")
        self._attrs = attr_map
        self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag.lower() != "a" or self._href is None:
            return
        text = "".join(self._text).strip()
        self.links.append((self._href, text))
        self.entries.append({"href": self._href, "text": text, "attrs": dict(self._attrs)})
        self._href = None
        self._attrs = {}
        self._text = []


def parse_links(html, base_url):
    parser = AnchorParser()
    parser.feed(html)
    return [(urljoin(base_url, href), text) for href, text in parser.links]


def _extract_sha256(url: str) -> str | None:
    fragment = parse_qs(urlparse(url).fragment)
    values = fragment.get("sha256") or ()
    candidate = values[0].strip().lower() if values else ""
    if len(candidate) == 64 and all(ch in "0123456789abcdef" for ch in candidate):
        return candidate
    return None


def parse_link_entries(html: str, base_url: str) -> list[dict]:
    """Parse Simple Repository API <a> entries preserving PEP 503/592/658 attributes."""

    parser = AnchorParser()
    parser.feed(html)
    results = []
    for entry in parser.entries:
        url = urljoin(base_url, entry["href"])
        attrs = entry["attrs"]
        raw_meta = attrs.get("data-core-metadata")
        if raw_meta is None:
            raw_meta = attrs.get("data-dist-info-metadata")
        core_metadata: str | bool | None
        if raw_meta is None:
            core_metadata = None
        elif raw_meta == "" or raw_meta.lower() == "true":
            core_metadata = True
        elif raw_meta.lower() == "false":
            core_metadata = False
        else:
            core_metadata = raw_meta
        raw_yanked = attrs.get("data-yanked")
        yanked: str | bool | None = None if raw_yanked is None else (True if raw_yanked == "" else raw_yanked)
        requires_python = attrs.get("data-requires-python")
        results.append(
            {
                "url": url,
                "text": entry["text"],
                "requires_python": requires_python if requires_python else None,
                "yanked": yanked,
                "core_metadata": core_metadata,
                "sha256": _extract_sha256(url),
            }
        )
    return results


def normalize_package_name(name):
    return PACKAGE_SEPARATOR.sub("-", name).lower().strip("-")


def discover_packages(html, base_url):
    packages = set()
    for url, text in parse_links(html, base_url):
        candidate = text or PurePosixPath(urlparse(url).path.rstrip("/")).name
        candidate = unquote(candidate).strip().rstrip("/")
        if candidate and candidate not in {".", ".."}:
            packages.add(normalize_package_name(candidate))
    return sorted(packages)


def discover_gfx_targets(package_names):
    names = set(package_names)
    sdk_targets = {name.removeprefix("rocm-sdk-device-") for name in names if name.startswith("rocm-sdk-device-")}
    torch_targets = {name.removeprefix("amd-torch-device-") for name in names if name.startswith("amd-torch-device-")}
    vision_targets = {name.removeprefix("amd-torchvision-device-") for name in names if name.startswith("amd-torchvision-device-")}
    return sorted(sdk_targets | (torch_targets & vision_targets), key=gfx_key)


def package_names_for_target(gfx, package_names=None):
    names = tuple(prefix + gfx for prefix in DEVICE_PACKAGE_PREFIXES)
    if package_names is None:
        return names
    available = set(package_names)
    return tuple(name for name in names if name in available)


def _platform_matches(platform_tags: list[str], platform: str) -> bool:
    lowered = [tag.lower() for tag in platform_tags]
    if "any" in lowered:
        return True
    if platform == "linux":
        return any(tag.startswith(("linux", "manylinux", "musllinux")) for tag in lowered)
    return any(tag.startswith("win") for tag in lowered)


def _common_simple_attrs(entry: dict) -> dict:
    extra = {}
    if entry.get("sha256") is not None:
        extra["sha256"] = entry["sha256"]
    if entry.get("requires_python") is not None:
        extra["requires_python"] = entry["requires_python"]
    if entry.get("yanked") is not None:
        extra["yanked"] = entry["yanked"]
    if entry.get("core_metadata") is not None:
        extra["core_metadata"] = entry["core_metadata"]
    return extra


def parse_wheels(html, base_url, package_name, platform):
    artifacts = []
    expected_name = normalize_package_name(package_name)
    for entry in parse_link_entries(html, base_url):
        url = entry["url"]
        filename = unquote(PurePosixPath(urlparse(url).path).name)
        if not filename.lower().endswith(".whl"):
            continue
        try:
            name, version, build, tags = parse_wheel_filename(filename)
        except InvalidWheelFilename:
            continue
        if normalize_package_name(str(name)) != expected_name:
            continue
        python_tags = sorted({tag.interpreter for tag in tags})
        abi_tags = sorted({tag.abi for tag in tags})
        platform_tags = sorted({tag.platform for tag in tags})
        if not _platform_matches(platform_tags, platform):
            continue
        item = {
            "artifact_kind": "wheel",
            "filename": filename,
            "version": str(version),
            "python_tag": ".".join(python_tags),
            "abi_tag": ".".join(abi_tags),
            "platform_tag": ".".join(platform_tags),
            "python_tags": python_tags,
            "abi_tags": abi_tags,
            "platform_tags": platform_tags,
            "url": url,
            **_common_simple_attrs(entry),
        }
        if build:
            item["build_tag"] = f"{build[0]}{build[1]}"
        artifacts.append(item)
    return sorted(artifacts, key=lambda item: (version_key(item["version"]), item["filename"]))


def parse_windows_wheels(html, base_url, package_name):
    return parse_wheels(html, base_url, package_name, "windows")


def parse_linux_wheels(html, base_url, package_name):
    return parse_wheels(html, base_url, package_name, "linux")


def parse_source_distributions(html, base_url, package_name):
    artifacts = []
    expected_name = normalize_package_name(package_name)
    for entry in parse_link_entries(html, base_url):
        url = entry["url"]
        filename = unquote(PurePosixPath(urlparse(url).path).name)
        if not filename.lower().endswith((".tar.gz", ".zip")):
            continue
        try:
            name, version = parse_sdist_filename(filename)
        except InvalidSdistFilename:
            continue
        if normalize_package_name(str(name)) != expected_name:
            continue
        artifacts.append(
            {
                "artifact_kind": "sdist",
                "filename": filename,
                "version": str(version),
                "python_tag": "source",
                "abi_tag": "source",
                "platform_tag": "source",
                "python_tags": ["source"],
                "abi_tags": ["source"],
                "platform_tags": ["source"],
                "url": url,
                **_common_simple_attrs(entry),
            }
        )
    return sorted(artifacts, key=lambda item: (version_key(item["version"]), item["filename"]))


def parse_package_artifacts_with_unparseable(html: str, base_url: str, package_name: str, platform: str) -> tuple[list[dict], list[dict]]:
    """Parse all wheels and sdists for *platform* and explicitly record unparseable distribution links."""

    wheels = parse_wheels(html, base_url, package_name, platform)
    sdists = parse_source_distributions(html, base_url, package_name)
    parsed_urls = {item["url"] for item in wheels} | {item["url"] for item in sdists}
    expected_name = normalize_package_name(package_name)
    unparseable: list[dict] = []
    for entry in parse_link_entries(html, base_url):
        url = entry["url"]
        if url in parsed_urls:
            continue
        path_str = urlparse(url).path
        if not path_str or path_str.endswith("/"):
            continue
        filename = unquote(PurePosixPath(path_str).name)
        if not filename or filename in {".", ".."} or filename.lower().endswith((".metadata", ".asc", ".sig", ".sha256")):
            continue
        if filename.lower().endswith(".whl"):
            try:
                name, _v, _b, tags = parse_wheel_filename(filename)
                if normalize_package_name(str(name)) == expected_name and not _platform_matches(
                    sorted({tag.platform for tag in tags}), platform
                ):
                    continue
                error_msg = f"wheel package name mismatch for {expected_name}"
            except InvalidWheelFilename as err:
                error_msg = str(err)
        elif filename.lower().endswith((".tar.gz", ".zip")):
            try:
                name, _v = parse_sdist_filename(filename)
                error_msg = f"sdist package name mismatch for {expected_name}" if normalize_package_name(str(name)) != expected_name else "unrecognized sdist"
            except InvalidSdistFilename as err:
                error_msg = str(err)
        else:
            error_msg = f"unsupported distribution archive format: {filename}"
        unparseable.append(
            {
                "artifact_kind": "unparseable",
                "filename": filename,
                "url": url,
                "parse_error": error_msg,
                **_common_simple_attrs(entry),
            }
        )
    artifacts = sorted(wheels + sdists, key=lambda item: (version_key(item["version"]), item["filename"]))
    unparseable.sort(key=lambda item: (item["filename"], item["url"]))
    return artifacts, unparseable


def parse_package_artifacts(html, base_url, package_name, platform):
    artifacts, _ = parse_package_artifacts_with_unparseable(html, base_url, package_name, platform)
    return artifacts


def version_key(version) -> tuple[int, Version, str]:
    try:
        return (1, Version(str(version)), "")
    except InvalidVersion:
        return (0, Version("0"), str(version))


def latest_version(artifacts):
    if not artifacts:
        return None
    return max((artifact["version"] for artifact in artifacts), key=version_key)


def latest_artifacts(artifacts):
    version = latest_version(artifacts)
    if version is None:
        return []
    return [artifact for artifact in artifacts if artifact["version"] == version]
