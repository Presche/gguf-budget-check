"""Plan complete GGUF downloads from an offline Hugging Face model-info listing."""

from collections import defaultdict
from dataclasses import dataclass
import re
import unicodedata


MAX_SIBLINGS = 20_000
MAX_BYTES = 2**63 - 1
MAX_PATH_LENGTH = 4096
_REPO_ID = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9._-]*(?:/[a-zA-Z0-9_][a-zA-Z0-9._-]*)?")
_REVISION = re.compile(r"[a-fA-F0-9]{40}")
_SHA256 = re.compile(r"[a-fA-F0-9]{64}")
_FIVE_DIGITS = re.compile(r"[0-9]{5}")
_SHARD_SUFFIX = re.compile(r"^(.*)-([^-]*)-of-([^-]*)$", re.I)
_AUX_PREFIX = re.compile(r"(?:mmproj|projector|adapter|lora)(?:$|[._-])", re.I)
_AUX_DIRS = {"mmproj", "projectors", "adapters", "lora"}


def _bytes(value, *, positive=False):
    return type(value) is int and (1 if positive else 0) <= value <= MAX_BYTES


def valid_repo_id(value):
    return (isinstance(value, str) and len(value) <= 193 and _REPO_ID.fullmatch(value) is not None
            and ".." not in value)


def _safe_path(path):
    if not isinstance(path, str) or not path or len(path) > MAX_PATH_LENGTH:
        return False
    if "\\" in path or ":" in path or any(part in {"", ".", ".."} for part in path.split("/")):
        return False
    # Reject controls, directional overrides and unpaired surrogates in shared output.
    return not any(unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for char in path)


def _file_size(entry):
    size = entry.get("size")
    if size is not None and not _bytes(size, positive=True):
        return None, "invalid_size"
    lfs = entry.get("lfs")
    if lfs is not None:
        if not isinstance(lfs, dict):
            return None, "invalid_size"
        content_size = lfs.get("size")
        if content_size is None:
            return None, "unknown_size"
        if not _bytes(content_size, positive=True):
            return None, "invalid_size"
        if size is not None and content_size != size:
            return None, "conflicting_size"
        return content_size, None
    return (size, None) if size is not None else (None, "unknown_size")


@dataclass(frozen=True)
class _Member:
    path: str
    size: int | None
    size_issue: str | None
    index: int | None
    total: int | None
    sha256: str | None


def _shard(path):
    directory, _, filename = path.rpartition("/")
    stem, extension = filename[:-5], filename[-5:]
    match = _SHARD_SUFFIX.fullmatch(stem)
    if not match:
        return path, "single", 1, 1
    prefix, index, total = match.groups()
    if not (index.isdecimal() or total.isdecimal()):
        return path, "single", 1, 1
    name = (directory + "/" if directory else "") + prefix + extension
    if (not prefix or not _FIVE_DIGITS.fullmatch(index) or not _FIVE_DIGITS.fullmatch(total)
            or not stem.endswith(f"-{index}-of-{total}")
            or not 1 <= int(index) <= int(total)):
        return name, "sharded", None, None
    return name, "sharded", int(index), int(total)


def _auxiliary(name):
    *directories, filename = name.split("/")
    return (any(part.lower() in _AUX_DIRS for part in directories)
            or re.search(r"(?:^|[-_.])mmproj(?:$|[-_.])", filename[:-5], re.I) is not None
            or _AUX_PREFIX.match(filename[:-5]) is not None)


def _summarize(name, kind, members, free, reserve):
    sizes = {}
    hashes = {}
    indices, totals, issues = set(), set(), set()
    for member in members:
        if member.path in sizes:
            issues.add("duplicate_file")
            hashes.pop(member.path, None)
            if sizes[member.path] != member.size:
                sizes[member.path] = None
                issues.add("conflicting_size")
        else:
            sizes[member.path] = member.size
            if member.sha256 is not None:
                hashes[member.path] = member.sha256
        if member.size_issue:
            issues.add(member.size_issue)
        if member.index is None:
            issues.add("invalid_shard")
        else:
            if kind == "sharded" and member.index in indices:
                issues.add("duplicate_shard")
            indices.add(member.index)
            totals.add(member.total)
    if len(totals) > 1:
        issues.add("conflicting_shard_counts")
    expected = next(iter(totals)) if len(totals) == 1 and "invalid_shard" not in issues else None
    missing = expected - len(indices) if expected is not None else None
    if missing:
        issues.add("missing_shards")

    total = remaining = shortfall = None
    verdict = "unknown"
    if not issues:
        total = sum(sizes.values())
        delta = free - reserve - total
        if delta < 0:
            verdict, shortfall = "shortfall", -delta
        else:
            verdict, remaining = "fits", delta
    files = []
    for path in sorted(sizes):
        file = {"path": path, "size_bytes": sizes[path]}
        if path in hashes:
            file["sha256"] = hashes[path]
        files.append(file)
    return {
        "name": name, "kind": kind,
        "files": files,
        "expected_parts": expected, "missing_parts": missing,
        "total_bytes": total, "verdict": verdict, "remaining_bytes": remaining,
        "shortfall_bytes": shortfall, "issues": sorted(issues),
    }


def plan_downloads(metadata, free_bytes, reserve_bytes=0):
    """Describe independent file choices; disk space is the only budget evaluated."""
    if not _bytes(free_bytes) or not _bytes(reserve_bytes):
        raise ValueError("Free and reserved space must be nonnegative 64-bit integer byte counts.")
    if not isinstance(metadata, dict):
        raise ValueError("Expected a Hugging Face model-info object.")
    repo = metadata.get("id")
    if not valid_repo_id(repo):
        raise ValueError("Expected a valid Hub model repository ID.")
    siblings = metadata.get("siblings")
    if not isinstance(siblings, list) or len(siblings) > MAX_SIBLINGS:
        raise ValueError("Expected a siblings list containing at most 20,000 entries.")
    sha = metadata.get("sha")
    revision = sha.lower() if isinstance(sha, str) and _REVISION.fullmatch(sha) else None

    groups = defaultdict(list)
    for entry in siblings:
        if not isinstance(entry, dict) or not _safe_path(entry.get("rfilename")):
            raise ValueError("Each sibling must have a safe repository-relative POSIX path.")
        path = entry["rfilename"]
        if not path.lower().endswith(".gguf"):
            continue
        name, kind, index, count = _shard(path)
        size, size_issue = _file_size(entry)
        digest = None
        lfs = entry.get("lfs")
        if size is not None and isinstance(lfs, dict) and "sha256" in lfs:
            value = lfs["sha256"]
            if isinstance(value, str) and _SHA256.fullmatch(value):
                digest = value.lower()
            else:
                size_issue = "invalid_sha256"
        groups[name, kind].append(_Member(path, size, size_issue, index, count, digest))

    candidates, auxiliary = [], []
    for (name, kind), members in sorted(groups.items()):
        target = auxiliary if _auxiliary(name) else candidates
        target.append(_summarize(name, kind, members, free_bytes, reserve_bytes))
    return {"repo_id": repo, "revision": revision, "free_bytes": free_bytes, "reserve_bytes": reserve_bytes,
            "usable_bytes": max(0, free_bytes - reserve_bytes), "candidates": candidates, "auxiliary": auxiliary}
