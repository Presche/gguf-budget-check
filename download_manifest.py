"""Build and validate a portable list of selected GGUF files, sizes and LFS hashes."""

import re
import unicodedata

from download_plan import MAX_SIBLINGS, _REVISION, _SHA256, _bytes, _safe_path, valid_repo_id


SCHEMA_VERSION = 1
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|CLOCK\$|(?:COM|LPT)[1-9¹²³])", re.I | re.ASCII)
_RESERVED = frozenset('<>"|?*')


def _path_parts(path):
    if not _safe_path(path) or not path.lower().endswith(".gguf"):
        raise ValueError("Expected a relative GGUF file path.")
    parts = path.split("/")
    for part in parts:
        if (part.endswith((".", " ")) or not _RESERVED.isdisjoint(part)
                or _DEVICE.fullmatch(part.partition(".")[0].rstrip(" "))):
            raise ValueError("A file path contains a reserved character or name.")
    return parts


def _check_collisions(paths):
    # Sorting portable keys makes every colliding directory prefix adjacent.
    # Compare the original spelling at shared prefixes, including file vs directory.
    keys = [(tuple(unicodedata.normalize("NFC", part).casefold() for part in parts), parts)
            for parts in paths]
    keys.sort()
    for (left, first), (right, second) in zip(keys, keys[1:]):
        for a, b, x, y in zip(left, right, first, second):
            if a != b:
                break
            if x != y:
                raise ValueError("The file list contains colliding portable path names.")
        else:
            raise ValueError("The file list contains a duplicate or a file used as a directory.")


def validate_manifest(data):
    """Return a validated v1 manifest in path order. Its metadata is user-supplied."""
    if not isinstance(data, dict) or set(data) != {"schema_version", "repo_id", "revision", "files"}:
        raise ValueError("Expected the fields of a version 1 download manifest.")
    if type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported download manifest version.")
    if not valid_repo_id(data["repo_id"]):
        raise ValueError("Invalid Hub repository ID.")
    revision = data["revision"]
    if revision is not None:
        if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
            raise ValueError("Expected a full hexadecimal revision or null.")
        revision = revision.lower()
    entries = data["files"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_SIBLINGS:
        raise ValueError("Expected between 1 and 20,000 GGUF files.")

    files, paths = [], []
    for item in entries:
        if not isinstance(item, dict) or set(item) != {"path", "size_bytes", "sha256"}:
            raise ValueError("Each manifest file requires path, size_bytes and sha256.")
        paths.append(_path_parts(item["path"]))
        if not _bytes(item["size_bytes"], positive=True):
            raise ValueError("File size must be a positive 64-bit integer byte count.")
        digest = item["sha256"]
        if digest is not None:
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise ValueError("Expected a 64-digit hexadecimal SHA-256 or null.")
            digest = digest.lower()
        files.append({"path": item["path"], "size_bytes": item["size_bytes"], "sha256": digest})
    _check_collisions(paths)
    files.sort(key=lambda item: item["path"])
    return {"schema_version": SCHEMA_VERSION, "repo_id": data["repo_id"], "revision": revision, "files": files}


def build_manifest(plan, choice_name, auxiliary_names=()):
    """Select each option by its first actual file path, including a shard suffix."""
    if not isinstance(choice_name, str) or not choice_name:
        raise ValueError("Select a primary option using its first file path.")
    if (not isinstance(auxiliary_names, (list, tuple)) or len(auxiliary_names) > MAX_SIBLINGS
            or not all(isinstance(name, str) for name in auxiliary_names)):
        raise ValueError("Expected a list of auxiliary option paths.")
    if len(set(auxiliary_names)) != len(auxiliary_names):
        raise ValueError("Select each auxiliary option only once.")
    files = []
    for field, selected in (("candidates", [choice_name]), ("auxiliary", auxiliary_names)):
        options = {choice["files"][0]["path"]: choice for choice in plan[field]}
        for selector in selected:
            choice = options.get(selector)
            if choice is None:
                raise ValueError("No matching option in the selected category. Use its first file path.")
            if choice["issues"] or choice["verdict"] not in {"fits", "shortfall"}:
                raise ValueError("The selection contains an incomplete option or invalid metadata.")
            files.extend({"path": item["path"], "size_bytes": item["size_bytes"], "sha256": item.get("sha256")}
                         for item in choice["files"])
    return validate_manifest({"schema_version": SCHEMA_VERSION, "repo_id": plan["repo_id"],
                              "revision": plan["revision"], "files": files})
