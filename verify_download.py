"""Verify materialized GGUF files selected by a local manifest."""

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import stat

from download_manifest import validate_manifest


_CHUNK = 256 * 1024
_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_DIR_FD = os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")
_STATUSES = ("match", "size-only", "missing", "wrong-size", "digest-mismatch", "unsafe-path", "unreadable", "changed")


class _UnsafePath(Exception):
    pass


class _Changed(Exception):
    pass


def _link(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _directory_id(path):
    info = path.lstat()
    if _link(info) or not stat.S_ISDIR(info.st_mode):
        raise _UnsafePath
    return info.st_dev, info.st_ino


def _stamp(info):
    # Windows can report different ctime values for lstat(path) and fstat(fd)
    # on an unchanged file. Compare ctime only within the same stat operation.
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def _check_windows_handle(fd, path):
    # Check the actual open handle before reading bytes, even if a parent was
    # temporarily swapped for a junction during open().
    import ctypes
    from ctypes import wintypes
    import msvcrt

    final_name = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
    final_name.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    final_name.restype = wintypes.DWORD
    handle = msvcrt.get_osfhandle(fd)
    buf = ctypes.create_unicode_buffer(32768)
    length = final_name(handle, buf, len(buf), 0)
    if not 0 < length < len(buf):
        raise OSError("Could not resolve the opened file")
    name = buf.value
    if name.startswith("\\\\?\\UNC\\"):
        name = "\\\\" + name[8:]
    elif name.startswith("\\\\?\\"):
        name = name[4:]
    if Path(name) != path:
        raise _UnsafePath


def _checked_directory_fd(path, name, parent_fd, identity, stack):
    try:
        fd = os.open(name, _FLAGS | os.O_DIRECTORY, dir_fd=parent_fd)
    except FileNotFoundError:
        raise _Changed from None
    stack.callback(os.close, fd)
    info = os.fstat(fd)
    if (info.st_dev, info.st_ino) != identity or _directory_id(path) != identity:
        raise _Changed
    return fd


def _hash(fd, size):
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        block = os.read(fd, min(_CHUNK, remaining))
        if not block:
            raise _Changed
        digest.update(block)
        remaining -= len(block)
    return digest.hexdigest()


def _inspect(root, root_id, item, stack):
    path = root
    parents = [(root, root_id)]
    try:
        if _directory_id(root) != root_id:
            raise _Changed
    except FileNotFoundError:
        raise _Changed from None
    parent_fd = _checked_directory_fd(root, root, None, root_id, stack) if _DIR_FD else None
    *folders, filename = item["path"].split("/")
    for part in folders:
        path = path / part
        identity = _directory_id(path)
        parents.append((path, identity))
        if _DIR_FD:
            parent_fd = _checked_directory_fd(path, part, parent_fd, identity, stack)
    path = path / filename
    info = path.lstat()
    if _link(info) or not stat.S_ISREG(info.st_mode):
        raise _UnsafePath
    original = _stamp(info)
    size = info.st_size
    verdict = "wrong-size"
    if size == item["size_bytes"]:
        verdict = "size-only"
        if item["sha256"] is not None:
            try:
                fd = os.open(filename, _FLAGS, dir_fd=parent_fd) if _DIR_FD else os.open(path, _FLAGS)
            except FileNotFoundError:
                raise _Changed from None
            stack.callback(os.close, fd)
            opened = os.fstat(fd)
            if _stamp(opened) != original:
                raise _Changed
            if os.name == "nt":
                _check_windows_handle(fd, path)
            digest = _hash(fd, size)
            final = os.fstat(fd)
            if _stamp(final) != original or final.st_ctime_ns != opened.st_ctime_ns:
                raise _Changed
            verdict = "match" if digest == item["sha256"] else "digest-mismatch"
    try:
        final_path = path.lstat()
        if (any(_directory_id(parent) != identity for parent, identity in parents)
                or _stamp(final_path) != original or final_path.st_ctime_ns != info.st_ctime_ns):
            raise _Changed
    except (FileNotFoundError, NotADirectoryError):
        raise _Changed from None
    return verdict, size


def verify_download(manifest, directory):
    """Return per-file observations. Manifest or root errors raise ValueError."""
    validated = validate_manifest(manifest)
    try:
        selected = Path(directory)
        root_id = _directory_id(selected)
        root = selected.resolve(strict=True)
        if _directory_id(root) != root_id:
            raise _Changed
    except (OSError, ValueError, TypeError, RuntimeError, _UnsafePath, _Changed):
        raise ValueError("Select a readable materialized download directory.") from None

    counts = dict.fromkeys(_STATUSES, 0)
    files = []
    for item in validated["files"]:
        actual = None
        try:
            with ExitStack() as stack:
                status, actual = _inspect(root, root_id, item, stack)
        except _UnsafePath:
            status = "unsafe-path"
        except _Changed:
            status = "changed"
        except FileNotFoundError:
            status = "missing"
        except OSError:
            status = "unreadable"
        counts[status] += 1
        files.append({"path": item["path"], "status": status, "expected_bytes": item["size_bytes"], "actual_bytes": actual})

    exit_code = 0
    if counts["unreadable"] or counts["changed"] or counts["unsafe-path"]:
        exit_code = 2
    elif counts["missing"] or counts["wrong-size"] or counts["digest-mismatch"]:
        exit_code = 1
    return {"repo_id": validated["repo_id"], "revision": validated["revision"], "exit_code": exit_code,
            "counts": counts, "files": files}
