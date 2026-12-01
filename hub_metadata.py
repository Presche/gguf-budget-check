"""Read public Hugging Face model descriptions and file sizes without fetching weights."""

import json
import re
from http.client import HTTPException, HTTPSConnection
from urllib.parse import quote


MAX_METADATA_BYTES = 16 * 1024 * 1024
TIMEOUT_SECONDS = 15
_HOST = "huggingface.co"
_SLUG = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?")


class HubMetadataError(ValueError):
    """The requested repository metadata could not be obtained."""


def _metadata_path(repo_id, revision):
    parts = repo_id.split("/") if isinstance(repo_id, str) else []
    if (len(parts) not in (1, 2) or any(not _SLUG.fullmatch(part) for part in parts)
            or ".." in repo_id or "--" in repo_id or repo_id.endswith(".git")):
        raise HubMetadataError("Use a Hugging Face model ID such as owner/model.")
    path = "/api/models/" + "/".join(quote(part, safe="") for part in parts)
    if revision is not None:
        if (not isinstance(revision, str) or len(revision) > 1024 or not revision.isprintable()
                or any(part in ("", ".", "..") for part in revision.split("/"))):
            raise HubMetadataError("Use a branch, tag or commit as the revision.")
        try:
            ref = quote(revision, safe="")
        except UnicodeEncodeError:
            raise HubMetadataError("The revision must be valid UTF-8 text.") from None
        path += "/revision/" + ref
    # HfApi.model_info(files_metadata=True) requests sizes in siblings via blobs.
    return path + "?blobs=true"


def _read_metadata(response):
    if 300 <= response.status < 400:
        raise HubMetadataError("The Hub redirected this request. Use the canonical model ID.")
    if response.status in (401, 403, 404):
        raise HubMetadataError("Public model metadata was unavailable. Check the model ID and revision.")
    if response.status != 200:
        raise HubMetadataError(f"The Hugging Face metadata service returned HTTP {response.status}.")
    content_type = response.getheader("Content-Type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise HubMetadataError("The Hub returned an unexpected metadata format.")
    length = response.getheader("Content-Length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,20}", length):
            raise HubMetadataError("The Hub returned an invalid metadata length.")
        if int(length) > MAX_METADATA_BYTES:
            raise HubMetadataError("The repository metadata exceeds the 16 MiB limit.")
    payload = response.read(MAX_METADATA_BYTES + 1)
    if len(payload) > MAX_METADATA_BYTES:
        raise HubMetadataError("The repository metadata exceeds the 16 MiB limit.")
    if length is not None and len(payload) != int(length):
        raise HubMetadataError("The metadata response ended before the declared length.")
    try:
        metadata = json.loads(payload.decode("utf-8"))
    except (ValueError, RecursionError):
        raise HubMetadataError("The Hub returned invalid JSON metadata.") from None
    if not isinstance(metadata, dict):
        raise HubMetadataError("Expected a model metadata object.")
    if metadata.get("private") is True:
        raise HubMetadataError("Only public models are supported.")
    return metadata


def fetch_model_metadata(repo_id, revision=None):
    """Fetch the public model_info response with sibling sizes. No token is used."""
    path = _metadata_path(repo_id, revision)
    connection = HTTPSConnection(_HOST, timeout=TIMEOUT_SECONDS)
    try:
        connection.request("GET", path, headers={"Accept": "application/json", "User-Agent": "gguf-budget-check"})
        with connection.getresponse() as response:
            return _read_metadata(response)
    except (OSError, HTTPException):
        raise HubMetadataError("Could not complete the HTTPS metadata request to Hugging Face.") from None
    finally:
        connection.close()
