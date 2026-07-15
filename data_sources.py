"""Central data sourcing for the dashboard.

Every table / C3D / signal file is fetched through :func:`get`, which resolves a
path *relative to* the OpenBiomechanics ``baseball_pitching/data`` directory and
returns a local file path, downloading and caching on first use.

Two backends are supported, chosen automatically:

* **HuggingFace dataset** — if the ``OBP_HF_DATASET`` environment variable is set
  (e.g. ``"your-name/openbiomechanics-pitching"``), files are pulled from that
  HF dataset repo with ``huggingface_hub``. This lets a deployed dashboard
  (e.g. a HuggingFace Space) source all of its data directly from the Hub.
* **OpenBiomechanics GitHub** (default) — files are downloaded from the public
  ``raw.githubusercontent.com`` mirror of the dataset. As of the ``dataset-v1``
  release, only the small processed tables (``poi/poi_metrics.csv``,
  ``metadata.csv``) are served this way — C3D files and full-signal tables
  were pulled out of the git tree and now ship as module-prefixed zip archives
  on GitHub Releases. A 404 from the raw mirror on a ``c3d/`` or ``full_sig/``
  path falls back to downloading (and caching) the matching release zip.

Use ``scripts/upload_to_hf.py`` to mirror the processed data into a HF dataset.
"""

from __future__ import annotations

import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile

OBP_BASE = (
    "https://raw.githubusercontent.com/drivelineresearch/openbiomechanics/"
    "main/baseball_pitching/data"
)

# Fallback for data the raw mirror no longer serves individually (see above).
RELEASE_BASE = (
    "https://github.com/drivelineresearch/openbiomechanics/releases/download/"
    "dataset-v1"
)

# raw.githubusercontent.com rate-limits anonymous traffic (HTTP 429); retry
# transient failures with backoff instead of letting them crash the caller.
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5
_BACKOFF_BASE = 2.0  # seconds; doubles each retry (1, 2, 4, 8, 16 ... capped)
_BACKOFF_CAP = 30.0

# Env vars (read lazily so they can be set before any fetch).
ENV_HF_DATASET = "OBP_HF_DATASET"
ENV_CACHE_DIR = "OBP_DATA_DIR"

DEFAULT_CACHE = "obp_data"


def cache_dir() -> str:
    return os.environ.get(ENV_CACHE_DIR, DEFAULT_CACHE)


def hf_dataset() -> str | None:
    return os.environ.get(ENV_HF_DATASET) or None


def _from_hf(rel: str, local: str) -> str | None:
    """Try to fetch ``rel`` from the configured HF dataset into ``local``."""
    repo = hf_dataset()
    if not repo:
        return None
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    try:
        path = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
    except Exception:
        return None
    # Copy out of the HF cache so callers see a stable path under cache_dir.
    os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
    if os.path.abspath(path) != os.path.abspath(local):
        shutil.copyfile(path, local)
    return local


def _release_cache_dir() -> str:
    # Shared across all callers regardless of their own ``dest_dir``, so a
    # ~176 MB archive like ``pitching_c3d.zip`` is only ever downloaded once.
    return os.path.join(cache_dir(), "_release_cache")


def _download_release_asset(asset: str) -> str:
    local = os.path.join(_release_cache_dir(), asset)
    if not os.path.exists(local):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        _urlretrieve_with_retry(f"{RELEASE_BASE}/{asset}", local)
    return local


def _from_release(rel: str, local: str) -> str | None:
    """Fall back to the dataset-v1 GitHub Release zips for c3d/full_sig data.

    ``full_sig/<table>.zip`` maps straight to the ``pitching_<table>.zip``
    asset (the file itself just moved). ``c3d/<...>`` files are bundled
    together inside ``pitching_c3d.zip``, so that archive is downloaded once
    and the requested member is extracted out of it.
    """
    if rel.startswith("full_sig/"):
        table = rel.split("/", 1)[1]
        asset_path = _download_release_asset(f"pitching_{table}")
        shutil.copyfile(asset_path, local)
        return local

    if rel.startswith("c3d/"):
        zip_path = _download_release_asset("pitching_c3d.zip")
        basename = os.path.basename(rel)
        with zipfile.ZipFile(zip_path) as zf:
            member = rel if rel in zf.namelist() else next(
                (n for n in zf.namelist() if n.endswith("/" + basename)), None
            )
            if member is None:
                return None
            with zf.open(member) as src, open(local, "wb") as dst:
                shutil.copyfileobj(src, dst)
        return local

    return None


def _urlretrieve_with_retry(url: str, local: str) -> None:
    """Download ``url`` to ``local``, retrying transient errors with backoff.

    Retries HTTP 429/5xx and network errors up to ``_MAX_RETRIES`` times,
    honoring a numeric ``Retry-After`` header when the server sends one.
    Downloads to a temp file first so a failed attempt never leaves a
    truncated file behind at ``local``.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "driveline-pitching/1.0"})
    tmp = f"{local}.part"
    for attempt in range(_MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
            os.replace(tmp, local)
            return
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            status = getattr(exc, "code", None)
            retryable = status in _RETRYABLE_STATUSES or isinstance(
                exc, urllib.error.URLError
            ) and not isinstance(exc, urllib.error.HTTPError)
            if not retryable or attempt == _MAX_RETRIES:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
            retry_after = None
            headers = getattr(exc, "headers", None)
            if headers and headers.get("Retry-After", "").isdigit():
                retry_after = float(headers["Retry-After"])
            delay = retry_after or min(_BACKOFF_BASE * (2 ** attempt), _BACKOFF_CAP)
            time.sleep(delay)


def get(rel: str, local_name: str | None = None, dest_dir: str | None = None) -> str:
    """Return a local path to the data file ``rel`` (download + cache on miss).

    Parameters
    ----------
    rel:
        Path relative to ``baseball_pitching/data`` — e.g.
        ``"poi/poi_metrics.csv"``, ``"full_sig/force_plate.zip"``,
        ``"c3d/000774/000774_..._776.c3d"``.
    local_name:
        Filename to cache as (defaults to the basename of ``rel``).
    dest_dir:
        Cache directory (defaults to ``OBP_DATA_DIR`` or ``obp_data``).
    """
    rel = rel.lstrip("/")
    dest_dir = dest_dir or cache_dir()
    local = os.path.join(dest_dir, local_name or os.path.basename(rel))
    if os.path.exists(local):
        return local
    os.makedirs(os.path.dirname(local) or ".", exist_ok=True)

    if _from_hf(rel, local):
        return local

    try:
        _urlretrieve_with_retry(f"{OBP_BASE}/{rel}", local)
        return local
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and _from_release(rel, local):
            return local
        raise


def describe() -> str:
    """Human-readable description of the active data source."""
    repo = hf_dataset()
    if repo:
        return f"HuggingFace dataset '{repo}' (cache: {cache_dir()})"
    return f"OpenBiomechanics GitHub mirror (cache: {cache_dir()})"
