import concurrent.futures
import errno
import logging
import os
import pathlib
import shutil
import stat
import time
import urllib.parse

import filelock
import fsspec
import fsspec.generic
import tqdm_loggable.auto as tqdm

# Environment variable to control cache directory path, ~/.cache/optimist will be used by default.
_OPTIMIST_DATA_HOME = "OPTIMIST_DATA_HOME"
DEFAULT_CACHE_DIR = "~/.cache/optimist"

_STALE_LOCK_MAX_ATTEMPTS = 8
_WORLD_READ_WRITE = stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH

logger = logging.getLogger(__name__)


def get_cache_dir() -> pathlib.Path:
    cache_dir = pathlib.Path(os.getenv(_OPTIMIST_DATA_HOME, DEFAULT_CACHE_DIR)).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    _set_folder_permission(cache_dir)
    return cache_dir


def cached_path_for(url: str) -> pathlib.Path:
    """Return the absolute path `maybe_download(url)` returns, without downloading or checking existence.

    A remote URL maps to `<cache dir>/<netloc>/<path>`; a local path maps to its user-expanded, resolved form.
    """
    # Don't use fsspec to parse the url to avoid unnecessary connection to the remote filesystem.
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "":
        return pathlib.Path(url).expanduser().resolve()
    return (get_cache_dir() / parsed.netloc / parsed.path.strip("/")).resolve()


def maybe_download(url: str, *, force_download: bool = False, **kwargs) -> pathlib.Path:
    """Download a file or directory from a remote filesystem to the local cache, and return the local path.

    If the local file already exists, it will be returned directly.

    It is safe to call this function concurrently from multiple processes.
    See `get_cache_dir` for more details on the cache directory.

    Args:
        url: URL to the file to download.
        force_download: If True, the file will be downloaded even if it already exists in the cache.
        **kwargs: Additional arguments to pass to fsspec.

    Returns:
        Local path to the downloaded file or directory. That path is guaranteed to exist and is absolute.
    """
    local_path = cached_path_for(url)

    # Short circuit if this is a local path.
    if urllib.parse.urlparse(url).scheme == "":
        if not local_path.exists():
            raise FileNotFoundError(f"File not found at {url}")
        return local_path

    invalidate_cache = force_download
    if local_path.exists() and not invalidate_cache:
        return local_path

    # UnixFileLock may unlink the lock path before unlocking its file descriptor. On NFS, a contender
    # that opened the old inode can receive ESTALE from flock, so each retry must open the lock again.
    lock_path = local_path.with_suffix(".lock")
    for attempt in range(_STALE_LOCK_MAX_ATTEMPTS):
        try:
            # Created world-writable: hosts of one pod run as different users, and filelock's default 0o644 would
            # leave every user but the first unable to open the lock of a shared cache entry.
            with filelock.FileLock(lock_path, mode=_WORLD_READ_WRITE):
                _ensure_lock_permissions(lock_path)
                # Re-check inside the lock: another process may have finished the
                # download while we were waiting. Skipping a redundant download
                # also avoids a `.partial`/rename race when many workers contend.
                if local_path.exists() and not invalidate_cache:
                    return local_path
                if invalidate_cache:
                    logger.info(f"Removing expired cached entry: {local_path}")
                    if local_path.is_dir():
                        shutil.rmtree(local_path)
                    else:
                        local_path.unlink()

                logger.info(f"Downloading {url} to {local_path}")
                scratch_path = local_path.with_suffix(".partial")
                _download_fsspec(url, scratch_path, **kwargs)

                shutil.move(scratch_path, local_path)
                _ensure_permissions(local_path)
                return local_path

        except PermissionError as e:
            msg = (
                f"Local file permission error was encountered while downloading {url}. "
                f"Please try again after removing the cached data using: `rm -rf {local_path}*`"
            )
            raise PermissionError(msg) from e
        except OSError as e:
            if e.errno != errno.ESTALE or attempt == _STALE_LOCK_MAX_ATTEMPTS - 1:
                raise
            logger.info(f"Stale NFS lock handle for {lock_path}; retrying acquisition.")
            time.sleep(1)
            if local_path.exists() and not invalidate_cache:
                return local_path

    raise RuntimeError(f"Unreachable: stale-lock retry loop exited without returning for {url}.")


def _download_fsspec(url: str, local_path: pathlib.Path, **kwargs) -> None:
    """Download a file or directory from a remote filesystem to a local path."""
    fs, _ = fsspec.core.url_to_fs(url, **kwargs)
    info = fs.info(url)
    # Object stores can represent directories as zero-byte objects with a trailing slash.
    if is_dir := (info["type"] == "directory" or (info["size"] == 0 and info["name"].endswith("/"))):
        total_size = fs.du(url)
    else:
        total_size = info["size"]
    with tqdm.tqdm(total=total_size, unit="iB", unit_scale=True, unit_divisor=1024) as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fs.get, url, local_path, recursive=is_dir)
            while not future.done():
                current_size = sum(f.stat().st_size for f in [*local_path.rglob("*"), local_path] if f.is_file())
                pbar.update(current_size - pbar.n)
                time.sleep(1)
            future.result()
        pbar.update(total_size - pbar.n)


def _set_permission(path: pathlib.Path, target_permission: int) -> None:
    """Ensure the path has every permission bit in the target mode."""
    if path.stat().st_mode & target_permission == target_permission:
        logger.debug(f"Skipping {path} because it already has correct permissions")
        return
    path.chmod(target_permission)
    logger.debug(f"Set {path} to {target_permission}")


def _set_folder_permission(folder_path: pathlib.Path) -> None:
    """Make a directory world-readable, writable, and searchable."""
    _set_permission(folder_path, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)


def _share_path_from_cache_dir(path: pathlib.Path) -> None:
    """Apply directory permissions to every path component below the cache dir through `path`.

    `path` must lie under `get_cache_dir()`, and receives directory permissions even when it is a file.
    """
    moving_path = get_cache_dir()
    for part in path.relative_to(moving_path).parts:
        moving_path = moving_path / part
        _set_folder_permission(moving_path)


def _ensure_lock_permissions(lock_path: pathlib.Path) -> None:
    """Apply shared-cache permissions to the directories leading to a held lock, and to the lock file.

    The previous holder's release can unlink the lock path before unlocking the inode this process then
    acquires (see `maybe_download`); the lock file is then skipped.
    """
    _share_path_from_cache_dir(lock_path.parent)
    try:
        # Read and write for everyone, the mode the lock is created with: demanding more would have every host user
        # but the lock's creator attempt a chmod it is not permitted.
        _set_permission(lock_path, _WORLD_READ_WRITE)
    except FileNotFoundError:
        logger.debug(f"Lock path {lock_path} was unlinked by its previous holder")


def _ensure_permissions(path: pathlib.Path) -> None:
    """Apply shared-cache permissions to a path and its descendants."""

    def _set_file_permission(file_path: pathlib.Path) -> None:
        """Make files world-readable and writable, and executable when the owner-execute bit is set."""
        file_rw = _WORLD_READ_WRITE
        if file_path.stat().st_mode & 0o100:
            _set_permission(file_path, file_rw | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        else:
            _set_permission(file_path, file_rw)

    _share_path_from_cache_dir(path)
    for root, dirs, files in os.walk(str(path)):
        root_path = pathlib.Path(root)
        for file in files:
            file_path = root_path / file
            _set_file_permission(file_path)

        for dir in dirs:
            dir_path = root_path / dir
            _set_folder_permission(dir_path)
