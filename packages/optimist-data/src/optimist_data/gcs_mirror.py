"""Parse ``gs://`` dataset paths into GCS bucket and object-prefix pairs.

Only ``gs://`` URIs are accepted; mount-style paths are rejected rather than translated.
"""


def parse_gcs_path(path: str) -> tuple[str, str]:
    """Split a ``gs://<bucket>/<prefix>`` URI into ``(bucket, object_prefix)``.

    The returned ``object_prefix`` has no leading or trailing slash. Raises
    ``ValueError`` for anything that is not a ``gs://`` URI so a misconfigured
    caller fails loudly rather than mirroring to a wrong location.
    A bucket-only URI returns an empty object prefix.
    """
    if not path.startswith("gs://"):
        raise ValueError(
            f"Not a gs:// path: {path!r}; the gcsfuse mount convention is no longer supported. "
            "Expected 'gs://<bucket>/<prefix>'."
        )
    without_scheme = path[len("gs://") :]
    bucket, _, prefix = without_scheme.partition("/")
    return bucket, prefix.strip("/")
