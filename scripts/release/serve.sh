#!/usr/bin/env bash
set -euo pipefail
if [[ ! -f scripts/release/serve.sh || ! -f third_party/maxdiffusion/pyproject.toml || ! -f third_party/qwix/pyproject.toml ]]; then
    echo "Run from the Optimist source root with both bundled forks present." >&2
    exit 1
fi
export GIT_LFS_SKIP_SMUDGE=1
exec uv run --locked --extra gpu --extra maxdiffusion --extra webapp -m scripts.release.launch "$@"
