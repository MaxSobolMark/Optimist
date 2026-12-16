# WorldEngine

**Source:** [`WorldEngineAI/WEB-Dataset`](https://huggingface.co/datasets/WorldEngineAI/WEB-Dataset)
at revision `a11094a6402bf6243b1c1583f522f2782383f28a` (gated, CC BY-NC 4.0). Each task is one LeRobot
v3.0 dataset. The training copy came from an earlier distribution that is no longer available.
The counts agree across the two releases (90 tasks, 50,266 episodes and 199,332,169 frames at 60 fps).

**Result:** `lerobot/per_camera_reencoded/WorldEngine`, which the training mix reads: one merged
30 fps LeRobot v3.0 dataset of the 69 tasks whose metadata does not say `robot_type` "arx" (38,844 episodes, 711 h).
There is no separate re-encode step: the converter writes the 30 fps videos itself.

## Steps

The committed `scripts/convert_worldengine_to_lerobot.py` converts in three phases (its docstring has the details):
it keeps every second frame, drops the trailing `RESTORE` frames, renames and re-encodes the cameras (x264, CRF 22,
GOP 30) and records each episode's source in `meta/episode_sources.parquet`.

Request access on the dataset page, then [sign in](../README.md#download-a-dataset). Set `OUT` to a fresh
local directory and run from the repository root. The converter reads all 90 tasks by default.
To match the episode numbering in `worldengine.npz` and the geometry table, select the 69 training
tasks in alphabetical order from the pinned release.

```bash
TASKS=$(python - <<'PY'
import json
from scripts.convert_worldengine_to_lerobot import DEFAULT_SOURCE, Source

source = Source.open(DEFAULT_SOURCE)
tasks = []
for task in source.list_tasks():
    info = source.filesystem.read_text(f"{source.root}/{task}/meta/info.json")
    if json.loads(info)["robot_type"] != "arx":
        tasks.append(task)
if len(tasks) != 69:
    raise ValueError(f"Expected 69 training tasks, found {len(tasks)}")
print(",".join(tasks))
PY
)

python scripts/convert_worldengine_to_lerobot.py plan --output-root "${OUT:?}" --tasks "${TASKS:?}"
python scripts/convert_worldengine_to_lerobot.py convert --output-root "$OUT" --scratch-dir "$OUT/scratch" \
    --shard-index 0 --num-shards 1
python scripts/convert_worldengine_to_lerobot.py finalize --output-root "$OUT"
```

The training copy predates `meta/episode_subtasks.parquet` and the `source_robot_type` column of
`meta/episode_sources.parquet`. The loader reads neither.
