# Dataset exploration

The episode viewer and annotation census use the shared LTX datasets by default. The default index records
`optimist_explorer` as its source configuration. The explorer adds any missing integrated datasets
(FineART, RealSource World and AgiBot World 2026's PhysicalReasoning and ReinforcementLearning parts;
`INTEGRATED_DATASETS`), with ABC keeping every episode whose duration matches its frames at 30 fps
(`with_pending_recipe_changes`). It uses the config's actual dataset loaders, without model inference. A dataset is
known by its kind, the sub-dataset's `assets.asset_id`.

Every dataset is read from the roots the config names. Build and serve from a host with access to your bucket.
Set `OPTIMIST_PRECOMPUTE_CACHE_DIR` to the prepared RoboCOIN cache.
Sources are indexed one after another, so large mixes are built as shards in parallel processes, each into its own
database (`--datasets` picks the kinds, `--shard INDEX COUNT` a slice of their sources), then merged:

```bash
export PYTHONPATH="$PWD/src:$PWD"
.venv/bin/python -m apps.dataset_exploration_webapp.index --database shards/abc.sqlite --datasets abc_130k
.venv/bin/python -m apps.dataset_exploration_webapp.index --database shards/robocoin_0.sqlite --datasets robocoin \
  --shard 0 4
# ... one process per remaining (kind, shard) ...
.venv/bin/python -m apps.dataset_exploration_webapp.index --database source-index.sqlite --merge shards/*.sqlite
.venv/bin/python -m apps.dataset_exploration_webapp.filter_index \
  --source source-index.sqlite --database exploration.sqlite
.venv/bin/python -m apps.dataset_exploration_webapp.server \
  --database exploration.sqlite --cache /path/to/video-cache --port 7881 --training-samples --argus
```

Clips are encoded with the `ffmpeg` on PATH, which must be 5.1 or newer (`-fps_mode`); TPU hosts ship 4.4, so put the
venv's static binary (`imageio_ffmpeg.get_ffmpeg_exe()`) first on PATH. Forward the host's port and visit
localhost:7881. The server binds to loopback by default, supports video byte ranges, and accepts only the filtered
index; use a separate video cache for each filtered database. It downloads each source video into `<cache>/sources`
the first time it is played or read for a training sample.

The "Training mix" tab shows each dataset's share of the training samples: the clip starts the loader admits, which
one epoch draws once each (the mix's sampler draws without replacement and ignores the mixing weights).

## Argus steps

`server --argus` adds the Argus play-by-play and Flora subtask steps to the episode explorer, from the original
merged tables. In the viewer, every frame of a labelled episode is prompted by the step
covering it, verbatim, and `argus_step_table_name` decides which datasets get a step table at all (RoboCOIN and the
datasets without a table keep their own prompts). The tables live under `step_tables/argus_v1_flora_v1/`
in your data bucket.

## Instruction search

The "Instruction search" tab ranks the training annotations of every dataset against a typed
instruction, and shows for each match its sample, segment and episode counts in total and per
dataset. Clicking a dataset lists the episodes carrying that annotation and plays them from the
annotation's first frame. Embed the prompts of the filtered index once, then pass the file to the
server:

```bash
.venv/bin/python -m apps.dataset_exploration_webapp.prompt_search \
  --database /path/to/exploration.sqlite --output /path/to/prompt-embeddings.npz
.venv/bin/python -m apps.dataset_exploration_webapp.server \
  --database /path/to/exploration.sqlite --cache /path/to/video-cache \
  --prompt-embeddings /path/to/prompt-embeddings.npz
```

The score blends the cosine similarity of `BAAI/bge-small-en-v1.5` sentence embeddings with the
word overlap between the two texts, so instructions that differ in one decisive word (left/right,
a colour) rank below the literal wording. Matches are exact training prompts: differences in case or
punctuation are separate rows, as they are separate text embeddings in training. The server refuses
an embeddings file whose prompts differ from the index's.

`--config` selects the training config. A configuration whose sub-datasets run without `rl_mode`, such as the
default, has no Monte Carlo (MC) return targets. It is indexed without them, and the viewer hides the "Monte Carlo
training targets" plot.
Training splits and filters are preserved, except ABC's episode filter (see above). Normalization, text embeddings and
latent stores are unnecessary for this metadata/return inspection.

If the selected RoboCOIN episode coverage has not been cached, prepare it explicitly
before indexing (use a task-specific cache directory):

```bash
.venv/bin/python -m apps.dataset_exploration_webapp.prepare_cache \
  --cache "$OPTIMIST_PRECOMPUTE_CACHE_DIR"
```

This calls the training loader's precompute. The indexer
itself fails on missing caches instead of silently rebuilding them. `--shard INDEX COUNT`
splits the RoboCOIN sources across parallel processes.

Rerunning the builder resumes committed episodes. Changing the resolved config
requires a fresh database. Index data and decoded video caches belong outside the
source checkout.

## Prompt rewrites

A training config with `prompt_variants_path` does not train on the source prompts the index records:
its `PromptVariantSampler` replaces each one with an entry of `[canonical rewrite, paraphrase, ...]`
from the variants file, where the canonical rewrite restates the prompt in the instruction style shared
by every dataset. Training draws one entry uniformly per sample in "sample" mode, or always the
canonical rewrite in "canonical" mode. `server --prompt-variants` reads the variants file of the
training config named in the index's provenance, as that config is currently registered, and shows
each annotation's rewrites in the census, the episode explorer and instruction search, and flags
prompts the file lacks, which would fail training. The census search also matches the rewrites. When
the config rewrites prompts, `prompt_search` embeds every rewrite as well, so an instruction worded
like any trained text finds its source annotation.

## Training samples

`server --training-samples` adds a "Training sample" panel to the episode explorer. For the frame at
the playhead it assembles the sample the training loader would produce, using the index's own
configuration and dataset locations: every configured image view (history and prediction clips), with
the camera crop, tile layout and padding of training, and the resolved prompt. It also draws the
sample's unified state and action chunk on the source's robot (`robot_actions`), each arm posed by
inverse kinematics, with each arm's largest IK residuals. Crops
and RoboCOIN subtask slots are drawn from a seed, so "Redraw crops and prompt" shows another draw of
the same sample; with `--prompt-variants` the panel also shows the rewrite the training sampler draws
for that seed. Model-side augmentation, such as color jitter applied in the training step, is not part
of the loader and is not shown. The server resolves the configuration in the background at startup
(minutes for `gs://` roots, seconds on a restart, which reads the resolution saved in the cache directory), then builds
a loader holding only the requested episode on its first sample (RoboCOIN's hold their whole source).

## Definitions

- An annotation is the exact resolved training prompt, including canonical
  corrections. Blocked prompts and annotations with no eligible frames are removed.
- A segment is a maximal contiguous interval of eligible frames for a prompt.
  Filtered gaps and episode boundaries split segments; repeated slots are merged.
- Samples count eligible training start frames for that annotation, using the
  loader's filtered global index. They are not weighted sampler draws. Overlapping
  RoboCOIN annotations each count a shared eligible frame, so their totals can
  exceed the dataset's unique start-frame count.
- Duration statistics describe only surviving segments, in retained frames or
  seconds using the episode's native FPS. Episodes with no eligible frames are removed.
- Video and timelines omit every ineligible frame. Displayed time is compacted
  playback time; MC values are copied unchanged from the corresponding native frames.
- MC curves use the loader's precomputed targets. RoboCOIN curves use its
  per-subtask closed-form function, including configured reward scale/bias and
  discount. Other datasets use their precomputed return arrays. A change in
  annotation does not invent an additional terminal reward or return reset.
- Counts describe the configured dataset selection, independent of any particular
  run's rolling-fragment artifact availability or stochastic sampler history.
- The census can be grouped by training annotation, by dataset task, or (for ABC) by subtask
  annotation. A dataset task is the coarse `meta/tasks` name each episode was recorded under,
  before per-episode annotations, canonical corrections, or subtask expansion. Grouped by task,
  every retained segment of an episode counts toward each of the episode's tasks.

Run the focused tests from the repository root.

```bash
.venv/bin/python -m pytest apps/dataset_exploration_webapp/index_test.py \
  apps/dataset_exploration_webapp/robot_actions_test.py -q
```

Before filtering, verify all configured source/episode IDs (this requires an index built without
`--episodes-per-task`) and check that each sampled training frame's prompt is an active indexed
annotation and, where MC targets are indexed, that they match the assembled training sample:

```bash
.venv/bin/python -m apps.dataset_exploration_webapp.verify_index \
  --database /path/to/source-index.sqlite --report /path/to/verification.json
```

Use `--datasets robocoin agibot_world` to audit completed datasets while the others
are still indexing. Each selected dataset must have complete source coverage.

The filtering pass checks that retained frame counts equal the audited training
eligibility counts, every retained frame has an allowed annotation, every stored
segment contains only eligible frames, and the output database passes integrity
checks. It creates a new database without changing the audited source index.
