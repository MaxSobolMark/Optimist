# What the action expert remembers

The video backbone sees earlier camera frames. Separately, an action expert can read executed actions,
past states, both, or neither. Two policies using the same camera window can therefore require different
request fields. Read the server's `expert_history_contract` before building a request.

The [model configuration](../src/optimist/video_prediction/joint/config.py) stores these inputs in
`JointVideoModelConfig.expert_history`. The optional `expert` field names the flow expert that reads
the history. The model derives the prefix specification for MaxDiffusion from that configuration.
Value experts do not read these prefix tokens.

## Which representation goes where?

Optimist and Optimist-Base both use gripper poses. Each incoming YAM history
row contains 16 values for the two arms. The expert encodes the motion of each wrist in
its current frame. The selected action chunk contains 90 rows of 20 values each. Read the
[request format](remote_inference.md#check-the-client-and-request-format) before preparing
a client observation.

## State history

`StateHistorySpec.lag_seconds` lists positive lags in increasing order. `StateHistoryLayout.row_lags`
gives the actual order of rows in batches, masks, latent bundles and requests. For a chronological
history with lags of 0.1 through 1.5 seconds, row zero is the pose **1.5 seconds ago**.
The raw history passes through the same state transforms as the current observation.

The [model](../src/optimist/video_prediction/joint/model.py) computes relative-pose features in float32.
The current step contributes 20 values, including both directions of the relative pose between the wrists.
For a lag, each arm's past pose is expressed in that arm's current frame. With current wrist transforms
`L, R` and earlier transforms `L_j, R_j`, those motions are `inverse(L) × L_j` and `inverse(R) × R_j`.
Each contributes nine values. The two past gripper openings bring the own-motion row to 20.
The full row also carries both directions of the earlier inter-arm pose.

| Layout | Order | Lag width | Total width for 15 lags | Statistics format |
| --- | --- | ---: | ---: | --- |
| `chronological_own_motion` | Oldest first, current last | 20 | 320 | v3 |
| `chronological` | Oldest first, current last | 38 | 590 | v2 |
| `legacy_by_lag` | Current first, most recent lag next | 38 | 590 | v1 |

The statistics file version, latent-bundle schema and serving protocol have separate version numbers.
A 590-column file still needs the correct layout. Historical by-lag weights use a different center for
own-motion terms and linear interpolation for client ticks. The current statistics writer produces the
two chronological formats.

For the chronological layouts, [UMI scaling](../src/optimist/video_prediction/joint/umi_proprio.py)
uses the midpoint of each column's q01 and q99 and divides by half the range, floored at 0.001.
The normalized features are clipped to ±3. If `hide_grippers` is set, the expert zeros the current and past
gripper entries after scaling, preserving the embedding widths.

The resulting model inputs are `proprio_prefix_current` (20 features per sample),
`proprio_prefix_lags` (one row per lag) and `proprio_prefix_lags_is_pad` (one boolean per lag).
The expert hides padded rows. The chronological [statistics writer](norm_stats.md#expert-state-history)
excludes them and records valid counts. A column needs at least two real values.

## Action history

`ActionHistorySpec.steps` counts executed steps. Its `frame` must agree with the action space's
`chunk_delta_frame`. The client sends reached and commanded poses, the step duration and padding.
The configured commanded action groups determine which components use commanded values. The loader
and request transforms form chunk deltas in the training frame and apply the recipe's action normalization.
Each past step becomes a clean token before the noised action chunk. The clean tokens use the clean
diffusion timestep.

## Sampling and reset

The [sampling functions](../packages/optimist-core/src/optimist_core/past_samples.py) resolve timestamps
to the nearest recorded tick for chronological histories. An exact tie selects the earlier tick.
A query outside the recorded interval takes the nearest endpoint. A query more than one nanosecond
before the start also has its padding flag set. Keep the row and its flag together when reordering data.

Each environment needs its own state and frame buffers. Clear them at an episode boundary. On the
first observation all earlier lags are padded. As history fills, the mask should shrink from the recent end.
When checking a new dataset, compare both the selected timestamps and the rows after normalization.
Equal tensor shapes cannot reveal a reversed lag order or a one-step shift.

## Serving contract

[`expert_history_serving_contract`](../packages/optimist-core/src/optimist_core/yam_inputs.py) publishes
a version and a list of segments. Each segment names its request fields and timing. A server reading
history requires the request to echo the contract version (currently 2). The request validator checks
finite floating-point rows, exact shapes, boolean masks and timing within `1e-9` seconds. Use the
published lag values directly to avoid rounding the echo.

The [YAM policy helpers](../src/optimist/policies/yam_policy.py) build the versioned request.
The [planner rig client](../apps/planner_harness/rig_client/client.py) handles no history or one oldest-first
state segment sampled by nearest tick. It rejects action histories and interpolated by-lag segments.
Inspect [the server metadata](remote_inference.md#check-the-client-and-request-format) before connecting it.

## Adding a recipe

1. Set `model.expert_history` and the data factory's `action_history_steps` consistently.
   [TrainConfig](../src/optimist/training/config/train_config.py) checks timing, action frame and representation.
2. For state history, select a layout and distinct statistics path. Check that every source can supply the
   required poses and resolve the same lags at its native frame rate.
3. Freeze the [ordinary and history statistics](norm_stats.md). If reusing a frozen mapping, record the
   original catalog and normalization path in the recipe. Keep the data producer and trainer in agreement.
4. Mirror the contract in the serving data and metadata. Check a padded first frame, a full window, a reset
   and a deliberate timing mismatch. Compare the expert inputs from training and serving on identical poses.
5. Check the pose and token-position markers in the checkpoint assets. Token positions can differ even when
   every parameter shape matches. Preserve the markers when assembling a serving checkpoint.
