> Historical procedure. This archive omits the original lab jobs and their private inputs.

# Mistake windows

The video recipes sample extra clips around missed grasps, drops, knock-overs and failed placements.
The release excludes the window files and the original mining jobs. Supply reviewed windows for your
episodes or set `rolling_fragment_upsampling=None` on the teacher recipe before deriving the student
recipe. [Rebuild the sampling plan](../../../docs/release/training.md#build-a-sampling-plan) after
either change. Disabling upsampling changes the training distribution.

## Prepare the inputs

The [window reader](../../../packages/optimist-data/src/optimist_data/rolling_fragments/mix.py)
expects a JSON object with `version` set to 1 and a `windows` array. Each window gives a `repo_id`,
`episode_position`, `episode_length` and an inclusive range of episode-local start frames from
`first_start` to `last_start`. Include `source_name` when multiple catalog sources read the same
repository. Verify episode positions and lengths against the converted data.

For a mistake spanning times `before` to `after`, a clip overlaps the mistake if its start falls
in `[before - 3 s, after + 1.5 s]`. This accounts for the prediction and history windows. The
catalog combines overlapping ranges for each source and episode, then intersects them with eligible
starts before adding extra copies.

The [video recipe](../../../src/optimist/training/config/configs/ltx.py) expects these filenames
under `failure_mining/windows/`. The counts describe historical inputs before all exclusions.

| File | Windows | Source |
| --- | ---: | --- |
| `mistake_windows_abc.json` | 20,680 | Claude Opus review of ABC-130k's human annotations |
| `mistake_windows_failed_retry.json` | 9,370 | Gripper scan after removing TRI LBM alone |
| `mistake_windows_without_abc.json` | 4,982 | Reviewed candidates from eight older datasets |

## How the original windows were selected

**Candidate review.** The team scanned 2,929 hours across WorldEngine, RoboMIND 2.0, RealSource,
FineART and AgiBot World 2026 in 555 jobs of up to 500 episodes each. Detectors used mapped states
and actions to find failed retries, repeated gripper cycles, backtracks with a second reach, slips
and drops. Additional signals came from RoboMIND's timed Argus mistakes and AgiBot's Error Frames.

Opus reviewed 450 pilot windows using grids of frames sampled 0.2 seconds apart, showing both
wrists, the scene and the gripper command. Reviewers graded 72 clips by hand. They confirmed 61%
of the mistakes Opus identified, with missed grasps the most reliable. The full run covered 17,050
windows. It retained missed grasps and drops across sources, plus knock-overs and failed placements
on WorldEngine. The resulting 4,002 windows supplemented 18,669 earlier windows from October.
The original October code and complete prompt files are unavailable.

**Failed retries.** A second scan covered RealOmin, DROID, Hy-Embodied, OpenNeoData, HiFi-UMI and
RoboCOIN's AgileX repositories. Only failed retries passed the pilot review. Reviewers confirmed
5 of 8 examples on RealOmin and 8 of 8 on DROID, with correct timing. Each detection at time `t`
covered `[t - 1 s, t + 1 s]`. The scan also carried forward the older windows without ABC.

The original failed-retry file contained 10,007 windows. Removing TRI LBM's 637 leaves 9,370.
Exclude any remaining RealOmin windows because the training conversion is private. The final count
still needs verification. DiverseUMI was scanned but its windows were never used.

**ABC review.** Opus reviewed frame grids for all 38,143 human-labelled mistake spans, confirming
20,681. One was dropped, leaving 20,680 windows. Agreement with hand grades was 83% on graded spans.
