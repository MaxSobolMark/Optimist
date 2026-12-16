> Historical procedure. This archive omits the original lab jobs and their private inputs.

# Historical training plans for the teacher and scorer

For a new joint training mix, use the [current catalog builder](../README.md#build-a-new-training-mix).
The original teacher and scorer runs reused earlier files to keep their training samples aligned.
Reproducing them exactly requires the earlier recipes, manifests and private inputs. Those materials
and the launch scripts are absent from the source distribution.

## Teacher episode selection

For the teacher (`optimist_base_video`), the original builder copied each unchanged dataset entry
from an earlier resolved-datasets manifest. It repeated discovery only for the dataset whose image
views had changed. This kept the same episode selection for every other dataset.

## Scorer catalog

The scorer (`optimist_value`) used the same eligible starts as a prior value run. One private dataset
lost its scene camera. The builder removed that camera from its fragment list and set
`mask_absent_cameras=True`. It combined the scorer's datasets and resolved manifest with the earlier
catalog settings to build a 128-host producer plan with 32 samples per host step.

The earlier catalog identified each eligibility file by a signature of the dataset settings,
including commanded gripper delay. When the files were written, the delays were 0.9 s for
AgiBot World Beta and 0.225 s for RoboMIND 2.0. The two earlier runs used the same files with
delays of 0.93 s and 0.228 s. The historical builder reproduced the original signatures using the
old delays for lookup. The synchronized epoch length of 57,626 steps and the per-source transition
counts matched the earlier catalog.

The release excludes the private dataset. Recompute eligibility and build a new catalog with the
actual sources and timing settings. Expect the sample counts and ordering to change.
