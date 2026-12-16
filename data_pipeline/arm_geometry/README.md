# Arm geometry: where each dataset's arm spacing and grasp point come from

Bimanual actions are expressed in the left arm's base frame, so every two-arm dataset needs the right arm's base in
the left base's frame and the grasp point on each arm's last link. Obtain the per-episode tables listed
below separately before training.

| Dataset | Right base in left base | Grasp point | Source |
|---|---|---|---|
| AgiBot World 2026, HiFi-UMI | not set by us | as logged | Both arms are logged in one frame, so no calibration between the arms is needed. |
| AgiBot World Beta | the published G1 mount | 0.209 m | AgiBot's GenieSim `G1_120s` meshes: the centroid of the closed pads. The pad contact lies between 0.179 and 0.209 m; 0.209 m is used (`optimist_core.agibot_g1_kinematics`). The sim's `gripper_center_link` (0.100 m) is not the grasp point. |
| FineART | 0.915 m, arms facing each other | 0.156062 m | Trossen's `stationary_ai.urdf.xacro` and the `ee_gripper` of `_wxai.urdf.xacro`. |
| RealSource | the RS-02 URDF mounts | from the URDF | Realman's RS-02 URDF (in the gated HF repo). Recording units whose right-arm chain is broken are left out with a per-episode unit table and a list of excluded camera serials (`RealSourceDataConfig.episode_unit_table_path`, `excluded_camera_serials`). |
| RoboCOIN (AgileX) | 0.600 m | 0.13503 m | AgileX `aloha_tracer2.urdf` (`optimist_core.agilex_aloha_kinematics`). The action recipes use [per-episode joint exclusions](../robocoin/README.md#preparing-the-copy). |
| WorldEngine | 0.77 m | the YAM default | The dataset's setup figure marks 77 cm between the arms. A per-episode table (`worldengine_r2_table_r2c.parquet`) drops the episodes that cannot be placed: recorded on another robot, or with bad joint zero offsets. Some early training used 0.80 m (`_WORLDENGINE_LEGACY_AUDITED_RIGHT_BASE_SPACING_M`, kept so old shard-eligibility files still match). |
| MolmoAct2 YAM | 0.50 m | the YAM linear-gripper point | The MolmoAct2 authors' rig drawing (allenai/molmoact2 issue #2). |
| ABC-130k | per episode, 0.61 or 0.80 m | per episode | Fitted, not published: `abc_rig_table_r2c.parquet` solves each episode's mount from its logged poses where they exist, otherwise infers it from the station or camera; about 41k episodes without logged poses are taken as 0.61 m. Episodes with status `VERIFIED_LOGGED_POSE`, `VERIFIED_CAMERA` or `VERIFIED_CAMERA_TRANSFER` are used. |
| RoboMIND 2.0 (Franka, AgileX fixed and mobile) | — | — | The action recipes exclude all three setups because their arm geometry could not be verified. The video recipes can still use them. |
