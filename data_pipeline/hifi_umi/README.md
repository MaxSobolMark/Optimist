# HiFi-UMI-2K

**Source:** [`simple-world-lab/HiFi-UMI-2K`](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K)
at revision `a53b7b5784afdd50b2fda9195c9f724ef75ffdaf` (CC BY 4.0, not gated). Two hand-held UMI
grippers with 200° fisheye hand cameras and a body-mounted head camera, LeRobot format, 25 fps.

**Result:** `lerobot/hifi_umi_2k/` (8.04 TB), with `README.md`, every `data/` and `meta/` file and three
views per part (`head_main`, `left_hand_down`, `right_hand_down`). The loader reads the copy directly.

## Download

Set `ROOT` to the local `hifi_umi_2k/` directory. Add `--dry-run` to check the selection first.

    uvx --from huggingface_hub hf download simple-world-lab/HiFi-UMI-2K --repo-type dataset \
        --revision a53b7b5784afdd50b2fda9195c9f724ef75ffdaf --local-dir "${ROOT:?}" \
        --include "README.md" --include "*/data/*" --include "*/meta/*" \
        --include "*/videos/observation.images.head_main/*" --include "*/videos/observation.images.*_hand_down/*"
