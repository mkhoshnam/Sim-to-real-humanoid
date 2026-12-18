# third_party

`mujoco_menagerie/` is not in the git repository (it is its own git clone). Only `unitree_g1/` is used, and only to
rebuild the G1 + Dex3 MJCF in `assets/g1_dex3/` with `src/g1pp/assets/build_g1_dex3.py`. The built model is already
in `assets/`, so training and evaluation do not need it.

To restore it at the exact commit that was used:

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
cd third_party/mujoco_menagerie
git sparse-checkout set unitree_g1
git checkout 526cc497b73413ecd990200b926be9357c6e6b26
```
