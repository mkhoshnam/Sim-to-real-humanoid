"""Step 30 Phase 3. Two matched continuations without changing any registered task."""
import os
import sys
from dataclasses import replace

from eval_v19 import BASE, MODELS, ROOT, digest, idle, log, require

ARMS = {"v19c": ("v19c_topple35", 0), "v19d": ("v19d_control35", 1)}


def build(arm):
    from mjlab.scripts.train import TrainConfig

    name, _ = ARMS[arm]
    task = "G1-Dex3-PickPlace-Cam-" + ("V19b" if arm == "v19c" else "V17")
    cfg = replace(TrainConfig.from_task(task), gpu_ids="all")
    cfg.env.scene.num_envs = 4096
    params = cfg.env.events["object_shapes"].params
    if arm == "v19c":
        require(params["p_cylinder"] == 0.5 and cfg.env.rewards["topple"].weight == -2, task)
    else:
        require("topple" not in cfg.env.rewards, task)
    params["p_cylinder"] = 0.35
    require("contact_high" not in cfg.env.rewards, task)
    a = cfg.agent
    a.seed, a.max_iterations, a.run_name = 1, 800, name
    a.resume = True
    a.load_run = MODELS["v17b"].parent.name
    a.load_checkpoint = MODELS["v17b"].name
    require(a.obs_groups["actor"] == ("actor",), "observation group")
    log(name, task, a.load_run, a.load_checkpoint, "cylinder", params["p_cylinder"],
        "topple", "topple" in cfg.env.rewards, "iterations", a.max_iterations, "seed", a.seed)
    return task, cfg


if __name__ == "__main__":
    require(digest(MODELS["v17b"]) == BASE, "v17b changed")
    if sys.argv[1:] == ["--check"]:
        from dataclasses import asdict
        import yaml
        c, d = (asdict(build(key)[1]) for key in ARMS)
        c["env"]["rewards"].pop("topple")
        for cfg in (c, d):
            cfg["agent"].pop("run_name")
        require(yaml.dump(c) == yaml.dump(d), "configurations differ beyond topple and run name")
        log("PASS matched training configurations")
    else:
        arm, = sys.argv[1:]
        name, gpu = ARMS[arm]
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu) and idle(gpu), "GPU unavailable")
        require(not list(ROOT.glob("*_" + name)), "existing run, refusing duplicate")
        task, args = build(arm)
        from mjlab.scripts.train import launch_training
        launch_training(task, args)
        require(digest(MODELS["v17b"]) == BASE, "baseline changed")
        log("TRAIN_COMPLETE", name)
