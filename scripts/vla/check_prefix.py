"""CPU checks for G1 delay training. Run in the Denver GR00T environment."""
from types import SimpleNamespace
import tempfile

import numpy as np
import pandas as pd
import torch

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.data.dataset.fast_sharded_dataset import FastShardedSingleStepDataset
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import (
    Gr00tN1d7ActionHead, MultiEmbodimentActionEncoder, g1_prefix_inputs, g1_prefix_lengths,
)


def check_history():
    configs = {k: SimpleNamespace(delta_indices=v, modality_keys=["x"]) for k, v in
               dict(video=[-20, 0], language=[0], state=[0], action=list(range(40))).items()}
    ep = pd.DataFrame({k + ".x": list(range(80)) for k in configs})
    ep["language.x"] = "pick"
    loader = SimpleNamespace(modality_configs=configs, allow_padding=True)
    for t in range(41):
        selected = FastShardedSingleStepDataset.frame_indices(loader, np.array([t]), len(ep))
        data = extract_step_data(ep, t, configs, EmbodimentTag.REAL_G1, allow_padding=True)
        assert data.images["x"] == [max(0, t-20), t]
        np.testing.assert_array_equal(selected, np.unique(data.images["x"]))
        np.testing.assert_array_equal(data.actions["x"].ravel(), np.arange(t, t+40))


def check_prefix():
    lengths = torch.tensor([0, 6, 8, 10, 12])
    assert set(g1_prefix_lengths(5000, "cpu").tolist()) == {0, *range(6, 13)}
    targets = torch.randn(5, 40, 4)
    noisy = torch.randn_like(targets)
    mask = torch.ones_like(targets)
    mask[..., -1] = 0
    steps = torch.arange(5)
    x, valid, times = g1_prefix_inputs(targets, noisy, mask, steps, lengths, 1000)
    for i, d in enumerate(lengths):
        assert torch.equal(x[i, :d], targets[i, :d]) and torch.equal(x[i, d:], noisy[i, d:])
        assert not valid[i, :d].any() and torch.equal(valid[i, d:], mask[i, d:])
        assert (times[i, :d] == 1000).all() and (times[i, d:] == i).all()
    enc = MultiEmbodimentActionEncoder(4, 16, 1)
    ids = torch.zeros(5, dtype=torch.long)
    assert torch.equal(enc(x, steps, ids), enc(x, steps[:, None].expand(-1, 40), ids))
    enc(x, times, ids).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in enc.parameters())
    cfg = Gr00tN1d7Config(g1_prefix_rtc=True)
    with tempfile.TemporaryDirectory() as temp:
        cfg.save_pretrained(temp)
        assert Gr00tN1d7Config.from_pretrained(temp).g1_prefix_rtc
    # Exercise the actual inference loop with a small deterministic stand-in for the transformer.
    cfg.strict_action_padding_mask = cfg.use_alternate_vl_dit = cfg.add_pos_embed = False
    seen = []
    enc.register_forward_pre_hook(lambda module, args: seen.append(args[1].clone()))
    head = SimpleNamespace(config=cfg, action_dim=4, action_horizon=40, num_inference_timesteps=4,
                           num_timestep_buckets=1000, action_encoder=enc,
                           model=lambda **kw: kw["hidden_states"],
                           action_decoder=lambda y, ids: y[..., :4])
    opts = dict(action_horizon=8, rtc_overlap_steps=8, rtc_frozen_steps=8, rtc_ramp_rate=3.)
    result = Gr00tN1d7ActionHead.get_action_with_features(
        head, torch.zeros(5, 2, 16), torch.zeros(5, 1, 16), ids, SimpleNamespace(),
        {"action": targets}, opts)
    assert torch.equal(result.action_pred[:, :8], targets[:, :8])
    assert len(seen) == 4 and all((s[:, :8] == 1000).all() and (s[:, 8:] == i*250).all()
                                  for i, s in enumerate(seen))


if __name__ == "__main__":
    torch.manual_seed(7)
    check_history()
    check_prefix()
    print("PASS causal video history, action alignment, prefix loss, gradient, config, frozen inference")
