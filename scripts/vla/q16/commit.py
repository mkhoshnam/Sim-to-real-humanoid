"""Causal command preview in encoder order. No physics or future observations."""
import torch


def preview(chunk, offset, ticks, arm, hand, arm_step, hand_step, hand_from):
    if offset + ticks > chunk["right_arm"].shape[1]:
        raise ValueError("insufficient remaining plan")
    samples, errors = [], []
    for k in range(offset, offset + ticks):
        wa = chunk["waist"][:, k]
        a = torch.cat((wa[:, [0, 2]], chunk["right_arm"][:, k]), 1)
        h = chunk["right_hand"][:, k, hand_from]
        for half in range(2):
            arm = arm + (a - arm).clamp(-arm_step, arm_step)
            hand = hand + (h - hand).clamp(-hand_step, hand_step)
            if half == 0:  # same 25 Hz sampling phase as the expert recorder
                samples.append(torch.cat((arm, hand), 1))
                errors.append(torch.cat((arm-a, hand-h), 1).abs())
    return torch.stack(samples, 1), torch.stack(errors, 1)
