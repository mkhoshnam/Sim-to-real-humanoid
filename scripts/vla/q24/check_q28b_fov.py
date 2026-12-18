"""Step 28B offline geometry sanity check. No scene labels or simulated observations."""
import torch

from g1pp.perception import Intrinsics, pelvis_T_torso, torso_T_optical_nominal


def main():
    lens = Intrinsics.from_fovy(456, 256, 42)
    x, y = torch.meshgrid(torch.linspace(.25, .45, 41), torch.linspace(-.38, .10, 97), indexing="ij")
    xyz = torch.stack([x, y, torch.full_like(x, .025)], dim=-1).reshape(-1, 3)
    cam_r, cam_p = torso_T_optical_nominal()
    masks = {}
    for yaw in (.35, 0., -.65, -.70, -.35):
        angle = torch.tensor([yaw])
        r, p = pelvis_T_torso(angle, angle * 0, angle * 0)
        opt = ((xyz - p[0]) @ r[0] - cam_p) @ cam_r
        u = lens.fx * opt[:, 0] / opt[:, 2] + lens.cx
        v = lens.fy * opt[:, 1] / opt[:, 2] + lens.cy
        left, right = u < -.5, u >= lens.width - .5
        if yaw == -.65:
            for a, b in ((.31, .08), (.40, .10), (.31, .10)):
                i = ((xyz[:, 0]-a)**2+(xyz[:, 1]-b)**2).argmin()
                print("x y u v", a, b, round(u[i].item(), 1), round(v[i].item(), 1))
        inside = (opt[:, 2] > 0) & ~left & ~right & (v >= -.5) & (v < lens.height - .5)
        masks[yaw] = inside
        print("yaw, in frame, left, right, vertical-only misses", yaw, int(inside.sum()), int(left.sum()),
              int(right.sum()), int((~inside & ~left & ~right).sum()), "below-all", int((v >= lens.height - .5).sum()))
    shared = masks[.35] & masks[0.] & masks[-.65]
    print("grid size, shared visible", len(xyz), int(shared.sum()))
    for yaw in (.35, 0., -.65):
        missing = ~masks[yaw]
        print("start, outside at start, inside at -0.35", yaw, int(missing.sum()), int((missing & masks[-.35]).sum()))


if __name__ == "__main__":
    main()
