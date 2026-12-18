"""Find an open->closed synergy for the right Dex3 hand: fingertip/thumb-tip aperture analysis."""
import itertools, mujoco, numpy as np
m = mujoco.MjModel.from_xml_path("assets/g1_dex3/g1_dex3.xml"); d = mujoco.MjData(m)
def qa(n): return m.jnt_qposadr[m.joint(f"right_hand_{n}_joint").id]
def tip(geom):
    g = m.geom(geom).id; b = m.geom_bodyid[g]
    c = d.geom_xpos[g]; R = d.geom_xmat[g].reshape(3, 3); h = m.geom_size[g]
    # farthest box corner direction from body origin along the box's long axis
    ax = int(np.argmax(h)); v = R[:, ax] * h[ax]
    p1, p2 = c + v, c - v
    o = d.xpos[b]
    return p1 if np.linalg.norm(p1 - o) > np.linalg.norm(p2 - o) else p2
def tips(q):
    d.qpos[:] = 0; d.qpos[3] = 1
    for k, v in q.items(): d.qpos[qa(k)] = v
    mujoco.mj_kinematics(m, d); mujoco.mj_forward(m, d)
    return tip("right_hand_thumb_2_collision"), tip("right_hand_index_1_collision"), tip("right_hand_middle_1_collision")
for n in ["thumb_0","thumb_1","thumb_2","index_0","index_1","middle_0","middle_1"]:
    print(n, m.jnt_range[m.joint(f"right_hand_{n}_joint").id])
best = []
for t0, t1, t2, f in itertools.product(np.linspace(-1, 1, 9), np.linspace(-1.0, 0.72, 9), np.linspace(-1.7, 0, 9), np.linspace(0, 1.5, 7)):
    q = dict(thumb_0=t0, thumb_1=t1, thumb_2=t2, index_0=f, index_1=f, middle_0=f, middle_1=f)
    th, ix, md = tips(q)
    best.append((np.linalg.norm(th - (ix + md) / 2), t0, t1, t2, f))
best.sort()
print("closest pinch configs (dist, t0,t1,t2,f):")
for b in best[:8]: print(np.round(b, 3))
th, ix, md = tips({})
print("zero pose aperture thumb->fingers mid:", np.linalg.norm(th - (ix + md) / 2), " grasp site:", d.site("right_grasp").xpos, "tips", th, ix, md)
d0 = d.xpos[m.body("right_wrist_yaw_link").id].copy(); R0 = d.xmat[m.body("right_wrist_yaw_link").id].reshape(3,3)
print("tips in wrist_yaw frame (zero pose):", [np.round(R0.T @ (p - d0), 3) for p in (th, ix, md)])
print("---- synergy interpolation")
qc = dict(thumb_0=0.0, thumb_1=-0.14, thumb_2=-1.06, index_0=1.0, index_1=1.0, middle_0=1.0, middle_1=1.0)
for name, qo in {"zero": {k: 0.0 for k in qc}, "pre": dict(thumb_0=0.0, thumb_1=0.4, thumb_2=-0.2, index_0=0.2, index_1=0.2, middle_0=0.2, middle_1=0.2),
                 "pre2": dict(thumb_0=0.0, thumb_1=0.2, thumb_2=-0.4, index_0=0.3, index_1=0.0, middle_0=0.3, middle_1=0.0)}.items():
    print(name)
    for s in np.linspace(0, 1, 6):
        q = {k: (1 - s) * qo[k] + s * qc[k] for k in qc}
        th, ix, md = tips(q); fm = (ix + md) / 2
        b = m.body("right_wrist_yaw_link").id; R0 = d.xmat[b].reshape(3, 3); o = d.xpos[b]
        print(f"  s={s:.1f} aperture={np.linalg.norm(th - fm):.3f} mid(wrist)={np.round(R0.T @ ((th + fm) / 2 - o), 3)}")
