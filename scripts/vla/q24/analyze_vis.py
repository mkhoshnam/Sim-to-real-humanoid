"""Step 24 analysis (offline, CPU). Why does the camera-only shape selector often see only one candidate?

Inputs per run tag (output/vla/q24/): <tag>_dump.npz from scene_vis.py --dump, <tag>.json (episodes) and the published
Step 22/23 result output/vla/q22/<tag>.json (outcomes + the selector decisions that were actually made).

Simulator geometry (camera pose, object poses, rendered depth) is used HERE ONLY, to explain failures after the fact.
The selector never saw any of it.

For every object we measure, in the exact image the selector used:
  in_view   fraction of the object's projected silhouette inside the image
  unocc     fraction of its camera-facing, in-view surface points not hidden (rendered depth test, 1 cm)
  occluder  'object' if hidden points lie behind the other object, else 'robot/other' (something nearer)
  colour_px pixels of the instructed-hue mask inside its silhouette
  comp      the connected component covering it: size, whether it passes the selector filter (>= 40 px, >= 5x5),
            whether it is one of the two candidates the selector scored, whether it also covers the other object
and assign one cause to every object the selector did not get as a candidate.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/vla/q22"))
from vision import parse  # noqa: E402  same parser as the selector

R = ROOT / "output/vla/q24"
Q22 = ROOT / "output/vla/q22"


def hue_mask(rgb, hue):
    """Identical thresholds to vision.patches (before the component filter)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    m = ((abs((h.astype('int16') * 2 - hue + 180) % 360 - 180) <= 22) & (s >= 70) & (v >= 32)).astype('uint8')
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def surface(kind, dims, n=9):
    """Points and outward normals on the object surface, object frame (centre at origin)."""
    pts, nor = [], []
    g = np.linspace(-1, 1, n)
    if kind == "block":
        h = np.array(dims) / 2
        for ax in range(3):
            for sgn in (-1, 1):
                a, b = [i for i in range(3) if i != ax]
                for u in g:
                    for v in g:
                        p = np.zeros(3); p[ax] = sgn * h[ax]; p[a] = u * h[a]; p[b] = v * h[b]
                        nn = np.zeros(3); nn[ax] = sgn
                        pts.append(p); nor.append(nn)
    else:
        r, hh = dims[0], dims[1] / 2
        for t in np.linspace(0, 2 * np.pi, 4 * n, endpoint=False):
            for z in g * hh:
                pts.append([r * np.cos(t), r * np.sin(t), z]); nor.append([np.cos(t), np.sin(t), 0])
        for sgn in (-1, 1):
            for rr in np.linspace(0, r, n // 2 + 1):
                for t in np.linspace(0, 2 * np.pi, 2 * n, endpoint=False):
                    pts.append([rr * np.cos(t), rr * np.sin(t), sgn * hh]); nor.append([0, 0, sgn])
    return np.array(pts, float), np.array(nor, float)


def project(pw, cam_pos, cam_q, K):
    Rc = qmat(cam_q)
    pc = (pw - cam_pos) @ Rc  # world -> ROS optical frame (x right, y down, z forward)
    z = pc[:, 2]
    uv = (pc @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    return uv, z, Rc


def analyse_object(o, opos, oquat, cam_pos, cam_q, K, depth, W, H):
    p, nrm = surface(o["kind"], o["dims"])
    Ro = qmat(oquat)
    pw = p @ Ro.T + opos
    nw = nrm @ Ro.T
    uv, z, _ = project(pw, cam_pos, cam_q, K)
    front = ((cam_pos - pw) * nw).sum(1) > 0
    infront = z > 0.05
    # silhouette = convex hull of all projected points (unclipped), then clipped to the image
    hull = cv2.convexHull(uv[infront].astype(np.float32))
    full = abs(cv2.contourArea(hull))
    sil = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(sil, np.round(hull).astype(np.int32), 1)
    inside = int(sil.sum())
    in_view = min(1.0, inside / full) if full > 0 else 0.0
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inimg = infront & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    sel = front & inimg
    hidden_mask = np.zeros(len(pw), bool)
    if sel.any():
        d = depth[v[sel], u[sel]].astype(float)
        hidden_mask[np.where(sel)[0]] = (d > 0) & (d < z[sel] - 0.01)
    n_front_in = int(sel.sum())
    unocc = 1 - hidden_mask[sel].mean() if n_front_in else 0.0
    return dict(sil=sil, hull=hull, in_view=float(in_view), n_front_in=n_front_in, unocc=float(unocc),
                hidden_uv=np.stack([u[hidden_mask], v[hidden_mask]], 1), hidden_depth=None,
                centre_uv=project(opos[None], cam_pos, cam_q, K)[0][0], dist=float(np.linalg.norm(opos - cam_pos)))


def run(tag):
    dump = np.load(R / f"{tag}_dump.npz")
    mine = json.loads((R / f"{tag}.json").read_text())
    pub = json.loads((Q22 / f"{tag}.json").read_text())
    EP, PUB = mine["episodes"], pub["episodes"]
    dec_pub, dec_mine = pub["summary"]["decisions"], mine["summary"]["decisions"]
    rows = []
    for j, i in enumerate(dump["env"].tolist()):
        e, ep = EP[i], PUB[i]
        assert e["instruction"] == ep["instruction"] and e["target"] == ep["target"] and e["pos"] == ep["pos"], (tag, i)
        img = dump["high"][j]
        H, W = img.shape[:2]
        depth = dump["depth"][j].astype(float)
        hues, cls = parse(e["instruction"])
        m = hue_mask(img, hues[0])
        ncomp, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        order = [k for k in np.argsort(-stats[1:, 4]) + 1]
        qual = []  # same filter and order as vision.patches
        for k in order:
            x, y, w, b, n = stats[k]
            if n < 40:
                break
            if w < 5 or b < 5:
                continue
            qual.append(k)
        cands = qual[:2]
        objs = {}
        for slot in (0, 1):
            o = [x for x in e["objects"] if x["slot"] == slot][0]
            a = analyse_object(o, dump["obj_pos"][j][slot], dump["obj_quat"][j][slot], dump["cam_pos"][j],
                               dump["cam_quat_ros"][j], dump["K"][j], depth, W, H)
            a["colour_px"] = int((m & a["sil"]).sum())
            ov = np.bincount(labels[a["sil"] > 0], minlength=ncomp)
            ov[0] = 0
            k = int(ov.argmax()) if ov.max() > 0 else 0
            a["comp"] = k
            a["comp_n"] = int(stats[k, 4]) if k else 0
            a["comp_pass"] = k in qual
            a["candidate"] = k in cands
            if k:  # projection self-check: projected centre vs the blob it is assigned to, and depth there
                ys, xs = np.nonzero(labels == k)
                a["check_px"] = float(np.hypot(xs.mean() - a["centre_uv"][0], ys.mean() - a["centre_uv"][1]))
                cu, cv = int(round(a["centre_uv"][0])), int(round(a["centre_uv"][1]))
                if 0 <= cu < W and 0 <= cv < H and labels[cv, cu] == k:
                    zc = ((dump["obj_pos"][j][slot] - dump["cam_pos"][j]) @ qmat(dump["cam_quat_ros"][j]))[2]
                    a["check_depth"] = float(depth[cv, cu] - zc)
            objs[slot] = a
        merged = objs[0]["comp"] and objs[0]["comp"] == objs[1]["comp"]
        # who hides the hidden points: the other object's silhouette, or something else (nearer: robot / arm)
        for slot in (0, 1):
            other = objs[1 - slot]["sil"]
            hu = objs[slot]["hidden_uv"]
            if len(hu):
                by_obj = other[hu[:, 1], hu[:, 0]].mean()
                objs[slot]["occluder"] = "object" if by_obj > 0.5 else "robot/other"
            else:
                objs[slot]["occluder"] = None
        cause = {}
        for slot in (0, 1):
            a = objs[slot]
            if a["candidate"] and not merged:
                cause[slot] = "candidate"
            elif merged and a["candidate"]:
                cause[slot] = "merged with other object"
            elif a["in_view"] < 0.05:
                cause[slot] = "outside the image"
            elif a["unocc"] < 0.3:
                cause[slot] = f"hidden by {a['occluder']}"
            elif a["in_view"] < 0.6:
                cause[slot] = "cut by image edge (blob too small)"
            elif a["colour_px"] < 40:
                cause[slot] = "visible but colour mask too small"
            else:
                cause[slot] = "visible blob rejected by filter"
        n_dec = len(dec_pub[i]["scores"]) if dec_pub[i] else 0
        tgt = e["target"]
        rows.append(dict(tag=tag, env=i, seed=pub["summary"].get("seed"), n_cand=len(cands), n_dec_pub=n_dec,
                         same_decision=(dec_pub[i] or {}).get("index") == (dec_mine[i] or {}).get("index") and
                         (dec_pub[i] or {}).get("frame") == (dec_mine[i] or {}).get("frame"),
                         frame=int(dump["frame"][j]), locked=bool(dump["locked"][j]), merged=bool(merged),
                         target=tgt, instruction=e["instruction"], pos=e["pos"],
                         success=bool(ep["success"]), wrong=ep["first_lifted"] not in (-1, tgt),
                         obj={s: dict(kind=[x for x in e["objects"] if x["slot"] == s][0]["kind"],
                                      y=e["pos"][f"o{s}"][1], x=e["pos"][f"o{s}"][0],
                                      in_view=round(objs[s]["in_view"], 3), unocc=round(objs[s]["unocc"], 3),
                                      occluder=objs[s]["occluder"], colour_px=objs[s]["colour_px"],
                                      comp_n=objs[s]["comp_n"], candidate=objs[s]["candidate"], cause=cause[s],
                                      dist=round(objs[s]["dist"], 3), check_px=objs[s].get("check_px"),
                                      check_depth=objs[s].get("check_depth"), uv=[round(float(c), 1) for c in objs[s]["centre_uv"]])
                              for s in (0, 1)},
                         _img=img, _objs=objs, _labels=labels, _cands=cands, _stats=stats))
    return rows


def sheet(rows, path, title):
    tiles = []
    for r in rows[:16]:
        im = r["_img"].copy()
        for s, col in ((0, (0, 255, 0)), (1, (255, 60, 60))):
            hull = np.round(r["_objs"][s]["hull"]).astype(np.int32)
            cv2.polylines(im, [hull], True, col if s == r["target"] else (255, 120, 0), 1)
        for k in r["_cands"]:
            x, y, w, b, _ = r["_stats"][k]
            cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + b)), (255, 255, 0), 1)
        txt = f"e{r['env']} {r['instruction'][8:40]}"
        cv2.putText(im, txt, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        c = " | ".join(f"o{s}:{r['obj'][s]['kind'][:3]} {r['obj'][s]['cause'][:22]}" for s in (0, 1))
        cv2.putText(im, c, (3, im.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[k:k + 4], 1) for k in range(0, len(tiles), 4)], 0)
    cv2.putText(grid, title, (5, grid.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def main():
    groups = {"size (Step 23, noise, matched size)": [f"size_learned_{s}" for s in range(10200, 10204)],
              "pilot (Step 22, clean)": [f"learned_{s}" for s in (9700, 9701)]}
    out, summary = [], {}
    for g, tags in groups.items():
        rows = [r for t in tags if (R / f"{t}_dump.npz").exists() for r in run(t)]
        if not rows:
            continue
        n = len(rows)
        lines = [f"## {g}: {n} episodes from {len(set(r['tag'] for r in rows))} runs"]
        agree = sum(r["n_cand"] == r["n_dec_pub"] for r in rows)
        same = sum(r["same_decision"] for r in rows)
        lines.append(f"reproduction: candidate count equals the published run in {agree}/{n}; "
                     f"same chosen index and frame in {same}/{n}")
        for k in (0, 1, 2):
            sub = [r for r in rows if r["n_cand"] == k]
            if sub:
                lines.append(f"{k} candidates: {len(sub)} episodes, kept {sum(r['success'] for r in sub)}, "
                             f"wrong first lift {sum(r['wrong'] for r in sub)}")
        cpx = np.array([r["obj"][s]["check_px"] for r in rows for s in (0, 1)
                        if r["obj"][s]["candidate"] and r["obj"][s]["check_px"] is not None])
        cdz = np.array([r["obj"][s]["check_depth"] for r in rows for s in (0, 1) if r["obj"][s]["check_depth"] is not None])
        lines.append(f"projection self-check on detected objects: blob centroid vs projected centre median "
                     f"{np.median(cpx):.1f} px, 95% {np.percentile(cpx, 95):.1f} px (n={len(cpx)}); rendered minus "
                     f"projected centre depth median {100*np.median(cdz):.1f} cm (n={len(cdz)}; front surface is nearer)")
        missed = [(r, s) for r in rows for s in (0, 1) if r["obj"][s]["cause"] != "candidate"]
        lines.append(f"objects not obtained as a separate candidate: {len(missed)}")
        cc = Counter(r["obj"][s]["cause"] for r, s in missed)
        for c, k in cc.most_common():
            lines.append(f"  {c}: {k}")
        side = Counter(("y<0 (robot's right)" if r["obj"][s]["y"] < 0 else "y>0 (left)") for r, s in missed)
        lines.append(f"  side of missed objects: {dict(side)}")
        # where is the right-hand object visible?
        right = [(r, s) for r in rows for s in (0, 1) if r["obj"][s]["y"] < 0]
        xs = np.array([r["obj"][s]["x"] for r, s in right]); seen = np.array([r["obj"][s]["cause"] == "candidate" for r, s in right])
        iv = np.array([r["obj"][s]["in_view"] for r, s in right])
        for lo, hi in ((.31, .345), (.345, .38), (.38, .41), (.41, .44)):
            msk = (xs >= lo) & (xs < hi + 1e-9)
            if msk.any():
                lines.append(f"  right-hand object at x {lo:.2f}-{hi:.2f} m: candidate {int(seen[msk].sum())}/{int(msk.sum())}, "
                             f"mean in-view fraction {iv[msk].mean():.2f}")
        left = [(r, s) for r in rows for s in (0, 1) if r["obj"][s]["y"] > 0]
        lines.append(f"  left-hand object: candidate {sum(r['obj'][s]['cause']=='candidate' for r,s in left)}/{len(left)}, "
                     f"mean in-view {np.mean([r['obj'][s]['in_view'] for r,s in left]):.2f}")
        # how the outcome depends on whether the target or the distractor was missed
        one = [r for r in rows if r["n_cand"] == 1]
        if one:
            tm = [r for r in one if r["obj"][r["target"]]["cause"] != "candidate"]
            dm = [r for r in one if r["obj"][r["target"]]["cause"] == "candidate"]
            lines.append(f"  single-candidate episodes: target missed {len(tm)} (kept {sum(r['success'] for r in tm)}, "
                         f"wrong lift {sum(r['wrong'] for r in tm)}); distractor missed {len(dm)} "
                         f"(kept {sum(r['success'] for r in dm)}, wrong lift {sum(r['wrong'] for r in dm)})")
        print("\n".join(lines) + "\n")
        out += lines + [""]
        key = g.split()[0]
        sheet([r for r in rows if r["n_cand"] == 1], R / f"sheet_{key}_one_candidate.png", f"{g}: single-candidate")
        sheet([r for r in rows if r["n_cand"] == 2], R / f"sheet_{key}_two_candidates.png", f"{g}: two candidates")
        summary[g] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    (R / "visibility_report.md").write_text("\n".join(out))
    (R / "visibility_rows.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
