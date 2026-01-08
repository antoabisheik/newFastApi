#!/usr/bin/env python3
"""
Right-lower-arm SMPL → utilization → CSV (+ optional overlays/OBJs)

Utilization:
    pct_i = 100 * MI_sum_i / sum_j(MI_sum_j)
where MI_sum_i is cumulative 3D motion for vertex i across the run (per split).

Output CSV (wide, per your spec):
    frame_number, smpl_v<ID1>, smpl_v<ID2>, ..., label
Each smpl_v<ID> cell is a string tuple "(x, y, z)".

Optional outputs:
    <out>/obj_arm/{idx}_{split}_arm_only.obj
    <out>/obj_util/{idx}_{split}_arm_utilized.obj
    <out>/{idx}_{split}_overlay_lowerArm_util.png

Examples
--------
Auto-discover lower-arm ids:
python main_right_lower_arm.py \
  --base "/path/to/demo_images" \
  --seg_json "/path/to/smpl_vert_segmentation.json" \
  --util_thresh_pct 0.4 \
  --out "./output_lower_arm_csv"

If discovery fails, list candidate keys and choose one:
python main_right_lower_arm.py --seg_json "/path/to/smpl_vert_segmentation.json" --list_keys

Then run with explicit key (whatever the lister prints):
python main_right_lower_arm.py \
  --base "/path/to/demo_images" \
  --seg_json "/path/to/smpl_vert_segmentation.json" \
  --seg_key "parts/rightForeArm/verts" \
  --util_thresh_pct 0.4 \
  --out "./output_lower_arm_csv" --save_obj
"""
import os, re, json, ast, argparse, time, subprocess, shutil
from datetime import datetime
import numpy as np
import pandas as pd
import cv2
from PIL import Image

# Optional neighbor inflation (for thicker overlays only)
try:
    from scipy.spatial import cKDTree as KDTree
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# Your SMPL estimator
from mesh_estimator import HumanMeshEstimator

# --------------------------- Helpers ---------------------------
def ensure_dir(p): os.makedirs(p, exist_ok=True)

ACCEPT_VERTEX_KEYS = ("verts", "indices", "vertex_ids", "ids", "v_idxs", "vids")
TOK_RIGHT = {"right", "r", "rt"}
TOK_ARM   = {"arm", "forearm"}
TOK_LOWER = {"lower", "forearm", "elbow"}

def _lower_tokens(s: str):
    s = s.replace("-", "_")
    return set(re.findall(r"[a-zA-Z]+", s.lower()))

def _as_int_list_any(raw):
    ids = set()
    if raw is None: return []
    if isinstance(raw, dict):
        it = list(raw.keys())
    elif isinstance(raw, (list, tuple, set)):
        it = list(raw)
    else:
        try:
            maybe = ast.literal_eval(str(raw))
            if isinstance(maybe, (list, tuple, set, dict)):
                return _as_int_list_any(maybe)
        except Exception:
            pass
        it = re.findall(r"\d+", str(raw))
    for x in it:
        if isinstance(x, (int, np.integer)):
            ids.add(int(x))
        else:
            m = re.search(r"\d+", str(x))
            if m: ids.add(int(m.group(0)))
    return sorted(ids)

def _walk_json(d, path=""):
    yield path, d
    if isinstance(d, dict):
        for k, v in d.items():
            sub = f"{path}/{k}" if path else k
            yield from _walk_json(v, sub)
    elif isinstance(d, list):
        if len(d) < 200 and d and isinstance(d[0], (dict, list)):
            for i, v in enumerate(d):
                sub = f"{path}[{i}]"
                yield from _walk_json(v, sub)

def _looks_like_vertex_list(v):
    return isinstance(v, list) and v and all(isinstance(x, (int, np.integer)) for x in v) and (20 <= len(v) <= 6890)

def _looks_like_label_array(v):
    return isinstance(v, list) and len(v) >= 6000 and all(isinstance(x, (int, np.integer)) for x in v)

def _score_path_for_right_lower_arm(path):
    toks = _lower_tokens(path)
    score = 0
    if toks & TOK_ARM:   score += 2
    if toks & TOK_RIGHT: score += 3
    if toks & TOK_LOWER: score += 3
    # demote upper/hand/shoulder
    if "upper" in toks or "shoulder" in toks or "hand" in toks or "wrist" in toks:
        score -= 5
    if "left" in toks or toks == {"l"}: score -= 5
    return score

def list_candidate_paths(seg):
    cands = []
    for path, val in _walk_json(seg):
        if isinstance(val, dict) and any(k in val for k in ACCEPT_VERTEX_KEYS):
            k = next(k for k in ACCEPT_VERTEX_KEYS if k in val)
            arr = val[k]
            if _looks_like_vertex_list(arr):
                cands.append((path + f"[/{k}]", arr))
        elif _looks_like_vertex_list(val):
            cands.append((path, val))
        elif _looks_like_label_array(val):
            cands.append((path, {"label_array": True, "data": val}))
    return cands

def discover_right_lower_arm_ids(seg, explicit_key=None):
    # 0) explicit
    if explicit_key:
        node = seg
        for p in explicit_key.split("/"):
            if p == "": continue
            if isinstance(node, dict) and p in node:
                node = node[p]
            else:
                raise ValueError(f"--seg_key path not found: {explicit_key}")
        if isinstance(node, dict) and any(k in node for k in ACCEPT_VERTEX_KEYS):
            k = next(k for k in ACCEPT_VERTEX_KEYS if k in node)
            ids = _as_int_list_any(node[k])
            return sorted(set(ids)), f"explicit:{explicit_key}[{k}]"
        ids = _as_int_list_any(node)
        if ids: return sorted(set(ids)), f"explicit:{explicit_key}"
        raise ValueError(f"--seg_key points to a node without vertex ids: {explicit_key}")

    # A) common exact-key synonyms (top-level or nested dicts)
    synonyms = [
        "rightForeArm", "right_forearm", "right-forearm",
        "rightLowerArm", "right_lower_arm", "right-lower-arm",
        "forearm_right", "fore_arm_right", "r_forearm",
    ]
    stack = [(None, seg)]
    # BFS over dicts; try to match any synonym
    while stack:
        path, node = stack.pop(0)
        if isinstance(node, dict):
            # direct hit: node contains a vertex list under one of ACCEPT_VERTEX_KEYS
            for key in synonyms:
                if key in node:
                    candidate = node[key]
                    if isinstance(candidate, dict) and any(k in candidate for k in ACCEPT_VERTEX_KEYS):
                        k = next(k for k in ACCEPT_VERTEX_KEYS if k in candidate)
                        idxs = _as_int_list_any(candidate[k])
                        if idxs:
                            kp = f"{(path + '/' if path else '')}{key}[/{k}]"
                            return sorted(set(idxs)), f"synonym:{kp}"
                    else:
                        idxs = _as_int_list_any(candidate)
                        if idxs:
                            kp = f"{(path + '/' if path else '')}{key}"
                            return sorted(set(idxs)), f"synonym:{kp}"
            # enqueue children
            for k, v in node.items():
                new_path = f"{path}/{k}" if path else k
                if isinstance(v, (dict, list)):
                    stack.append((new_path, v))
        elif isinstance(node, list):
            # check small lists of dicts
            if len(node) < 200:
                for i, v in enumerate(node):
                    new_path = f"{path}[{i}]" if path else f"[{i}]"
                    if isinstance(v, (dict, list)):
                        stack.append((new_path, v))

    # B) original candidate gathering
    cands = list_candidate_paths(seg)

    # label array + map search
    for p, obj in cands:
        if isinstance(obj, dict) and obj.get("label_array"):
            labels = obj["data"]
            for q, val in _walk_json(seg):
                if not isinstance(val, dict): continue
                items = list(val.items())
                cnt = sum(1 for k, vv in items if isinstance(k, str) and isinstance(vv, (int, np.integer)))
                if cnt < 3: continue
                for name, class_id in items:
                    toks = _lower_tokens(name)
                    if ("right" in toks) and ("lower" in toks or "forearm" in toks) and ("arm" in toks or "forearm" in toks):
                        target_id = int(class_id)
                        idxs = [i for i, lab in enumerate(labels) if lab == target_id]
                        if len(idxs) >= 20:
                            return sorted(set(idxs)), f"label_array:{p} with map {q} key '{name}'=={target_id}"

    # heuristic scoring
    scored = []
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            sc = _score_path_for_right_lower_arm(p)
            if sc >= 4:
                scored.append((sc, p, v))
    if scored:
        scored.sort(reverse=True)
        sc, p, v = scored[0]
        return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"

    # loose fallback
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            toks = _lower_tokens(p)
            if ("right" in toks) and ("forearm" in toks or ("lower" in toks and "arm" in toks)):
                return sorted(set(_as_int_list_any(v))), f"loose:{p}"

    raise ValueError("Could not auto-discover right lower arm ids in the segmentation JSON.")

def inflate_vertex_set(vertices_xyz: np.ndarray, seed_ids: list[int], radius_m: float):
    if not _HAS_SCIPY or radius_m <= 0:
        return sorted(set(seed_ids))
    tree = KDTree(vertices_xyz)
    mask = np.zeros((vertices_xyz.shape[0],), dtype=bool)
    mask[seed_ids] = True
    for sid in seed_ids:
        idxs = tree.query_ball_point(vertices_xyz[sid], r=radius_m)
        mask[idxs] = True
    return np.flatnonzero(mask).tolist()

def project_vertices_perspective(vertices, cam_trans, cam_int):
    verts_cam = vertices + cam_trans.reshape(1, 3)
    z = np.clip(verts_cam[:, 2:3], 1e-6, None)
    verts_2d = (verts_cam @ cam_int.T)[:, :2] / z
    return verts_2d

def list_images_with_labels(base_dir):
    valid = (".png", ".jpg", ".jpeg")
    out = []
    correct = os.path.join(base_dir, "Correct")
    incorrect = os.path.join(base_dir, "Incorrect")
    if os.path.isdir(correct) or os.path.isdir(incorrect):
        if os.path.isdir(correct):
            for f in sorted(os.listdir(correct)):
                if f.lower().endswith(valid):
                    out.append((os.path.join(correct, f), 1, "correct", f))
        if os.path.isdir(incorrect):
            for f in sorted(os.listdir(incorrect)):
                if f.lower().endswith(valid):
                    out.append((os.path.join(incorrect, f), 0, "incorrect", f))
    else:
        for f in sorted(os.listdir(base_dir)):
            if f.lower().endswith(valid):
                out.append((os.path.join(base_dir, f), 0, "base", f))
    return out

# ---------- GPU stats (best-effort) ----------
def torch_peak_mem_mb(device):
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_reserved(device) / (1024**2))
    except Exception:
        pass
    return None

def nvidia_smi_snapshot():
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        q = "--query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits"
        out = subprocess.check_output(["nvidia-smi"] + q.split(), stderr=subprocess.DEVNULL, text=True).strip()
        name, mem_used, mem_total, util = [t.strip() for t in out.splitlines()[0].split(",")]
        return {"name": name, "mem_used_MB": int(mem_used), "mem_total_MB": int(mem_total), "util_pct": int(util)}
    except Exception:
        return None

# --------------------------- Main ---------------------------
def main():
    import torch

    ap = argparse.ArgumentParser(
        description="Right-lower-arm: compute utilization, export CSV (frame_number, utilized tuples..., label), optional overlays/OBJs."
    )
    ap.add_argument("--base", required=True, help="Folder of frames (or Correct/Incorrect subfolders).")
    ap.add_argument("--out", default="./output_lower_arm_csv", help="Output folder.")

    # segmentation
    ap.add_argument("--seg_json", help="Path to smpl_vert_segmentation.json.")
    ap.add_argument("--seg", dest="seg_json_alias", help="Alias for --seg_json.")
    ap.add_argument("--seg_key", default=None, help="Explicit path/key to right-lower-arm list (e.g. 'parts/rightForeArm/verts').")
    ap.add_argument("--list_keys", action="store_true", help="Only list candidate JSON paths (right-lower-arm-ish) and exit.")
    ap.add_argument("--arm_ids", type=str, default=None, help="Manual ids: '12,34' or a file path with one id per line.")

    # viz
    ap.add_argument("--inflate_mm", type=float, default=0.0, help="Inflate set for overlay thickness (mm).")
    ap.add_argument("--green_radius", type=int, default=1, help="Dot radius for all verts.")
    ap.add_argument("--red_radius", type=int, default=4, help="Dot radius for lower arm verts.")
    ap.add_argument("--util_radius", type=int, default=6, help="Dot radius for utilized verts.")

    # utilization threshold (percent)
    ap.add_argument("--util_thresh_pct", type=float, default=0.4, help="Utilization >= this percentage are kept.")

    # outputs
    ap.add_argument("--save_obj", action="store_true", help="Write per-frame OBJs for arm-only & utilized-only.")
    ap.add_argument("--save_overlay", action="store_true", help="Write overlay PNGs.")
    args = ap.parse_args()

    seg_json_path = args.seg_json or args.seg_json_alias
    if not seg_json_path:
        raise SystemExit("Please supply --seg_json <path> (or --seg <path>).")

    # timing & gpu
    start_dt = datetime.now()
    t0 = time.time()
    gpu0 = nvidia_smi_snapshot()

    # outputs
    ensure_dir(args.out)
    if args.save_obj:
        ensure_dir(os.path.join(args.out, "obj_arm"))
        ensure_dir(os.path.join(args.out, "obj_util"))

    csv_out_path = os.path.join(args.out, "right_lower_arm_utilized_tuples.csv")

    # load seg
    with open(seg_json_path, "r") as f:
        seg = json.load(f)

    # list-keys mode
    if args.list_keys:
        print("=== Candidate arrays that look like RIGHT-LOWER-ARM / FOREARM ===")
        for p, v in list_candidate_paths(seg):
            arr_len = (len(v["data"]) if isinstance(v, dict) and v.get("label_array") else len(v))
            s = p.lower()
            if ("right" in s) and ("forearm" in s or "lower" in s):
                tag = "[label_array]" if isinstance(v, dict) and v.get("label_array") else "[verts]"
                print(f"{tag} {p} (len={arr_len})")
        print("\nPass one of those with --seg_key '<path>'")
        return

    # resolve lower-arm ids
    manual_ids = None
    if args.arm_ids:
        txt = open(args.arm_ids).read() if os.path.isfile(args.arm_ids) else args.arm_ids
        manual_ids = sorted(set(int(x) for x in re.findall(r"\d+", txt)))
    if manual_ids:
        lower_ids, how = manual_ids, "manual:--arm_ids"
    else:
        lower_ids, how = discover_right_lower_arm_ids(seg, explicit_key=args.seg_key)
    print(f"[SEG] Right-lower-arm vertices: {len(lower_ids)} via {how}")

    # estimator
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.model.to(device)

    # frames
    frames = list_images_with_labels(args.base)
    if not frames:
        raise SystemExit(f"No images found under: {args.base}")
    print(f"[INFO] Frames: {len(frames)}")

    # PASS 1: accumulate MI_sum
    frame_store = []
    prev_verts_by_split = {"correct": None, "incorrect": None, "base": None}
    MI_sum = {vid: 0.0 for vid in lower_ids}

    for idx, (img_path, label, split, fname) in enumerate(frames):
        print(f"\n[Pass1: {idx}] {split}/{fname} (label={label})")
        result = estimator.run_single_image(img_path)
        if result is None:
            print("  → No person; storing empty frame.")
            frame_store.append({"idx": idx, "label": label, "split": split, "fname": fname, "verts": None})
            continue

        verts = result["vertices"][0].detach().cpu().numpy()
        cam_trans = result["cam_trans"][0].detach().cpu().numpy()
        cam_int = result["cam_int"]
        rendered = np.array(result["rendered_img"])
        if rendered.ndim == 4: rendered = rendered.squeeze(0)
        rendered = np.clip(rendered, 0, 255).astype(np.uint8)

        frame_store.append({
            "idx": idx, "label": label, "split": split, "fname": fname,
            "verts": verts, "cam_trans": cam_trans, "cam_int": cam_int, "rendered": rendered
        })

        prev = prev_verts_by_split.get(split)
        if prev is not None:
            diffs = verts[lower_ids] - prev[lower_ids]
            d = np.linalg.norm(diffs, axis=1)
            for vid, delta in zip(lower_ids, d):
                MI_sum[vid] += float(delta)
        prev_verts_by_split[split] = verts

    # utilization
    total = sum(MI_sum.values())
    if total <= 0:
        print("[WARN] total MI_sum == 0; no motion detected; all pct = 0.")
        util_pct = {vid: 0.0 for vid in lower_ids}
    else:
        util_pct = {vid: 100.0 * MI_sum[vid] / total for vid in lower_ids}

    thr = float(args.util_thresh_pct)
    util_set = sorted([vid for vid in lower_ids if util_pct[vid] >= thr])
    print(f"\n[UTIL] thresh={thr:.3f}% → utilized {len(util_set)}/{len(lower_ids)} vertices")

    # PASS 2: CSV (frame_number, utilized tuple cols..., label) + optional overlays/objs
    # CSV columns: frame_number, smpl_v<id1>, smpl_v<id2>, ..., label
    cols = ["frame_number"] + [f"smpl_v{vid}" for vid in util_set] + ["label"]
    csv_rows = []

    if args.save_obj:
        obj_arm_dir = os.path.join(args.out, "obj_arm")
        obj_util_dir = os.path.join(args.out, "obj_util")

    GREEN  = (0, 255, 0)
    RED    = (0,   0, 255)
    YELLOW = (0, 255, 255)

    def inflate_for_overlay(verts, ids):
        if args.inflate_mm > 0 and verts is not None:
            return inflate_vertex_set(verts, ids, radius_m=args.inflate_mm/1000.0)
        return ids

    for fr in frame_store:
        idx, label, split, verts = fr["idx"], fr["label"], fr["split"], fr.get("verts")
        print(f"[Pass2: {idx}] {split}  (label={label})")

        row = {"frame_number": idx, "label": label}
        # Fill tuple columns
        if verts is None:
            for vid in util_set:
                row[f"smpl_v{vid}"] = "(0.0, 0.0, 0.0)"
        else:
            for vid in util_set:
                x, y, z = verts[vid]
                row[f"smpl_v{vid}"] = f"({x:.7f}, {y:.7f}, {z:.7f})"
        # reorder keys to desired order
        csv_rows.append([row[c] for c in cols])

        if verts is None:
            continue

        # OBJs
        if args.save_obj:
            # arm-only points
            arm_obj_path = os.path.join(args.out, "obj_arm", f"{idx:04d}_{split}_arm_only.obj")
            with open(arm_obj_path, "w") as f:
                f.write("# right lower arm vertices only (points)\n")
                for vid in lower_ids:
                    x, y, z = verts[vid]
                    f.write(f"v {x} {y} {z}\n")
            # utilized-only points
            util_obj_path = os.path.join(args.out, "obj_util", f"{idx:04d}_{split}_arm_utilized.obj")
            with open(util_obj_path, "w") as f:
                f.write("# utilized right lower arm vertices only (points)\n")
                for vid in util_set:
                    x, y, z = verts[vid]
                    f.write(f"v {x} {y} {z}\n")

        # overlays
        if args.save_overlay:
            cam_trans = fr["cam_trans"]; cam_int = fr["cam_int"]; img = fr["rendered"]
            H, W = img.shape[:2]
            pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)

            # all verts (green)
            for xy in pts2d:
                x2, y2 = int(xy[0]), int(xy[1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), args.green_radius, GREEN, -1)

            # lower arm (red)
            arm_for_overlay = inflate_for_overlay(verts, lower_ids)
            for vid in arm_for_overlay:
                if 0 <= vid < len(pts2d):
                    x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                    if 0 <= x2 < W and 0 <= y2 < H:
                        cv2.circle(img, (x2, y2), args.red_radius, RED, -1)

            # utilized (yellow)
            for vid in util_set:
                x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), args.util_radius, YELLOW, -1)

            # legend
            box_w, box_h = 320, 114
            overlay_img = img.copy()
            cv2.rectangle(overlay_img, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
            img = cv2.addWeighted(overlay_img, 0.35, img, 0.65, 0)

            def legend_dot(x, y, color, r=6):
                cv2.circle(img, (x, y), r, color, -1)

            base_y = 26
            legend_dot(26, base_y, GREEN);  cv2.putText(img, "All SMPL vertices", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            legend_dot(26, base_y, RED);    cv2.putText(img, "Right lower arm", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            legend_dot(26, base_y, YELLOW); cv2.putText(img, f"Utilized pct≥{thr:.3f}% (|S|={len(util_set)})", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            cv2.putText(img, "pct_i = 100 * MI_sum_i / sum_j MI_sum_j", (18, base_y+7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1, cv2.LINE_AA)

            overlay_path = os.path.join(args.out, f"{idx:04d}_{split}_overlay_lowerArm_util.png")
            Image.fromarray(img).save(overlay_path)

    # write CSV
    df = pd.DataFrame(csv_rows, columns=cols)
    df.to_csv(csv_out_path, index=False)
    print(f"\n[CSV] saved → {csv_out_path}  shape={df.shape}")

    # timing & gpu
    elapsed = time.time() - t0
    end_dt = datetime.now()
    peak_mb = torch_peak_mem_mb(device)
    gpu1 = nvidia_smi_snapshot()
    print("\n==================== RUN SUMMARY ====================")
    print(f"Started : {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Finished: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Elapsed : {elapsed:.2f}s")
    if peak_mb is not None:
        print(f"PyTorch peak CUDA memory (max_reserved): {peak_mb} MB")
    if gpu0:
        print(f"GPU@start: {gpu0['name']} | {gpu0['mem_used_MB']}/{gpu0['mem_total_MB']} MB | util {gpu0['util_pct']}%")
    if gpu1:
        print(f"GPU@end  : {gpu1['name']} | {gpu1['mem_used_MB']}/{gpu1['mem_total_MB']} MB | util {gpu1['util_pct']}%")
    print(f"Lower-arm vertex count: {len(lower_ids)} | Utilized (pct≥{thr:.3f}%): {len(util_set)}")
    print("====================================================")
    print("Done.")

if __name__ == "__main__":
    main()
