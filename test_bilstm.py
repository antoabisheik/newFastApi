

#######################################right  upperr arm ###########################################################3


#!/usr/bin/env python3
"""
Bicep-curl: SMPL → Right-Upper-Arm Utilized-Only CSV (+ overlays + OBJs)

Modes
-----
- train: expects base/Correct and/or base/Incorrect; CSV includes 'label'
- test : expects flat folder of frames; CSV omits 'label'

Utilization:
    pct_i = 100 * MI_sum_i / sum_j(MI_sum_j)
Utilized set S (GLOBAL across the run):
    S = { i in right-upper-arm | pct_i >= --util_thresh_pct }    # '>=' in PERCENT

CSV (training-ready/test-ready):
  train: <out>/utilized_only_wide.csv
         Columns: frame_number, v<ID1>, v<ID2>, ..., v<IDK>, label
  test : <out>/utilized_only_wide.csv
         Columns: frame_number, v<ID1>, v<ID2>, ..., v<IDK>

Per-frame outputs:
    <out>/obj_arm/{idx:04d}_{split}_arm_only.obj
    <out>/obj_util/{idx:04d}_{split}_arm_utilized.obj
    <out>/{idx:04d}_{split}_overlay_rightArm_util.png

Aux:
    <out>/utilized_ids.txt
    <out>/utilized_pct.json
"""
import os, re, json, ast, argparse, time, subprocess, shutil
from datetime import datetime
import numpy as np
import pandas as pd
import cv2
from PIL import Image

try:
    from scipy.spatial import cKDTree as KDTree
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

from mesh_estimator import HumanMeshEstimator

# --------------------------- Helpers ---------------------------
def ensure_dir(p): os.makedirs(p, exist_ok=True)

ACCEPT_VERTEX_KEYS = ("verts", "indices", "vertex_ids", "ids", "v_idxs", "vids")
TOK_RIGHT = {"right", "r", "rt"}
TOK_UPPER = {"upper", "up", "bicep", "shoulder"}
TOK_ARM   = {"arm"}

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

def _score_path_for_right_upper_arm(path):
    toks = _lower_tokens(path)
    score = 0
    if toks & TOK_ARM:   score += 2
    if toks & TOK_RIGHT: score += 3
    if toks & TOK_UPPER: score += 3
    if "lower" in toks or "forearm" in toks or "hand" in toks or "wrist" in toks: score -= 5
    if "left" in toks or "l" in toks: score -= 5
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

def discover_right_upper_arm_ids(seg, explicit_key=None):
    if explicit_key:
        node = seg
        for p in explicit_key.split("/"):
            if not p: continue
            if isinstance(node, dict) and p in node:
                node = node[p]
            else:
                raise ValueError(f"--seg_key path not found: {explicit_key}")
        if isinstance(node, dict) and any(k in node for k in ACCEPT_VERTEX_KEYS):
            k = next(k for k in ACCEPT_VERTEX_KEYS if k in node)
            ids = _as_int_list_any(node[k])
            return sorted(set(ids)), f"explicit:{explicit_key}[{k}]"
        ids = _as_int_list_any(node)
        if ids:
            return sorted(set(ids)), f"explicit:{explicit_key}"
        raise ValueError(f"--seg_key points to a node without vertex ids: {explicit_key}")

    cands = list_candidate_paths(seg)

    # label array + mapping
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
                    if ("arm" in toks) and ("right" in toks) and ("upper" in toks):
                        target_id = int(class_id)
                        idxs = [i for i, lab in enumerate(labels) if lab == target_id]
                        if len(idxs) >= 20:
                            return sorted(set(idxs)), f"label_array:{p} with map {q} key '{name}'=={target_id}"

    # heuristic
    scored = []
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            sc = _score_path_for_right_upper_arm(p)
            if sc >= 4:
                scored.append((sc, p, v))
    if scored:
        scored.sort(reverse=True)
        sc, p, v = scored[0]
        return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"

    # loose 'right' & 'arm'
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            toks = _lower_tokens(p)
            if ("arm" in toks) and ("right" in toks):
                return sorted(set(_as_int_list_any(v))), f"loose:{p}"

    raise ValueError("Could not auto-discover right upper arm ids in the segmentation JSON.")

def inflate_vertex_set(vertices_xyz: np.ndarray, seed_ids: list[int], radius: float):
    if not _HAS_SCIPY or radius <= 0:
        return sorted(set(seed_ids))
    tree = KDTree(vertices_xyz)
    mask = np.zeros((vertices_xyz.shape[0],), dtype=bool)
    mask[seed_ids] = True
    for sid in seed_ids:
        idxs = tree.query_ball_point(vertices_xyz[sid], r=radius)
        mask[idxs] = True
    return np.flatnonzero(mask).tolist()

def project_vertices_perspective(vertices, cam_trans, cam_int):
    verts_cam = vertices + cam_trans.reshape(1, 3)
    z = np.clip(verts_cam[:, 2:3], 1e-6, None)
    verts_2d = (verts_cam @ cam_int.T)[:, :2] / z
    return verts_2d

def list_images_train(base_dir):
    """Correct/Incorrect split; returns list of (path, label, split, fname)"""
    valid = (".png", ".jpg", ".jpeg")
    out = []
    correct = os.path.join(base_dir, "Correct")
    incorrect = os.path.join(base_dir, "Incorrect")
    if os.path.isdir(correct):
        for f in sorted(os.listdir(correct)):
            if f.lower().endswith(valid):
                out.append((os.path.join(correct, f), 1, "correct", f))
    if os.path.isdir(incorrect):
        for f in sorted(os.listdir(incorrect)):
            if f.lower().endswith(valid):
                out.append((os.path.join(incorrect, f), 0, "incorrect", f))
    return out

def list_images_test(base_dir):
    """Flat folder; returns list of (path, label(None), split='test', fname)"""
    valid = (".png", ".jpg", ".jpeg")
    out = []
    for f in sorted(os.listdir(base_dir)):
        if f.lower().endswith(valid):
            out.append((os.path.join(base_dir, f), None, "test", f))
    return out

# -------------- GPU stats (best-effort) --------------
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
        line = out.splitlines()[0]
        name, mem_used, mem_total, util = [t.strip() for t in line.split(",")]
        return {"name": name, "mem_used_MB": int(mem_used), "mem_total_MB": int(mem_total), "util_pct": int(util)}
    except Exception:
        return None

# --------------------------- Main ---------------------------
def main():
    import torch  # local import

    ap = argparse.ArgumentParser(
        description="SMPL → right upper arm utilized-only CSV + overlays + OBJs (train/test modes)."
    )
    ap.add_argument("--base", required=True, help="Folder of frames. For train: expects Correct/ and/or Incorrect/. For test: flat folder.")
    ap.add_argument("--out", required=True, help="Output folder.")
    ap.add_argument("--mode", choices=["train", "test"], default="train", help="Train = write 'label' column; Test = no label column.")

    # segmentation
    ap.add_argument("--seg_json", help="Path to smpl_vert_segmentation.json.")
    ap.add_argument("--seg", dest="seg_json_alias", help="Alias for --seg_json.")
    ap.add_argument("--seg_key", default=None, help="Explicit key/path to right arm list (e.g., 'rightArm' or 'parts/rightUpperArm/verts').")
    ap.add_argument("--arm_ids", type=str, default=None, help="Manual vertex IDs (comma/space) or a file with IDs (one per line).")
    ap.add_argument("--list_keys", action="store_true", help="Only list candidate JSON paths and exit.")

    # viz
    ap.add_argument("--inflate_mm", type=float, default=0.0, help="Inflate arm ids by radius (mm) for overlay thickness only.")
    ap.add_argument("--green_radius", type=int, default=1, help="Dot radius for all verts.")
    ap.add_argument("--red_radius", type=int, default=4, help="Dot radius for arm verts.")
    ap.add_argument("--util_radius", type=int, default=6, help="Dot radius for utilized verts.")

    # utilization threshold (PERCENT)
    ap.add_argument("--util_thresh_pct", type=float, default=0.4, help="Utilization percentage threshold (e.g., 0.4 for 0.4%).")

    # outputs
    ap.add_argument("--save_obj", action="store_true", help="Write per-frame OBJs (arm-only & utilized-only).")

    args = ap.parse_args()
    seg_json_path = args.seg_json or args.seg_json_alias
    if not seg_json_path:
        raise SystemExit("Please supply --seg_json <path> (or --seg <path>).")

    # --- timing & GPU snapshot (start) ---
    start_dt = datetime.now()
    t0 = time.time()
    gpu0 = nvidia_smi_snapshot()

    ensure_dir(args.out)
    obj_arm_dir = os.path.join(args.out, "obj_arm")
    obj_util_dir = os.path.join(args.out, "obj_util")
    ensure_dir(obj_arm_dir); ensure_dir(obj_util_dir)

    csv_util_wide = os.path.join(args.out, "utilized_only_wide.csv")
    util_ids_txt  = os.path.join(args.out, "utilized_ids.txt")
    util_pct_json = os.path.join(args.out, "utilized_pct.json")

    # --- Load segmentation JSON ---
    with open(seg_json_path, "r") as f:
        seg = json.load(f)

    if args.list_keys:
        print("=== Candidate arrays in segmentation JSON ===")
        for p, v in list_candidate_paths(seg):
            if isinstance(v, dict) and v.get("label_array"):
                print(f"[label_array] {p}  (len={len(v['data'])})")
            else:
                print(f"[verts]       {p}  (len={len(v)})")
        print("Pass --seg_key '<path or key>' to select the right upper arm explicitly.")
        return

    # --- Right upper arm vertex IDs ---
    if args.arm_ids:
        txt = open(args.arm_ids).read() if os.path.isfile(args.arm_ids) else args.arm_ids
        manual_ids = sorted(set(int(x) for x in re.findall(r"\d+", txt)))
        arm_ids, how = manual_ids, "manual:--arm_ids"
    else:
        arm_ids, how = discover_right_upper_arm_ids(seg, explicit_key=args.seg_key)
    print(f"[SEG] Right-upper-arm vertices: {len(arm_ids)}  via {how}")

    # --- Estimator ---
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.model.to(device)

    # --- Frames list ---
    if args.mode == "train":
        frames = list_images_train(args.base)
        if not frames:
            raise SystemExit(f"No images found under: {args.base}/Correct or {args.base}/Incorrect")
    else:
        frames = list_images_test(args.base)
        if not frames:
            raise SystemExit(f"No images found under: {args.base}")

    print(f"[INFO] Mode: {args.mode} | Frames: {len(frames)}")

    # ---------- PASS 1: run estimator, accumulate MI_sum ----------
    frame_store = []               # to reuse in Pass 2
    prev_verts_by_split = {"correct": None, "incorrect": None, "base": None, "test": None}
    MI_sum = {vid: 0.0 for vid in arm_ids}

    for idx, (img_path, label, split, fname) in enumerate(frames):
        print(f"\n[Pass1: Frame {idx}] {split}/{fname}  (label={label})")
        result = estimator.run_single_image(img_path)
        if result is None:
            print("  → No human detected; storing empty.")
            frame_store.append({"idx": idx, "label": label, "split": split, "fname": fname, "verts": None})
            continue

        verts = result["vertices"][0].detach().cpu().numpy()   # (6890, 3)
        cam_trans = result["cam_trans"][0].detach().cpu().numpy()
        cam_int = result["cam_int"]
        rendered = np.array(result["rendered_img"])
        if rendered.ndim == 4: rendered = rendered.squeeze(0)
        rendered = np.clip(rendered, 0, 255).astype(np.uint8)

        frame_store.append({
            "idx": idx, "label": label, "split": split, "fname": fname,
            "verts": verts, "cam_trans": cam_trans, "cam_int": cam_int, "rendered": rendered
        })

        prev_verts = prev_verts_by_split.get(split)
        if prev_verts is not None:
            d = np.linalg.norm(verts[arm_ids] - prev_verts[arm_ids], axis=1)
            for vid, delta in zip(arm_ids, d):
                MI_sum[vid] += float(delta)
        prev_verts_by_split[split] = verts

    # Utilization → percent
    total_MI = sum(MI_sum.values())
    if total_MI <= 0:
        print("\n[WARN] Total MI_sum is zero; utilization pcts set to 0.")
        util_pct = {vid: 0.0 for vid in arm_ids}
    else:
        util_pct = {vid: (100.0 * MI_sum[vid] / total_MI) for vid in arm_ids}

    # Utilized set (global)
    thresh = float(args.util_thresh_pct)
    utilized_set = sorted([vid for vid in arm_ids if util_pct[vid] >= thresh])
    print(f"\n[UTIL] Threshold = {thresh:.4f}% → utilized vertices: {len(utilized_set)} / {len(arm_ids)}")
    if len(utilized_set) == 0:
        print("       (No vertices met the threshold; CSV will have only frame_number plus empty utilized columns.)")

    # Save utilized ids & pct map for reference
    with open(util_ids_txt, "w") as f:
        f.write("# Utilized vertex IDs (right upper arm)\n")
        f.write("\n".join(str(v) for v in utilized_set))
    with open(util_pct_json, "w") as f:
        json.dump({str(k): util_pct[k] for k in utilized_set}, f, indent=2)
    print(f"[UTIL] Saved IDs → {util_ids_txt}")
    print(f"[UTIL] Saved pct → {util_pct_json}")

    # Helper: inflate for overlay only
    def maybe_inflate_for_overlay(verts, ids):
        if args.inflate_mm > 0 and verts is not None:
            return inflate_vertex_set(verts, ids, radius=args.inflate_mm / 1000.0)
        return ids

    # ---------- PASS 2: write overlays, OBJs, utilized-only CSV ----------
    if args.mode == "train":
        wide_cols = ["frame_number"] + [f"v{vid}" for vid in utilized_set] + ["label"]
    else:
        wide_cols = ["frame_number"] + [f"v{vid}" for vid in utilized_set]

    rows_wide = []

    GREEN  = (0, 255, 0)
    RED    = (0,  0, 255)
    YELLOW = (0, 255, 255)

    for fr in frame_store:
        idx, label, split, fname, verts = fr["idx"], fr["label"], fr["split"], fr["fname"], fr.get("verts")
        print(f"\n[Pass2: Frame {idx}] {split}/{fname}  (label={label})")

        # CSV row scaffold
        row = {"frame_number": idx}
        if args.mode == "train":
            row["label"] = int(label)

        for vid in utilized_set:
            row[f"v{vid}"] = "(0.0, 0.0, 0.0)"

        if verts is not None:
            for vid in utilized_set:
                x, y, z = verts[vid]
                row[f"v{vid}"] = f"({x:.7f}, {y:.7f}, {z:.7f})"

        rows_wide.append([row.get(c, "") for c in wide_cols])

        # OBJs
        if verts is not None and args.save_obj:
            arm_obj_path = os.path.join(obj_arm_dir, f"{idx:04d}_{split}_arm_only.obj")
            with open(arm_obj_path, "w") as f:
                f.write("# right upper arm vertices only (points)\n")
                for vid in arm_ids:
                    x, y, z = verts[vid]
                    f.write(f"v {x} {y} {z}\n")
            print(f"  [OBJ] arm-only → {arm_obj_path} (verts: {len(arm_ids)})")

            util_obj_path = os.path.join(obj_util_dir, f"{idx:04d}_{split}_arm_utilized.obj")
            with open(util_obj_path, "w") as f:
                f.write("# utilized right upper arm vertices only (points)\n")
                for vid in utilized_set:
                    x, y, z = verts[vid]
                    f.write(f"v {x} {y} {z}\n")
            print(f"  [OBJ] utilized-only → {util_obj_path} (verts: {len(utilized_set)})")

        # Overlays
        if verts is not None:
            cam_trans = fr["cam_trans"]; cam_int = fr["cam_int"]; img = fr["rendered"]
            H, W = img.shape[:2]
            pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)

            # all verts (green)
            for xy in pts2d:
                x2, y2 = int(xy[0]), int(xy[1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), args.green_radius, GREEN, -1)

            # arm (red) – maybe inflated
            arm_for_overlay = maybe_inflate_for_overlay(verts, arm_ids)
            for vid in arm_for_overlay:
                if 0 <= vid < len(pts2d):
                    x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                    if 0 <= x2 < W and 0 <= y2 < H:
                        cv2.circle(img, (x2, y2), args.red_radius, RED, -1)

            # utilized (yellow)
            for vid in utilized_set:
                x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), args.util_radius, YELLOW, -1)

            # legend
            box_w, box_h = 320, 114
            overlay_img = img.copy()
            cv2.rectangle(overlay_img, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
            img = cv2.addWeighted(overlay_img, 0.35, img, 0.65, 0)

            def legend_dot(x, y, color, r=6): cv2.circle(img, (x, y), r, color, -1)
            base_y = 26
            legend_dot(26, base_y, GREEN);  cv2.putText(img, "All SMPL vertices", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            legend_dot(26, base_y, RED);    cv2.putText(img, "Right upper arm (baseline)", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            legend_dot(26, base_y, YELLOW); cv2.putText(img, f"Utilized pct≥{thresh:.3f}% (|S|={len(utilized_set)})", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            cv2.putText(img, "pct_i = 100 * MI_sum_i / sum_j MI_sum_j", (18, base_y+7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1, cv2.LINE_AA)

            overlay_path = os.path.join(args.out, f"{idx:04d}_{split}_overlay_rightArm_util.png")
            Image.fromarray(img).save(overlay_path)
            print(f"  overlay → {overlay_path}")

    # --- Write CSV ---
    df_wide = pd.DataFrame(rows_wide, columns=wide_cols)
    df_wide.to_csv(csv_util_wide, index=False)
    print(f"\n[CSV] utilized-only WIDE saved: {csv_util_wide}  shape={df_wide.shape}")

    # --- timing & GPU snapshot (end) ---
    elapsed = time.time() - t0
    end_dt = datetime.now()
    peak_mb = torch_peak_mem_mb(device)
    gpu1 = nvidia_smi_snapshot()

    print("\n==================== RUN SUMMARY ====================")
    print(f"Started : {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Finished: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Elapsed : {elapsed:.2f} s")
    if peak_mb is not None:
        print(f"PyTorch peak CUDA memory (max_reserved): {peak_mb} MB")
    if gpu0:
        print(f"GPU@start: {gpu0['name']} | {gpu0['mem_used_MB']}/{gpu0['mem_total_MB']} MB | util {gpu0['util_pct']}%")
    if gpu1:
        print(f"GPU@end  : {gpu1['name']} | {gpu1['mem_used_MB']}/{gpu1['mem_total_MB']} MB | util {gpu1['util_pct']}%")
    print(f"Arm vertex count: {len(arm_ids)} | Utilized (pct≥{thresh:.3f}%): {len(utilized_set)}")
    print("====================================================")
    print("Done.")

if __name__ == "__main__":
    main()












###################################3 right lower arm ###############################################################################



#!/usr/bin/env python3
"""
Bicep-curl: SMPL → Right-Lower-Arm Utilized-Only CSV (+ overlays + OBJs)

Modes
-----
- train: expects base/Correct and/or base/Incorrect; CSV includes 'label'
- test : expects flat folder of frames; CSV omits 'label'

Utilization:
    pct_i = 100 * MI_sum_i / sum_j(MI_sum_j)
Utilized set S (GLOBAL across the run):
    S = { i in right-lower-arm | pct_i >= --util_thresh_pct }    # '>=' in PERCENT

CSV (training-ready/test-ready):
  train: <out>/utilized_only_wide.csv
         Columns: frame_number, v<ID1>, v<ID2>, ..., v<IDK>, label
  test : <out>/utilized_only_wide.csv
         Columns: frame_number, v<ID1>, v<ID2>, ..., v<IDK>

Per-frame outputs:
    <out>/obj_arm/{idx:04d}_{split}_lowerArm_only.obj
    <out>/obj_util/{idx:04d}_{split}_lowerArm_utilized.obj
    <out>/{idx:04d}_{split}_overlay_rightLowerArm_util.png

Aux:
    <out>/utilized_ids.txt
    <out>/utilized_pct.json
"""
import os, re, json, ast, argparse, time, subprocess, shutil
from datetime import datetime
import numpy as np
import pandas as pd
import cv2
from PIL import Image

# Optional neighbor inflation (for thicker red overlay only)
try:
    from scipy.spatial import cKDTree as KDTree
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# Your project’s SMPL estimator
from mesh_estimator import HumanMeshEstimator


# --------------------------- Helpers ---------------------------
def ensure_dir(p): os.makedirs(p, exist_ok=True)

ACCEPT_VERTEX_KEYS = ("verts", "indices", "vertex_ids", "ids", "v_idxs", "vids")

# token sets for heuristics
TOK_RIGHT = {"right", "r", "rt"}
TOK_LOWER = {"lower", "forearm", "elbow"}
TOK_ARM   = {"arm", "forearm"}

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
    # penalize upper/hand
    if "upper" in toks or "hand" in toks or "wrist" in toks: score -= 5
    if "left" in toks or "l" in toks: score -= 5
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
    # 0) explicit path/key
    if explicit_key:
        node = seg
        for p in explicit_key.split("/"):
            if not p: continue
            if isinstance(node, dict) and p in node:
                node = node[p]
            else:
                raise ValueError(f"--seg_key path not found: {explicit_key}")
        if isinstance(node, dict) and any(k in node for k in ACCEPT_VERTEX_KEYS):
            k = next(k for k in ACCEPT_VERTEX_KEYS if k in node)
            ids = _as_int_list_any(node[k])
            return sorted(set(ids)), f"explicit:{explicit_key}[{k}]"
        ids = _as_int_list_any(node)
        if ids:
            return sorted(set(ids)), f"explicit:{explicit_key}"
        raise ValueError(f"--seg_key points to a node without vertex ids: {explicit_key}")

    # A) try common synonyms first (faster than full search)
    synonyms = [
        "rightForeArm", "right_forearm", "right-forearm",
        "rightLowerArm", "right_lower_arm", "right-lower-arm",
        "forearm_right", "fore_arm_right", "r_forearm",
    ]
    bfs = [(None, seg)]
    while bfs:
        path, node = bfs.pop(0)
        if isinstance(node, dict):
            # direct child matches
            for key in synonyms:
                if key in node:
                    cand = node[key]
                    if isinstance(cand, dict) and any(k in cand for k in ACCEPT_VERTEX_KEYS):
                        k = next(k for k in ACCEPT_VERTEX_KEYS if k in cand)
                        idxs = _as_int_list_any(cand[k])
                        if idxs:
                            kp = f"{(path + '/' if path else '')}{key}[/{k}]"
                            return sorted(set(idxs)), f"synonym:{kp}"
                    else:
                        idxs = _as_int_list_any(cand)
                        if idxs:
                            kp = f"{(path + '/' if path else '')}{key}"
                            return sorted(set(idxs)), f"synonym:{kp}"
            # enqueue children
            for k, v in node.items():
                newp = f"{path}/{k}" if path else k
                if isinstance(v, (dict, list)):
                    bfs.append((newp, v))
        elif isinstance(node, list) and len(node) < 200:
            for i, v in enumerate(node):
                newp = f"{path}[{i}]" if path else f"[{i}]"
                if isinstance(v, (dict, list)):
                    bfs.append((newp, v))

    # B) candidate gather
    cands = list_candidate_paths(seg)

    # label-array + map search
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
                    if ("right" in toks) and ("forearm" in toks or ("lower" in toks and "arm" in toks)):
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

def inflate_vertex_set(vertices_xyz: np.ndarray, seed_ids: list[int], radius: float):
    if not _HAS_SCIPY or radius <= 0:
        return sorted(set(seed_ids))
    tree = KDTree(vertices_xyz)
    mask = np.zeros((vertices_xyz.shape[0],), dtype=bool)
    mask[seed_ids] = True
    for sid in seed_ids:
        idxs = tree.query_ball_point(vertices_xyz[sid], r=radius)
        mask[idxs] = True
    return np.flatnonzero(mask).tolist()

def project_vertices_perspective(vertices, cam_trans, cam_int):
    verts_cam = vertices + cam_trans.reshape(1, 3)
    z = np.clip(verts_cam[:, 2:3], 1e-6, None)
    verts_2d = (verts_cam @ cam_int.T)[:, :2] / z
    return verts_2d

def list_images_train(base_dir):
    """Correct/Incorrect split."""
    valid = (".png", ".jpg", ".jpeg")
    out = []
    correct = os.path.join(base_dir, "Correct")
    incorrect = os.path.join(base_dir, "Incorrect")
    if os.path.isdir(correct):
        for f in sorted(os.listdir(correct)):
            if f.lower().endswith(valid):
                out.append((os.path.join(correct, f), 1, "correct", f))
    if os.path.isdir(incorrect):
        for f in sorted(os.listdir(incorrect)):
            if f.lower().endswith(valid):
                out.append((os.path.join(incorrect, f), 0, "incorrect", f))
    return out

def list_images_test(base_dir):
    """Flat folder."""
    valid = (".png", ".jpg", ".jpeg")
    out = []
    for f in sorted(os.listdir(base_dir)):
        if f.lower().endswith(valid):
            out.append((os.path.join(base_dir, f), None, "test", f))
    return out

# -------------- GPU stats (best-effort) --------------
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
        line = out.splitlines()[0]
        name, mem_used, mem_total, util = [t.strip() for t in line.split(",")]
        return {"name": name, "mem_used_MB": int(mem_used), "mem_total_MB": int(mem_total), "util_pct": int(util)}
    except Exception:
        return None


# --------------------------- Main ---------------------------
def main():
    import torch  # local import

    ap = argparse.ArgumentParser(
        description="SMPL → right lower arm utilized-only CSV + overlays + OBJs (train/test)."
    )
    ap.add_argument("--base", required=True, help="Train: base/Correct & base/Incorrect. Test: flat folder.")
    ap.add_argument("--out", required=True, help="Output folder.")
    ap.add_argument("--mode", choices=["train", "test"], default="train", help="Train includes 'label' column; test omits it.")

    # segmentation
    ap.add_argument("--seg_json", help="Path to smpl_vert_segmentation.json.")
    ap.add_argument("--seg", dest="seg_json_alias", help="Alias for --seg_json.")
    ap.add_argument("--seg_key", default=None, help="Explicit key/path to right lower arm (e.g., 'rightForeArm').")
    ap.add_argument("--arm_ids", type=str, default=None, help="Manual vertex IDs (comma/space) or file path with IDs.")
    ap.add_argument("--list_keys", action="store_true", help="List candidate JSON paths and exit.")

    # visualization
    ap.add_argument("--inflate_mm", type=float, default=0.0, help="Inflate ONLY for red overlay (mm).")
    ap.add_argument("--green_radius", type=int, default=1, help="Dot radius for all verts.")
    ap.add_argument("--red_radius", type=int, default=4, help="Dot radius for lower-arm verts.")
    ap.add_argument("--util_radius", type=int, default=6, help="Dot radius for utilized verts.")
    ap.add_argument("--no_overlay", action="store_true", help="Disable saving overlay images.")

    # utilization threshold (PERCENT)
    ap.add_argument("--util_thresh_pct", type=float, default=0.4, help="Utilization percentage threshold (e.g., 0.4 for 0.4%).")

    # outputs
    ap.add_argument("--save_obj", action="store_true", help="Write per-frame OBJs.")

    args = ap.parse_args()
    seg_json_path = args.seg_json or args.seg_json_alias
    if not seg_json_path:
        raise SystemExit("Please supply --seg_json <path> (or --seg <path>).")

    # --- timing & GPU snapshot (start) ---
    start_dt = datetime.now()
    t0 = time.time()
    gpu0 = nvidia_smi_snapshot()

    ensure_dir(args.out)
    obj_arm_dir = os.path.join(args.out, "obj_arm")
    obj_util_dir = os.path.join(args.out, "obj_util")
    ensure_dir(obj_arm_dir); ensure_dir(obj_util_dir)

    csv_util_wide = os.path.join(args.out, "utilized_only_wide.csv")
    util_ids_txt  = os.path.join(args.out, "utilized_ids.txt")
    util_pct_json = os.path.join(args.out, "utilized_pct.json")

    # --- Load segmentation JSON ---
    with open(seg_json_path, "r") as f:
        seg = json.load(f)

    if args.list_keys:
        print("=== Candidate arrays in segmentation JSON ===")
        for p, v in list_candidate_paths(seg):
            if isinstance(v, dict) and v.get("label_array"):
                print(f"[label_array] {p}  (len={len(v['data'])})")
            else:
                print(f"[verts]       {p}  (len={len(v)})")
        print("Tip: pass --seg_key '<path or key>' if you see the lower-arm path above.")
        return

    # --- Right lower arm vertex IDs ---
    if args.arm_ids:
        txt = open(args.arm_ids).read() if os.path.isfile(args.arm_ids) else args.arm_ids
        manual_ids = sorted(set(int(x) for x in re.findall(r"\d+", txt)))
        arm_ids, how = manual_ids, "manual:--arm_ids"
    else:
        arm_ids, how = discover_right_lower_arm_ids(seg, explicit_key=args.seg_key)
    print(f"[SEG] Right-lower-arm vertices: {len(arm_ids)}  via {how}")

    # --- Estimator ---
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.model.to(device)

    # --- Frames list ---
    if args.mode == "train":
        frames = list_images_train(args.base)
        if not frames:
            raise SystemExit(f"No images found under: {args.base}/Correct or {args.base}/Incorrect")
    else:
        frames = list_images_test(args.base)
        if not frames:
            raise SystemExit(f"No images found under: {args.base}")
    print(f"[INFO] Mode: {args.mode} | Frames: {len(frames)}")

    # ---------- PASS 1: run estimator, accumulate MI_sum ----------
    frame_store = []
    prev_verts_by_split = {"correct": None, "incorrect": None, "base": None, "test": None}
    MI_sum = {vid: 0.0 for vid in arm_ids}

    for idx, (img_path, label, split, fname) in enumerate(frames):
        print(f"\n[Pass1: Frame {idx}] {split}/{fname}  (label={label})")
        result = estimator.run_single_image(img_path)
        if result is None:
            print("  → No human detected; storing empty.")
            frame_store.append({"idx": idx, "label": label, "split": split, "fname": fname, "verts": None})
            continue

        verts = result["vertices"][0].detach().cpu().numpy()   # (6890, 3)
        cam_trans = result["cam_trans"][0].detach().cpu().numpy()
        cam_int = result["cam_int"]
        rendered = np.array(result["rendered_img"])
        if rendered.ndim == 4: rendered = rendered.squeeze(0)
        rendered = np.clip(rendered, 0, 255).astype(np.uint8)

        frame_store.append({
            "idx": idx, "label": label, "split": split, "fname": fname,
            "verts": verts, "cam_trans": cam_trans, "cam_int": cam_int, "rendered": rendered
        })

        prev_verts = prev_verts_by_split.get(split)
        if prev_verts is not None:
            d = np.linalg.norm(verts[arm_ids] - prev_verts[arm_ids], axis=1)
            for vid, delta in zip(arm_ids, d):
                MI_sum[vid] += float(delta)
        prev_verts_by_split[split] = verts

    # Utilization → percent
    total_MI = sum(MI_sum.values())
    if total_MI <= 0:
        print("\n[WARN] Total MI_sum is zero; utilization pcts set to 0.")
        util_pct = {vid: 0.0 for vid in arm_ids}
    else:
        util_pct = {vid: (100.0 * MI_sum[vid] / total_MI) for vid in arm_ids}

    # Utilized set (global)
    thresh = float(args.util_thresh_pct)
    utilized_set = sorted([vid for vid in arm_ids if util_pct[vid] >= thresh])
    print(f"\n[UTIL] Threshold = {thresh:.4f}% → utilized vertices: {len(utilized_set)} / {len(arm_ids)}")
    if len(utilized_set) == 0:
        print("       (No vertices met the threshold.)")

    # Save utilized ids & pct
    with open(util_ids_txt, "w") as f:
        f.write("# Utilized vertex IDs (right lower arm)\n")
        f.write("\n".join(str(v) for v in utilized_set))
    with open(util_pct_json, "w") as f:
        json.dump({str(k): util_pct[k] for k in utilized_set}, f, indent=2)
    print(f"[UTIL] Saved IDs → {util_ids_txt}")
    print(f"[UTIL] Saved pct → {util_pct_json}")

    # Helper: inflate for overlay only
    def maybe_inflate_for_overlay(verts, ids):
        if args.inflate_mm > 0 and verts is not None:
            return inflate_vertex_set(verts, ids, radius=args.inflate_mm / 1000.0)
        return ids

    # ---------- PASS 2: write overlays, OBJs, utilized-only WIDE CSV ----------
    if args.mode == "train":
        wide_cols = ["frame_number"] + [f"v{vid}" for vid in utilized_set] + ["label"]
    else:
        wide_cols = ["frame_number"] + [f"v{vid}" for vid in utilized_set]
    rows_wide = []

    GREEN  = (0, 255, 0)
    RED    = (0,  0, 255)
    YELLOW = (0, 255, 255)

    for fr in frame_store:
        idx, label, split, fname, verts = fr["idx"], fr["label"], fr["split"], fr["fname"], fr.get("verts")
        print(f"\n[Pass2: Frame {idx}] {split}/{fname}  (label={label})")

        # CSV row scaffold
        row = {"frame_number": idx}
        if args.mode == "train":
            row["label"] = int(label)

        for vid in utilized_set:
            row[f"v{vid}"] = "(0.0, 0.0, 0.0)"

        if verts is not None:
            for vid in utilized_set:
                x, y, z = verts[vid]
                row[f"v{vid}"] = f"({x:.7f}, {y:.7f}, {z:.7f})"

        rows_wide.append([row.get(c, "") for c in wide_cols])

        # OBJs
        if verts is not None and args.save_obj:
            arm_obj_path = os.path.join(obj_arm_dir, f"{idx:04d}_{split}_lowerArm_only.obj")
            with open(arm_obj_path, "w") as f:
                f.write("# right lower arm vertices only (points)\n")
                for vid in arm_ids:
                    x, y, z = verts[vid]
                    f.write(f"v {x} {y} {z}\n")
            print(f"  [OBJ] lower-arm-only → {arm_obj_path} (verts: {len(arm_ids)})")

            util_obj_path = os.path.join(obj_util_dir, f"{idx:04d}_{split}_lowerArm_utilized.obj")
            with open(util_obj_path, "w") as f:
                f.write("# utilized right lower arm vertices only (points)\n")
                for vid in utilized_set:
                    x, y, z = verts[vid]
                    f.write(f"v {x} {y} {z}\n")
            print(f"  [OBJ] utilized-only → {util_obj_path} (verts: {len(utilized_set)})")

        # Overlays
        if (verts is not None) and (not args.no_overlay):
            cam_trans = fr["cam_trans"]; cam_int = fr["cam_int"]; img = fr["rendered"]
            H, W = img.shape[:2]
            pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)

            # all verts (green)
            for xy in pts2d:
                x2, y2 = int(xy[0]), int(xy[1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), args.green_radius, GREEN, -1)

            # lower arm (red) – maybe inflated
            arm_for_overlay = maybe_inflate_for_overlay(verts, arm_ids)
            for vid in arm_for_overlay:
                if 0 <= vid < len(pts2d):
                    x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                    if 0 <= x2 < W and 0 <= y2 < H:
                        cv2.circle(img, (x2, y2), args.red_radius, RED, -1)

            # utilized (yellow)
            for vid in utilized_set:
                x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), args.util_radius, YELLOW, -1)

            # legend
            box_w, box_h = 330, 114
            overlay_img = img.copy()
            cv2.rectangle(overlay_img, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
            img = cv2.addWeighted(overlay_img, 0.35, img, 0.65, 0)

            def legend_dot(x, y, color, r=6): cv2.circle(img, (x, y), r, color, -1)
            base_y = 26
            legend_dot(26, base_y, GREEN);  cv2.putText(img, "All SMPL vertices", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            legend_dot(26, base_y, RED);    cv2.putText(img, "Right lower arm (baseline)", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            legend_dot(26, base_y, YELLOW); cv2.putText(img, f"Utilized pct≥{thresh:.3f}% (|S|={len(utilized_set)})", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            base_y += 22
            cv2.putText(img, "pct_i = 100 * MI_sum_i / sum_j MI_sum_j", (18, base_y+7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1, cv2.LINE_AA)

            overlay_path = os.path.join(args.out, f"{idx:04d}_{split}_overlay_rightLowerArm_util.png")
            Image.fromarray(img).save(overlay_path)
            print(f"  overlay → {overlay_path}")

    # --- Write CSV ---
    df_wide = pd.DataFrame(rows_wide, columns=wide_cols)
    df_wide.to_csv(csv_util_wide, index=False)
    print(f"\n[CSV] utilized-only WIDE saved: {csv_util_wide}  shape={df_wide.shape}")

    # --- timing & GPU snapshot (end) ---
    elapsed = time.time() - t0
    end_dt = datetime.now()
    peak_mb = torch_peak_mem_mb(device)
    gpu1 = nvidia_smi_snapshot()

    print("\n==================== RUN SUMMARY ====================")
    print(f"Started : {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Finished: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Elapsed : {elapsed:.2f} s")
    if peak_mb is not None:
        print(f"PyTorch peak CUDA memory (max_reserved): {peak_mb} MB")
    if gpu0:
        print(f"GPU@start: {gpu0['name']} | {gpu0['mem_used_MB']}/{gpu0['mem_total_MB']} MB | util {gpu0['util_pct']}%")
    if gpu1:
        print(f"GPU@end  : {gpu1['name']} | {gpu1['mem_used_MB']}/{gpu1['mem_total_MB']} MB | util {gpu1['util_pct']}%")
    print(f"Lower-arm vertex count: {len(arm_ids)} | Utilized (pct≥{thresh:.3f}%): {len(utilized_set)}")
    print("====================================================")
    print("Done.")

if __name__ == "__main__":
    main()
