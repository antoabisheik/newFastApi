#!/usr/bin/env python3
"""
Left Arm (UPPER / LOWER / BOTH) → SMPL utilization → per-part CSVs (+optional OBJs/overlays) + LEFT-combined CSV

What it writes (by default: CSVs + summary only):
- <out>/left/upper/utilized_only_wide.csv
- <out>/left/lower/utilized_only_wide.csv
- <out>/left/combined/utilized_only_wide_left_combined.csv  (U_*, L_* features merged)
- <out>/summary.json

Notes
-----
- Overlays & OBJs are OFF by default to save GPU mem. You can enable with --save_overlay/--save_obj.
- Utilization: pct_i = 100 * MI_sum_i / sum_j(MI_sum_j) across the run; vertex is utilized if pct_i ≥ --util_thresh_pct (PERCENT).
- If auto-discovery fails, use --seg_key_upper / --seg_key_lower or --arm_ids_upper / --arm_ids_lower.
- For deriving UPPER from a coarse label, use: --derive_upper_from "leftArm,leftForeArm,leftHand,leftWrist".
"""
import os, re, json, ast, argparse, time, subprocess, shutil, gc
from datetime import datetime
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import cv2
from PIL import Image

# Optional neighbor inflation for overlays only (NOT used in MI/util)
try:
    from scipy.spatial import cKDTree as KDTree
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# Project dependency: your SMPL estimator (same as in your repo)
from mesh_estimator import HumanMeshEstimator

# --------------------------- Small helpers ---------------------------
def ensure_dir(p: str): os.makedirs(p, exist_ok=True)

def free_cuda():
    try:
        import torch
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()

ACCEPT_VERTEX_KEYS = ("verts", "indices", "vertex_ids", "ids", "v_idxs", "vids")

def _lower_tokens(s: str):
    s = s.replace("-", "_")
    return set(re.findall(r"[A-Za-z]+", s.lower()))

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

def _list_candidate_paths(seg):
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

def _ids_from_path(seg: dict, explicit_key: str) -> List[int]:
    node = seg
    for p in explicit_key.split("/"):
        if not p: continue
        if isinstance(node, dict) and p in node:
            node = node[p]
        else:
            raise ValueError(f"path not found: {explicit_key}")
    if isinstance(node, dict) and any(k in node for k in ACCEPT_VERTEX_KEYS):
        k = next(k for k in ACCEPT_VERTEX_KEYS if k in node)
        return _as_int_list_any(node[k])
    ids = _as_int_list_any(node)
    if ids:
        return ids
    raise ValueError(f"node has no vertex ids: {explicit_key}")

def _ids_from_name(seg: dict, name: str) -> List[int]:
    if name in seg:
        return _as_int_list_any(seg[name]) or _ids_from_path(seg, name)
    # BFS search by exact key deeper
    stack = [(None, seg)]
    while stack:
        path, node = stack.pop(0)
        if isinstance(node, dict):
            if name in node:
                cand = node[name]
                if isinstance(cand, dict) and any(k in cand for k in ACCEPT_VERTEX_KEYS):
                    k = next(k for k in ACCEPT_VERTEX_KEYS if k in cand)
                    return _as_int_list_any(cand[k])
                return _as_int_list_any(cand)
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    stack.append((f"{path}/{k}" if path else k, v))
        elif isinstance(node, list) and len(node) < 200:
            for i, v in enumerate(node):
                if isinstance(v, (dict, list)):
                    stack.append((f"{path}[{i}]" if path else f"[{i}]", v))
    return []

# ----------------- LEFT discovery -----------------

def _score_path_left_upper(path):
    toks = _lower_tokens(path)
    s = 0
    if "arm" in toks: s += 2
    if "left" in toks: s += 3
    if any(t in toks for t in ("upper", "bicep", "shoulder")): s += 3
    if any(t in toks for t in ("lower", "forearm", "hand", "wrist")): s -= 5
    if "right" in toks or toks == {"r"}: s -= 5
    return s

def _score_path_left_lower(path):
    toks = _lower_tokens(path)
    s = 0
    if ("arm" in toks) or ("forearm" in toks): s += 2
    if "left" in toks: s += 3
    if any(t in toks for t in ("lower", "forearm", "elbow")): s += 3
    if any(t in toks for t in ("upper", "shoulder", "hand", "wrist")): s -= 5
    if "right" in toks or toks == {"r"}: s -= 5
    return s

def discover_left_upper_arm_ids(seg, explicit_key=None):
    if explicit_key:
        return sorted(set(_ids_from_path(seg, explicit_key))), f"explicit:{explicit_key}"
    cands = _list_candidate_paths(seg)
    # label-array + map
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
                    if ("arm" in toks) and ("left" in toks) and ("upper" in toks):
                        target = int(class_id)
                        idxs = [i for i, lab in enumerate(labels) if lab == target]
                        if len(idxs) >= 20:
                            return sorted(set(idxs)), f"label_array:{p} map {q} '{name}'=={target}"
    # heuristic
    scored = []
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            sc = _score_path_left_upper(p)
            if sc >= 4: scored.append((sc, p, v))
    if scored:
        scored.sort(reverse=True)
        sc, p, v = scored[0]
        return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"
    # loose fallback
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            toks = _lower_tokens(p)
            if ("arm" in toks) and ("left" in toks):
                return sorted(set(_as_int_list_any(v))), f"loose:{p}"
    raise ValueError("Could not auto-discover LEFT UPPER ARM ids.")

def discover_left_lower_arm_ids(seg, explicit_key=None):
    if explicit_key:
        return sorted(set(_ids_from_path(seg, explicit_key))), f"explicit:{explicit_key}"
    # synonyms BFS
    synonyms = [
        "leftForeArm", "left_forearm", "left-forearm",
        "leftLowerArm", "left_lower_arm", "left-lower-arm",
        "forearm_left", "l_forearm", "fore_arm_left",
    ]
    stack = [(None, seg)]
    while stack:
        path, node = stack.pop(0)
        if isinstance(node, dict):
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
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    stack.append((f"{path}/{k}" if path else k, v))
        elif isinstance(node, list) and len(node) < 200:
            for i, v in enumerate(node):
                if isinstance(v, (dict, list)):
                    stack.append((f"{path}[{i}]" if path else f"[{i}]", v))
    # candidates
    cands = _list_candidate_paths(seg)
    # label-array + map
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
                    if ("left" in toks) and ("forearm" in toks or ("lower" in toks and "arm" in toks)):
                        target = int(class_id)
                        idxs = [i for i, lab in enumerate(labels) if lab == target]
                        if len(idxs) >= 20:
                            return sorted(set(idxs)), f"label_array:{p} map {q} '{name}'=={target}"
    # heuristic
    scored = []
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            sc = _score_path_left_lower(p)
            if sc >= 4: scored.append((sc, p, v))
    if scored:
        scored.sort(reverse=True)
        sc, p, v = scored[0]
        return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"
    # loose
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            toks = _lower_tokens(p)
            if ("left" in toks) and ("forearm" in toks or ("lower" in toks and "arm" in toks)):
                return sorted(set(_as_int_list_any(v))), f"loose:{p}"
    raise ValueError("Could not auto-discover LEFT LOWER ARM ids.")


def derive_left_upper_ids_from(seg: dict, names_csv: str, lower_ids: List[int]) -> List[int]:
    """
    names_csv example: "leftArm,leftForeArm,leftHand,leftWrist"
    Upper = leftArm − leftForeArm − leftHand − leftWrist
    Missing names are treated as empty sets. If no leftArm, fallback to union of left-arm-ish minus lower.
    """
    names = [n.strip() for n in names_csv.split(",") if n.strip()]
    pools: Dict[str, set] = {}
    for n in names:
        pools[n] = set(_ids_from_name(seg, n))
    leftArm     = pools.get("leftArm", set())
    leftForeArm = pools.get("leftForeArm", set())
    leftHand    = pools.get("leftHand", set())
    leftWrist   = pools.get("leftWrist", set())
    upper = leftArm - leftForeArm - leftHand - leftWrist
    if not upper and not leftArm:
        union = set()
        for path, val in _walk_json(seg):
            low = path.lower()
            if ("left" in low and "arm" in low):
                if isinstance(val, dict):
                    for k in ACCEPT_VERTEX_KEYS:
                        if k in val and _looks_like_vertex_list(val[k]):
                            union |= set(val[k])
                elif _looks_like_vertex_list(val):
                    union |= set(val)
        upper = union - set(lower_ids)
    return sorted(upper)

# --------------------------- IO helpers ---------------------------

def list_images(base_dir) -> List[Tuple[str, int, str, str]]:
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

def project_vertices_perspective(vertices, cam_trans, cam_int):
    verts_cam = vertices + cam_trans.reshape(1, 3)
    z = np.clip(verts_cam[:, 2:3], 1e-6, None)
    verts_2d = (verts_cam @ cam_int.T)[:, :2] / z
    return verts_2d

def inflate_for_overlay(verts, ids, inflate_mm):
    if inflate_mm > 0 and verts is not None and _HAS_SCIPY:
        tree = KDTree(verts)
        mask = np.zeros((verts.shape[0],), dtype=bool)
        mask[ids] = True
        rad_m = inflate_mm / 1000.0
        for sid in ids:
            idxs = tree.query_ball_point(verts[sid], r=rad_m)
            mask[idxs] = True
        return np.flatnonzero(mask).tolist()
    return ids

# -------------- GPU snapshot (best-effort) --------------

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

# --------------------------- Core runner per part (LEFT) ---------------------------

def run_left_part(part_name: str,
                  seg: Dict[str, Any],
                  ids: List[int],
                  base_dir: str,
                  part_out: str,
                  util_thresh_pct: float,
                  inflate_mm: float,
                  save_obj: bool,
                  save_overlay: bool) -> Dict[str, Any]:
    label_on_overlay = "Left upper arm" if part_name == "upper" else "Left lower arm"
    overlay_tag = "leftUpperArm" if part_name == "upper" else "leftLowerArm"

    print(f"[SEG/left/{part_name}] Vertex count: {len(ids)}")

    import torch
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.model.to(device)

    frames = list_images(base_dir)
    if not frames:
        raise SystemExit(f"No images found under: {base_dir}")
    print(f"[INFO/left/{part_name}] Frames: {len(frames)}")

    frame_store = []
    prev_by_split = {"correct": None, "incorrect": None, "base": None}
    MI_sum = {vid: 0.0 for vid in ids}

    for idx, (img_path, label, split, fname) in enumerate(frames):
        print(f"\n[Pass1/left/{part_name}: {idx}] {split}/{fname} (label={label})")
        result = estimator.run_single_image(img_path)
        if result is None:
            print("  → No person detected.")
            frame_store.append({"idx": idx, "label": label, "split": split, "fname": fname, "verts": None})
            continue
        verts = result["vertices"][0].detach().cpu().numpy()
        cam_trans = result["cam_trans"][0].detach().cpu().numpy()
        cam_int = result["cam_int"]
        rendered = np.array(result["rendered_img"])
        if rendered.ndim == 4: rendered = rendered.squeeze(0)
        rendered = np.clip(rendered, 0, 255).astype(np.uint8)

        frame_store.append({"idx": idx, "label": label, "split": split, "fname": fname,
                            "verts": verts, "cam_trans": cam_trans, "cam_int": cam_int, "rendered": rendered})

        prev = prev_by_split.get(split)
        if prev is not None:
            d = np.linalg.norm(verts[ids] - prev[ids], axis=1)
            for vid, delta in zip(ids, d):
                MI_sum[vid] += float(delta)
        prev_by_split[split] = verts

    total = sum(MI_sum.values())
    util_pct = {vid: (100.0 * MI_sum[vid] / total) if total > 0 else 0.0 for vid in ids}
    util_set = sorted([vid for vid in ids if util_pct[vid] >= util_thresh_pct])
    print(f"\n[UTIL/left/{part_name}] thresh={util_thresh_pct:.3f}% → utilized {len(util_set)}/{len(ids)}")

    ensure_dir(part_out)
    if save_obj:
        ensure_dir(os.path.join(part_out, "obj_arm"))
        ensure_dir(os.path.join(part_out, "obj_util"))

    csv_path = os.path.join(part_out, "utilized_only_wide.csv")
    ids_txt = os.path.join(part_out, "utilized_ids.txt")
    pct_json = os.path.join(part_out, "utilized_pct.json")

    with open(ids_txt, "w") as f:
        f.write("\n".join(str(v) for v in util_set))
    with open(pct_json, "w") as f:
        json.dump({str(k): util_pct[k] for k in util_set}, f, indent=2)

    cols = ["frame_number"] + [f"smpl_v{vid}" for vid in util_set] + ["label"]
    rows = []

    GREEN = (0, 255, 0)   # all verts
    RED   = (0,   0, 255) # baseline part verts
    YELL  = (0, 255, 255) # utilized

    for fr in frame_store:
        idx, label, split = fr["idx"], fr["label"], fr["split"]
        verts = fr.get("verts")
        row = {"frame_number": idx, "label": int(label) if label is not None else 0}
        for vid in util_set:
            row[f"smpl_v{vid}"] = "(0.0, 0.0, 0.0)"
        if verts is not None:
            for vid in util_set:
                x, y, z = verts[vid]
                row[f"smpl_v{vid}"] = f"({x:.7f}, {y:.7f}, {z:.7f})"
        rows.append([row[c] for c in cols])

        if verts is None or not save_overlay:
            continue

        cam_trans, cam_int, img = fr["cam_trans"], fr["cam_int"], fr["rendered"]
        H, W = img.shape[:2]
        pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)

        # all verts (green)
        for xy in pts2d:
            x2, y2 = int(xy[0]), int(xy[1])
            if 0 <= x2 < W and 0 <= y2 < H: cv2.circle(img, (x2, y2), 1, GREEN, -1)
        # part verts (red; maybe inflated)
        ids_overlay = inflate_for_overlay(verts, ids, inflate_mm)
        for vid in ids_overlay:
            if 0 <= vid < len(pts2d):
                x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                if 0 <= x2 < W and 0 <= y2 < H: cv2.circle(img, (x2, y2), 4, RED, -1)
        # utilized (yellow)
        for vid in util_set:
            x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
            if 0 <= x2 < W and 0 <= y2 < H: cv2.circle(img, (x2, y2), 6, YELL, -1)

        # legend
        box_w, box_h = 320, 114
        overlay_img = img.copy()
        cv2.rectangle(overlay_img, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
        img = cv2.addWeighted(overlay_img, 0.35, img, 0.65, 0)
        def dot(x, y, color, r=6): cv2.circle(img, (x, y), r, color, -1)
        y0 = 26
        dot(26, y0, (0,255,0));  cv2.putText(img, "All SMPL vertices", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, (0,0,255));  cv2.putText(img, label_on_overlay, (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, (0,255,255));cv2.putText(img, f"Utilized pct≥{util_thresh_pct:.3f}% (|S|={len(util_set)})", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        cv2.putText(img, "pct_i = 100 * MI_sum_i / sum_j MI_sum_j", (18, y0+7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)

        overlay_path = os.path.join(part_out, f"{idx:04d}_{fr['split']}_overlay_{overlay_tag}_util.png")
        Image.fromarray(img).save(overlay_path)

    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(csv_path, index=False)
    print(f"[CSV/left/{part_name}] saved → {csv_path}  shape={df.shape}")

    return {
        "side": "left",
        "part": part_name,
        "total_vertices": len(ids),
        "utilized_vertices": len(util_set),
        "utilized_ids": util_set,
        "all_ids": ids,
        "csv": csv_path,
    }

# --------------------------- Main ---------------------------

def main():
    import torch

    ap = argparse.ArgumentParser(description="LEFT Arm (upper/lower/both) utilization → CSV (+optional overlays/OBJs) + LEFT-combined CSV")
    ap.add_argument("--part", choices=["upper", "lower", "both"], default="both", help="Which part to run.")
    ap.add_argument("--base", required=True, help="Folder of frames. If it has Correct/ and/or Incorrect/, labels are 1/0.")
    ap.add_argument("--out", required=True, help="Output root folder. Per-part subfolders will be created under left/.")
    ap.add_argument("--seg_json", help="Path to smpl_vert_segmentation.json.")
    ap.add_argument("--seg", dest="seg_json_alias", help="Alias for --seg_json.")

    # Explicit keys / manual IDs / derivation
    ap.add_argument("--seg_key_upper", default=None, help="Explicit path/key for LEFT UPPER arm (e.g., 'parts/leftUpperArm/verts').")
    ap.add_argument("--seg_key_lower", default=None, help="Explicit path/key for LEFT LOWER arm (e.g., 'leftForeArm').")
    ap.add_argument("--arm_ids_upper", default=None, help="Manual upper ids: '1,2,3' or a file path.")
    ap.add_argument("--arm_ids_lower", default=None, help="Manual lower ids: '1,2,3' or a file path.")
    ap.add_argument("--derive_upper_from", default=None,
                    help='Comma list to derive upper: e.g. "leftArm,leftForeArm,leftHand,leftWrist". Upper = leftArm - others.')

    ap.add_argument("--util_thresh_pct", type=float, default=0.4, help="Utilization threshold in PERCENT (≥).")
    ap.add_argument("--inflate_mm", type=float, default=0.0, help="Overlay-only inflation radius (mm).")
    ap.add_argument("--save_obj", action="store_true", help="Write per-frame OBJs.")
    ap.add_argument("--save_overlay", action="store_true", help="Write per-frame overlay PNGs.")
    args = ap.parse_args()

    seg_json_path = args.seg_json or args.seg_json_alias
    if not seg_json_path:
        raise SystemExit("Please supply --seg_json <path> (or --seg <path>).")

    start_dt = datetime.now(); t0 = time.time()
    gpu0 = nvidia_smi_snapshot()

    ensure_dir(args.out)
    with open(seg_json_path, "r") as f:
        seg = json.load(f)

    # Resolve LOWER ids
    lower_ids, lower_how = [], None
    if args.part in ("lower", "both"):
        if args.arm_ids_lower:
            txt = open(args.arm_ids_lower).read() if os.path.isfile(args.arm_ids_lower) else args.arm_ids_lower
            lower_ids = sorted(set(int(x) for x in re.findall(r"\d+", txt)))
            lower_how = "manual:--arm_ids_lower"
        else:
            lower_ids, lower_how = discover_left_lower_arm_ids(seg, explicit_key=args.seg_key_lower)
        print(f"[RESOLVE/left/lower] {len(lower_ids)} ids via {lower_how}")

    # Resolve UPPER ids
    upper_ids, upper_how = [], None
    if args.part in ("upper", "both"):
        if args.arm_ids_upper:
            txt = open(args.arm_ids_upper).read() if os.path.isfile(args.arm_ids_upper) else args.arm_ids_upper
            upper_ids = sorted(set(int(x) for x in re.findall(r"\d+", txt)))
            upper_how = "manual:--arm_ids_upper"
        else:
            try:
                upper_ids, upper_how = discover_left_upper_arm_ids(seg, explicit_key=args.seg_key_upper)
            except Exception as e:
                if args.derive_upper_from:
                    print(f"[WARN] auto-discover upper failed ({e}). Deriving from: {args.derive_upper_from}")
                    tmp_lower = lower_ids
                    if not tmp_lower and args.part == "upper":
                        try:
                            tmp_lower, _ = discover_left_lower_arm_ids(seg, explicit_key=args.seg_key_lower)
                        except Exception:
                            tmp_lower = []
                    upper_ids = derive_left_upper_ids_from(seg, args.derive_upper_from, tmp_lower)
                    if not upper_ids:
                        raise SystemExit("Failed to derive upper ids. Provide --arm_ids_upper or a valid --derive_upper_from set.")
                    upper_how = f"derived:{args.derive_upper_from}"
                else:
                    raise
        print(f"[RESOLVE/left/upper] {len(upper_ids)} ids via {upper_how}")

    summaries = []
    left_root = os.path.join(args.out, "left")

    # Run parts
    if args.part in ("upper", "both"):
        part_out = os.path.join(left_root, "upper"); ensure_dir(part_out)
        summaries.append(run_left_part("upper", seg, upper_ids, args.base, part_out,
                                       args.util_thresh_pct, args.inflate_mm,
                                       args.save_obj, args.save_overlay))
        free_cuda()
    if args.part in ("lower", "both"):
        part_out = os.path.join(left_root, "lower"); ensure_dir(part_out)
        summaries.append(run_left_part("lower", seg, lower_ids, args.base, part_out,
                                       args.util_thresh_pct, args.inflate_mm,
                                       args.save_obj, args.save_overlay))
        free_cuda()

    # LEFT-combined CSV (only if both)
    if args.part == "both":
        upper_csv = [s["csv"] for s in summaries if s["part"] == "upper"][0]
        lower_csv = [s["csv"] for s in summaries if s["part"] == "lower"][0]
        df_u = pd.read_csv(upper_csv)
        df_l = pd.read_csv(lower_csv)

        def prefixed(df, prefix):
            ren = {}
            for c in df.columns:
                if c.startswith("smpl_v"):
                    ren[c] = f"{prefix}_{c.replace('smpl_','')}"
            return df.rename(columns=ren)

        df_u = prefixed(df_u, "U")
        df_l = prefixed(df_l, "L")
        on_cols = ["frame_number"]
        if "label" in df_u.columns and "label" in df_l.columns:
            on_cols.append("label")
        df_c = pd.merge(df_u, df_l, on=on_cols, how="outer").sort_values("frame_number")
        comb_dir = os.path.join(left_root, "combined"); ensure_dir(comb_dir)
        comb_csv = os.path.join(comb_dir, "utilized_only_wide_left_combined.csv")
        df_c.to_csv(comb_csv, index=False)
        print(f"[CSV/left/combined] saved → {comb_csv}  shape={df_c.shape}")

    # Save summary
    summary_path = os.path.join(args.out, "summary.json")
    with open(summary_path, "w") as f:
        json.dump({"parts": summaries}, f, indent=2)
    print("\n==================== SUMMARY ====================")
    for s in summaries:
        print(f"LEFT-{s['part'].upper():>5}: total={s['total_vertices']}, utilized={s['utilized_vertices']}")
    print(f"Saved: {summary_path}")

    # timing & gpu
    elapsed = time.time() - t0
    end_dt = datetime.now()
    try:
        peak_mb = torch_peak_mem_mb("cuda")
    except Exception:
        peak_mb = None
    gpu1 = nvidia_smi_snapshot()

    print("\n==================== RUN STATS ====================")
    print(f"Started : {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Finished: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Elapsed : {elapsed:.2f}s")
    if peak_mb is not None: print(f"PyTorch peak CUDA memory (max_reserved): {peak_mb} MB")
    if gpu0: print(f"GPU@start: {gpu0['name']} | {gpu0['mem_used_MB']}/{gpu0['mem_total_MB']} MB | util {gpu0['util_pct']}%")
    if gpu1: print(f"GPU@end  : {gpu1['name']} | {gpu1['mem_used_MB']}/{gpu1['mem_total_MB']} MB | util {gpu1['util_pct']}%")
    print("==================================================")

if __name__ == "__main__":
    # Tip: you can set env var to reduce CUDA fragmentation:
    #   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    # and optionally reduce detector size in your Detectron2 cfg if needed.
    import re
    main()
