#!/usr/bin/env python3
"""
Right Arm (UPPER / LOWER / BOTH) → SMPL utilization → CSV (+ overlays + OBJs) + COMBINED CSV + COMBINED OVERLAYS

Adds combined overlays in <out>/combined/overlays when --part both:
  {idx:04d}_{split}_overlay_rightArm_combined.png

Colors:
  - All SMPL verts:       Green
  - Upper arm (baseline): Red
  - Upper utilized:       Yellow
  - Lower arm (baseline): Blue
  - Lower utilized:       Cyan
"""
import os, re, json, ast, argparse, time, subprocess, shutil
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

from mesh_estimator import HumanMeshEstimator


# --------------------------- Helpers ---------------------------
def ensure_dir(p: str): os.makedirs(p, exist_ok=True)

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

# ----------------- Discovery (Upper / Lower) -----------------
def _score_path_upper(path):
    toks = _lower_tokens(path)
    score = 0
    if "arm" in toks: score += 2
    if "right" in toks: score += 3
    if "upper" in toks or "bicep" in toks or "shoulder" in toks: score += 3
    if "lower" in toks or "forearm" in toks or "hand" in toks or "wrist" in toks: score -= 5
    if "left" in toks or toks == {"l"}: score -= 5
    return score

def _score_path_lower(path):
    toks = _lower_tokens(path)
    score = 0
    if "arm" in toks or "forearm" in toks: score += 2
    if "right" in toks: score += 3
    if "lower" in toks or "forearm" in toks or "elbow" in toks: score += 3
    if "upper" in toks or "shoulder" in toks or "hand" in toks or "wrist" in toks: score -= 5
    if "left" in toks or toks == {"l"}: score -= 5
    return score

def discover_right_upper_arm_ids(seg, explicit_key=None):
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
                    if ("arm" in toks) and ("right" in toks) and ("upper" in toks):
                        target_id = int(class_id)
                        idxs = [i for i, lab in enumerate(labels) if lab == target_id]
                        if len(idxs) >= 20:
                            return sorted(set(idxs)), f"label_array:{p} map {q} '{name}'=={target_id}"
    # heuristic
    scored = []
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            sc = _score_path_upper(p)
            if sc >= 4: scored.append((sc, p, v))
    if scored:
        scored.sort(reverse=True)
        sc, p, v = scored[0]
        return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"
    # loose
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            toks = _lower_tokens(p)
            if ("arm" in toks) and ("right" in toks):
                return sorted(set(_as_int_list_any(v))), f"loose:{p}"
    raise ValueError("Could not auto-discover RIGHT UPPER ARM ids.")

def discover_right_lower_arm_ids(seg, explicit_key=None):
    if explicit_key:
        return sorted(set(_ids_from_path(seg, explicit_key))), f"explicit:{explicit_key}"
    # synonyms BFS
    synonyms = [
        "rightForeArm", "right_forearm", "right-forearm",
        "rightLowerArm", "right_lower_arm", "right-lower-arm",
        "forearm_right", "r_forearm", "fore_arm_right",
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
                    if ("right" in toks) and ("forearm" in toks or ("lower" in toks and "arm" in toks)):
                        target_id = int(class_id)
                        idxs = [i for i, lab in enumerate(labels) if lab == target_id]
                        if len(idxs) >= 20:
                            return sorted(set(idxs)), f"label_array:{p} map {q} '{name}'=={target_id}"
    # heuristic
    scored = []
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            sc = _score_path_lower(p)
            if sc >= 4: scored.append((sc, p, v))
    if scored:
        scored.sort(reverse=True)
        sc, p, v = scored[0]
        return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"
    # loose
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            toks = _lower_tokens(p)
            if ("right" in toks) and ("forearm" in toks or ("lower" in toks and "arm" in toks)):
                return sorted(set(_as_int_list_any(v))), f"loose:{p}"
    raise ValueError("Could not auto-discover RIGHT LOWER ARM ids.")

def derive_upper_ids_from(seg: dict, names_csv: str, lower_ids: List[int]) -> List[int]:
    names = [n.strip() for n in names_csv.split(",") if n.strip()]
    pools: Dict[str, set] = {}
    for n in names:
        pools[n] = set(_ids_from_name(seg, n))
    rightArm     = pools.get("rightArm", set())
    rightForeArm = pools.get("rightForeArm", set())
    rightHand    = pools.get("rightHand", set())
    rightWrist   = pools.get("rightWrist", set())
    upper = rightArm - rightForeArm - rightHand - rightWrist
    if not upper and not rightArm:
        union = set()
        for path, val in _walk_json(seg):
            low = path.lower()
            if ("right" in low and "arm" in low):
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

# --------------------------- Core runner per part ---------------------------
def run_part(part_name: str,
             seg: Dict[str, Any],
             ids: List[int],
             base_dir: str,
             part_out: str,
             util_thresh_pct: float,
             inflate_mm: float,
             save_obj: bool,
             save_overlay: bool) -> Dict[str, Any]:
    label_on_overlay = "Right upper arm" if part_name == "upper" else "Right lower arm"
    overlay_tag = "rightUpperArm" if part_name == "upper" else "rightLowerArm"

    print(f"[SEG/{part_name}] Vertex count: {len(ids)}")

    import torch
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.model.to(device)

    frames = list_images(base_dir)
    if not frames:
        raise SystemExit(f"No images found under: {base_dir}")
    print(f"[INFO/{part_name}] Frames: {len(frames)}")

    frame_store = []
    prev_by_split = {"correct": None, "incorrect": None, "base": None}
    MI_sum = {vid: 0.0 for vid in ids}

    for idx, (img_path, label, split, fname) in enumerate(frames):
        print(f"\n[Pass1/{part_name}: {idx}] {split}/{fname} (label={label})")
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
    print(f"\n[UTIL/{part_name}] thresh={util_thresh_pct:.3f}% → utilized {len(util_set)}/{len(ids)}")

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

    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    YELLOW = (0, 255, 255)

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

        if verts is None:
            continue

        if save_obj:
            arm_obj_path = os.path.join(part_out, "obj_arm", f"{idx:04d}_{split}_arm_only.obj")
            with open(arm_obj_path, "w") as f:
                f.write(f"# {label_on_overlay} all vertices (points)\n")
                for vid in ids:
                    x, y, z = verts[vid]; f.write(f"v {x} {y} {z}\n")
            util_obj_path = os.path.join(part_out, "obj_util", f"{idx:04d}_{split}_arm_utilized.obj")
            with open(util_obj_path, "w") as f:
                f.write(f"# {label_on_overlay} UTILIZED vertices (points)\n")
                for vid in util_set:
                    x, y, z = verts[vid]; f.write(f"v {x} {y} {z}\n")

        if save_overlay:
            cam_trans, cam_int, img = fr["cam_trans"], fr["cam_int"], fr["rendered"]
            H, W = img.shape[:2]
            pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)

            for xy in pts2d:
                x2, y2 = int(xy[0]), int(xy[1])
                if 0 <= x2 < W and 0 <= y2 < H: cv2.circle(img, (x2, y2), 1, GREEN, -1)

            ids_overlay = inflate_for_overlay(verts, ids, inflate_mm)
            for vid in ids_overlay:
                if 0 <= vid < len(pts2d):
                    x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                    if 0 <= x2 < W and 0 <= y2 < H: cv2.circle(img, (x2, y2), 4, RED, -1)

            for vid in util_set:
                x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                if 0 <= x2 < W and 0 <= y2 < H: cv2.circle(img, (x2, y2), 6, YELLOW, -1)

            box_w, box_h = 320, 114
            overlay_img = img.copy()
            cv2.rectangle(overlay_img, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
            img = cv2.addWeighted(overlay_img, 0.35, img, 0.65, 0)

            def dot(x, y, color, r=6): cv2.circle(img, (x, y), r, color, -1)
            y0 = 26
            dot(26, y0, (0,255,0));  cv2.putText(img, "All SMPL vertices", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            y0 += 22
            dot(26, y0, (0,0,255));  cv2.putText(img, label_on_overlay, (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            y0 += 22
            dot(26, y0, (0,255,255));cv2.putText(img, f"Utilized pct≥{util_thresh_pct:.3f}% (|S|={len(util_set)})", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            y0 += 22
            cv2.putText(img, "pct_i = 100 * MI_sum_i / sum_j MI_sum_j", (18, y0+7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1, cv2.LINE_AA)

            overlay_path = os.path.join(part_out, f"{idx:04d}_{split}_overlay_{overlay_tag}_util.png")
            Image.fromarray(img).save(overlay_path)

    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(csv_path, index=False)
    print(f"[CSV/{part_name}] saved → {csv_path}  shape={df.shape}")

    return {
        "part": part_name,
        "total_vertices": len(ids),
        "utilized_vertices": len(util_set),
        "utilized_ids": util_set,
        "all_ids": ids,
        "csv": csv_path
    }

# -------- Combined overlays (run once, reuse ids & utilized sets) --------
def generate_combined_overlays(base_dir: str,
                               out_dir: str,
                               upper_ids: List[int],
                               lower_ids: List[int],
                               util_upper: List[int],
                               util_lower: List[int],
                               inflate_mm: float):
    print("\n[COMBINED] Generating combined overlays...")
    ensure_dir(out_dir)
    overlays_dir = os.path.join(out_dir, "overlays")
    ensure_dir(overlays_dir)

    # Colors
    GREEN = (0, 255, 0)   # all verts
    RED   = (0,   0, 255) # upper baseline
    YELL  = (0, 255, 255) # upper utilized
    BLUE  = (255, 0,   0) # lower baseline
    CYAN  = (255,255,  0) # lower utilized

    import torch
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.model.to(device)

    frames = list_images(base_dir)
    for idx, (img_path, label, split, fname) in enumerate(frames):
        print(f"[COMBINED] frame {idx}: {split}/{fname}")
        result = estimator.run_single_image(img_path)
        if result is None:
            print("  → No person; skipping overlay.")
            continue

        verts = result["vertices"][0].detach().cpu().numpy()
        cam_trans = result["cam_trans"][0].detach().cpu().numpy()
        cam_int = result["cam_int"]
        img = np.array(result["rendered_img"])
        if img.ndim == 4: img = img.squeeze(0)
        img = np.clip(img, 0, 255).astype(np.uint8)

        pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)
        H, W = img.shape[:2]

        # all verts (green)
        for xy in pts2d:
            x2, y2 = int(xy[0]), int(xy[1])
            if 0 <= x2 < W and 0 <= y2 < H:
                cv2.circle(img, (x2, y2), 1, GREEN, -1)

        # Inflate (optional) for visibility
        def inflate(ids): return inflate_for_overlay(verts, ids, inflate_mm)

        # upper baseline (red)
        for vid in inflate(upper_ids):
            if 0 <= vid < len(pts2d):
                x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), 3, RED, -1)

        # lower baseline (blue)
        for vid in inflate(lower_ids):
            if 0 <= vid < len(pts2d):
                x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), 3, BLUE, -1)

        # upper utilized (yellow)
        for vid in util_upper:
            x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
            if 0 <= x2 < W and 0 <= y2 < H:
                cv2.circle(img, (x2, y2), 6, YELL, -1)

        # lower utilized (cyan)
        for vid in util_lower:
            x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
            if 0 <= x2 < W and 0 <= y2 < H:
                cv2.circle(img, (x2, y2), 6, CYAN, -1)

        # legend
        box_w, box_h = 360, 150
        overlay_img = img.copy()
        cv2.rectangle(overlay_img, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
        img = cv2.addWeighted(overlay_img, 0.35, img, 0.65, 0)
        def dot(x, y, color, r=6): cv2.circle(img, (x, y), r, color, -1)
        y0 = 26
        dot(26, y0, GREEN); cv2.putText(img, "All SMPL vertices", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, RED);   cv2.putText(img, "Right UPPER arm (baseline)", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, BLUE);  cv2.putText(img, "Right LOWER arm (baseline)", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, YELL);  cv2.putText(img, f"UPPER utilized (|S|={len(util_upper)})", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, CYAN);  cv2.putText(img, f"LOWER utilized (|S|={len(util_lower)})", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        cv2.putText(img, "pct_i = 100 * MI_sum_i / sum_j MI_sum_j", (18, y0+7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)

        out_path = os.path.join(overlays_dir, f"{idx:04d}_{split}_overlay_rightArm_combined.png")
        Image.fromarray(img).save(out_path)
        print(f"  → {out_path}")

# --------------------------- Main ---------------------------
def main():
    import torch

    ap = argparse.ArgumentParser(description="Right Arm (upper/lower/both) utilization → CSV + overlays + OBJs + COMBINED CSV + COMBINED OVERLAYS")
    ap.add_argument("--part", choices=["upper", "lower", "both"], default="both", help="Which part to run.")
    ap.add_argument("--base", required=True, help="Folder of frames. If it has Correct/ and/or Incorrect/, labels are 1/0 (train-style).")
    ap.add_argument("--out", required=True, help="Output root folder. Per-part subfolders will be created.")
    ap.add_argument("--seg_json", help="Path to smpl_vert_segmentation.json.")
    ap.add_argument("--seg", dest="seg_json_alias", help="Alias for --seg_json.")

    # Explicit keys / manual IDs / derivation
    ap.add_argument("--seg_key_upper", default=None, help="Explicit path/key for RIGHT UPPER arm (e.g., 'parts/rightUpperArm/verts').")
    ap.add_argument("--seg_key_lower", default=None, help="Explicit path/key for RIGHT LOWER arm (e.g., 'rightForeArm').")
    ap.add_argument("--arm_ids_upper", default=None, help="Manual upper ids: '1,2,3' or a file path.")
    ap.add_argument("--arm_ids_lower", default=None, help="Manual lower ids: '1,2,3' or a file path.")
    ap.add_argument("--derive_upper_from", default=None,
                    help='Comma list to derive upper: e.g. "rightArm,rightForeArm,rightHand,rightWrist". Upper = rightArm - others.')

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
            lower_ids, lower_how = discover_right_lower_arm_ids(seg, explicit_key=args.seg_key_lower)
        print(f"[RESOLVE/lower] {len(lower_ids)} ids via {lower_how}")

    # Resolve UPPER ids
    upper_ids, upper_how = [], None
    if args.part in ("upper", "both"):
        if args.arm_ids_upper:
            txt = open(args.arm_ids_upper).read() if os.path.isfile(args.arm_ids_upper) else args.arm_ids_upper
            upper_ids = sorted(set(int(x) for x in re.findall(r"\d+", txt)))
            upper_how = "manual:--arm_ids_upper"
        else:
            try:
                upper_ids, upper_how = discover_right_upper_arm_ids(seg, explicit_key=args.seg_key_upper)
            except Exception as e:
                if args.derive_upper_from:
                    print(f"[WARN] auto-discover upper failed ({e}). Deriving from: {args.derive_upper_from}")
                    tmp_lower = lower_ids
                    if not tmp_lower and args.part == "upper":
                        try:
                            tmp_lower, _ = discover_right_lower_arm_ids(seg, explicit_key=args.seg_key_lower)
                        except Exception:
                            tmp_lower = []
                    upper_ids = derive_upper_ids_from(seg, args.derive_upper_from, tmp_lower)
                    if not upper_ids:
                        raise SystemExit("Failed to derive upper ids. Provide --arm_ids_upper or a valid --derive_upper_from set.")
                    upper_how = f"derived:{args.derive_upper_from}"
                else:
                    raise
        print(f"[RESOLVE/upper] {len(upper_ids)} ids via {upper_how}")

    summaries = []

    # Run parts
    if args.part in ("upper", "both"):
        part_out = os.path.join(args.out, "upper")
        summaries.append(run_part("upper", seg, upper_ids, args.base, part_out,
                                  args.util_thresh_pct, args.inflate_mm,
                                  args.save_obj, args.save_overlay))
    if args.part in ("lower", "both"):
        part_out = os.path.join(args.out, "lower")
        summaries.append(run_part("lower", seg, lower_ids, args.base, part_out,
                                  args.util_thresh_pct, args.inflate_mm,
                                  args.save_obj, args.save_overlay))

    # Combined CSV + Overlays (only if both)
    if args.part == "both":
        # CSV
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
        comb_dir = os.path.join(args.out, "combined"); ensure_dir(comb_dir)
        comb_csv = os.path.join(comb_dir, "utilized_only_wide_combined.csv")
        df_c.to_csv(comb_csv, index=False)
        print(f"[CSV/combined] saved → {comb_csv}  shape={df_c.shape}")

        # OVERLAYS
        util_upper = [int(v) for s in summaries if s["part"]=="upper" for v in s["utilized_ids"]]
        util_lower = [int(v) for s in summaries if s["part"]=="lower" for v in s["utilized_ids"]]
        all_upper  = [int(v) for v in upper_ids]
        all_lower  = [int(v) for v in lower_ids]
        generate_combined_overlays(args.base, comb_dir, all_upper, all_lower, util_upper, util_lower, args.inflate_mm)

    # Save combined summary
    summary_path = os.path.join(args.out, "summary.json")
    with open(summary_path, "w") as f:
        json.dump({"parts": summaries}, f, indent=2)
    print("\n==================== SUMMARY ====================")
    for s in summaries:
        print(f"{s['part'].upper():>5}: total={s['total_vertices']}, utilized={s['utilized_vertices']}")
    print(f"Saved: {summary_path}")

    elapsed = time.time() - t0
    end_dt = datetime.now()
    try:
        peak_mb = torch_peak_mem_mb(getattr(torch, "device", "cuda"))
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
    import re
    main()
