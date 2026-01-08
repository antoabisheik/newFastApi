#!/usr/bin/env python3
"""
Bilateral Arms (LEFT+RIGHT × UPPER+LOWER) → SMPL utilization
Per-part CSV (+ optional OBJs). Bilateral combined overlays (meshes + utilized only).

What you get
------------
- Per side/part:
  out/<side>/<part>/utilized_only_wide.csv
  out/<side>/<part>/utilized_ids.txt
  out/<side>/<part>/utilized_pct.json
  out/<side>/<part>/obj_arm/*.obj         (only if --save_obj)
  out/<side>/<part>/obj_util/*.obj        (only if --save_obj)

- One bilateral overlay set (both sides, upper+lower, baseline + utilized):
  out/combined_bilateral/overlays/{0000..}_overlay_bilateral_arms.png

Notes
-----
- Utilization: pct_i = 100 * MI_sum_i / sum_j(MI_sum_j)
- A vertex is considered utilized if pct_i >= --util_thresh_pct (PERCENT).
- Base frames folder may be flat or train-style (Correct/ and/or Incorrect/).
- We do NOT write per-part overlays (as requested). Only the bilateral combined overlays.
"""

import os, re, json, ast, argparse, time, subprocess, shutil
from datetime import datetime
from typing import Tuple, List, Dict, Any, Optional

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

# Your SMPL estimator (same one you already use)
from mesh_estimator import HumanMeshEstimator


# --------------------------- Small utils ---------------------------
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
    # BFS search by exact key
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


# ----------------- Side-aware discovery -----------------
TOK_SIDE = {
    "right": {"right", "r", "rt"},
    "left":  {"left", "l", "lt"}
}

SYN_LOWER = {
    "right": ["rightForeArm","right_forearm","right-forearm","rightLowerArm","right_lower_arm","right-lower-arm","forearm_right","r_forearm","fore_arm_right"],
    "left":  ["leftForeArm","left_forearm","left-forearm","leftLowerArm","left_lower_arm","left-lower-arm","forearm_left","l_forearm","fore_arm_left"]
}

def _score_path(side: str, part: str, path: str) -> int:
    toks = _lower_tokens(path)
    score = 0
    if TOK_SIDE[side] & toks: score += 3
    if part == "upper":
        if "arm" in toks: score += 2
        if ("upper" in toks) or ("bicep" in toks) or ("shoulder" in toks): score += 3
        if "lower" in toks or "forearm" in toks or "hand" in toks or "wrist" in toks: score -= 5
    else:
        if ("arm" in toks) or ("forearm" in toks): score += 2
        if ("lower" in toks) or ("forearm" in toks) or ("elbow" in toks): score += 3
        if "upper" in toks or "shoulder" in toks or "hand" in toks or "wrist" in toks: score -= 5
    opp = "left" if side == "right" else "right"
    if (TOK_SIDE[opp] & toks): score -= 5
    return score

def discover_arm_ids(seg: dict, side: str, part: str, explicit_key: Optional[str] = None) -> tuple[List[int], str]:
    if explicit_key:
        return sorted(set(_ids_from_path(seg, explicit_key))), f"explicit:{explicit_key}"

    cands = _list_candidate_paths(seg)

    # label-array + class-id map
    for p, obj in cands:
        if isinstance(obj, dict) and obj.get("label_array"):
            labels = obj["data"]
            for q, val in _walk_json(seg):
                if not isinstance(val, dict): continue
                items = [(k, v) for k, v in val.items() if isinstance(k, str) and isinstance(v, (int, np.integer))]
                if len(items) < 3: continue
                for name, class_id in items:
                    toks = _lower_tokens(name)
                    if not (TOK_SIDE[side] & toks): 
                        continue
                    if part == "upper" and ("arm" in toks) and ("upper" in toks):
                        tid = int(class_id)
                        idxs = [i for i, lab in enumerate(labels) if lab == tid]
                        if len(idxs) >= 20: 
                            return sorted(set(idxs)), f"label_array:{p} map {q} '{name}'=={tid}"
                    if part == "lower" and (("forearm" in toks) or ("lower" in toks and "arm" in toks)):
                        tid = int(class_id)
                        idxs = [i for i, lab in enumerate(labels) if lab == tid]
                        if len(idxs) >= 20: 
                            return sorted(set(idxs)), f"label_array:{p} map {q} '{name}'=={tid}"

    # synonyms (lower)
    if part == "lower":
        stack = [(None, seg)]
        while stack:
            path, node = stack.pop(0)
            if isinstance(node, dict):
                for key in SYN_LOWER[side]:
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
                    if isinstance(v, (dict, list)): stack.append((f"{path}/{k}" if path else k, v))
            elif isinstance(node, list) and len(node) < 200:
                for i, v in enumerate(node):
                    if isinstance(v, (dict, list)): stack.append((f"{path}[{i}]" if path else f"[{i}]", v))

    # heuristic
    scored = []
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            sc = _score_path(side, part, p)
            if sc >= 4: scored.append((sc, p, v))
    if scored:
        scored.sort(reverse=True)
        sc, p, v = scored[0]
        return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"

    # loose
    for p, v in cands:
        if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
            toks = _lower_tokens(p)
            if (TOK_SIDE[side] & toks) and (
                (part == "upper" and "arm" in toks) or
                (part == "lower" and ("forearm" in toks or ("lower" in toks and "arm" in toks)))
            ):
                return sorted(set(_as_int_list_any(v))), f"loose:{p}"

    raise ValueError(f"Could not auto-discover {side.upper()} {part.upper()} ARM ids.")

def derive_upper_ids_from_side(seg: dict, side: str, lower_ids: List[int]) -> List[int]:
    """
    Default derivation if explicit key missing:
      Upper(side) = sideArm − sideForeArm − sideHand − sideWrist
    """
    prefix = "right" if side == "right" else "left"
    names = [f"{prefix}Arm", f"{prefix}ForeArm", f"{prefix}Hand", f"{prefix}Wrist"]
    pools: Dict[str, set] = {}
    for n in names:
        pools[n] = set(_ids_from_name(seg, n))
    sideArm     = pools.get(f"{prefix}Arm", set())
    sideForeArm = pools.get(f"{prefix}ForeArm", set())
    sideHand    = pools.get(f"{prefix}Hand", set())
    sideWrist   = pools.get(f"{prefix}Wrist", set())
    upper = sideArm - sideForeArm - sideHand - sideWrist
    if not upper and not sideArm:
        # permissive fallback
        union = set()
        for path, val in _walk_json(seg):
            low = path.lower()
            if (prefix in low and "arm" in low):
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


# --------------------------- Core runner per side/part ---------------------------
def run_side_part(side: str,
                  part: str,
                  seg: Dict[str, Any],
                  ids: List[int],
                  base_dir: str,
                  part_out: str,
                  util_thresh_pct: float,
                  inflate_mm: float,
                  save_obj: bool,
                  save_overlay: bool = False) -> Dict[str, Any]:
    """
    Compute MI-based utilization and save CSV (+ optional OBJs).
    We skip per-part overlays by default (save_overlay=False) per requirements.
    """
    label_on_overlay = f"{side.capitalize()} {part} arm"
    print(f"[SEG/{side}/{part}] Vertex count: {len(ids)}")

    import torch
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.model.to(device)

    frames = list_images(base_dir)
    if not frames:
        raise SystemExit(f"No images found under: {base_dir}")
    print(f"[INFO/{side}/{part}] Frames: {len(frames)}")

    frame_store = []
    prev_by_split = {"correct": None, "incorrect": None, "base": None}
    MI_sum = {vid: 0.0 for vid in ids}

    for idx, (img_path, label, split, fname) in enumerate(frames):
        print(f"\n[Pass1/{side}/{part}: {idx}] {split}/{fname} (label={label})")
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
    print(f"\n[UTIL/{side}/{part}] thresh={util_thresh_pct:.3f}% → utilized {len(util_set)}/{len(ids)}")

    ensure_dir(part_out)
    if save_obj:
        ensure_dir(os.path.join(part_out, "obj_arm"))
        ensure_dir(os.path.join(part_out, "obj_util"))

    csv_path = os.path.join(part_out, "utilized_only_wide.csv")
    ids_txt = os.path.join(part_out, "utilized_ids.txt")
    pct_json = os.path.join(part_out, "utilized_pct.json")

    # Save ids & pct
    with open(ids_txt, "w") as f:
        f.write("\n".join(str(v) for v in util_set))
    with open(pct_json, "w") as f:
        json.dump({str(k): util_pct[k] for k in util_set}, f, indent=2)

    # Build CSV (frame_number, smpl_v<ID>..., label)
    cols = ["frame_number"] + [f"smpl_v{vid}" for vid in util_set] + ["label"]
    rows = []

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

        # NOTE: per-part overlays intentionally skipped (save_overlay=False)

    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(csv_path, index=False)
    print(f"[CSV/{side}/{part}] saved → {csv_path}  shape={df.shape}")

    return {
        "side": side,
        "part": part,
        "total_vertices": len(ids),
        "utilized_vertices": len(util_set),
        "utilized_ids": util_set,
        "all_ids": ids,
        "csv": csv_path
    }


# -------- Bilateral combined overlays (both sides, upper+lower) --------
def generate_bilateral_overlays(base_dir: str,
                                out_dir: str,
                                ids_RU: List[int], ids_RL: List[int], ids_LU: List[int], ids_LL: List[int],
                                util_RU: List[int], util_RL: List[int], util_LU: List[int], util_LL: List[int],
                                inflate_mm: float):
    print("\n[BILATERAL] Generating overlays for LEFT+RIGHT (upper+lower)...")
    ensure_dir(out_dir)
    overlays_dir = os.path.join(out_dir, "overlays")
    ensure_dir(overlays_dir)

    # Colors
    GREEN = (0,255,0)      # All verts
    # Right baselines:
    R_RED = (0,0,255)      # Right Upper baseline
    R_BLUE = (255,0,0)     # Right Lower baseline
    # Right utilized:
    R_YELL = (0,255,255)   # Right Upper utilized
    R_CYAN = (255,255,0)   # Right Lower utilized
    # Left baselines:
    L_MAG  = (255,0,255)   # Left Upper baseline
    L_ORNG = (0,165,255)   # Left Lower baseline (orange)
    # Left utilized:
    L_YELL = (0,200,200)
    L_CYAN = (200,255,0)

    import torch
    estimator = HumanMeshEstimator()
    estimator.model.eval()
    device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    estimator.model.to(device)

    frames = list_images(base_dir)
    for idx, (img_path, label, split, fname) in enumerate(frames):
        print(f"[BILATERAL] frame {idx}: {split}/{fname}")
        result = estimator.run_single_image(img_path)
        if result is None:
            print("  → No person; skipping.")
            continue

        verts = result["vertices"][0].detach().cpu().numpy()
        cam_trans = result["cam_trans"][0].detach().cpu().numpy()
        cam_int = result["cam_int"]
        img = np.array(result["rendered_img"])
        if img.ndim == 4: img = img.squeeze(0)
        img = np.clip(img, 0, 255).astype(np.uint8)

        pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)
        H, W = img.shape[:2]

        # all verts
        for xy in pts2d:
            x2, y2 = int(xy[0]), int(xy[1])
            if 0 <= x2 < W and 0 <= y2 < H:
                cv2.circle(img, (x2, y2), 1, GREEN, -1)

        def draw_ids(ids, color, r):
            ids2 = inflate_for_overlay(verts, ids, inflate_mm)
            for vid in ids2:
                if 0 <= vid < len(pts2d):
                    x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                    if 0 <= x2 < W and 0 <= y2 < H:
                        cv2.circle(img, (x2, y2), r, color, -1)

        def draw_util(ids, color, r):
            for vid in ids:
                x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
                if 0 <= x2 < W and 0 <= y2 < H:
                    cv2.circle(img, (x2, y2), r, color, -1)

        # Baselines
        draw_ids(ids_RU, R_RED, 3)
        draw_ids(ids_RL, R_BLUE, 3)
        draw_ids(ids_LU, L_MAG, 3)
        draw_ids(ids_LL, L_ORNG, 3)

        # Utilized
        draw_util(util_RU, R_YELL, 6)
        draw_util(util_RL, R_CYAN, 6)
        draw_util(util_LU, L_YELL, 6)
        draw_util(util_LL, L_CYAN, 6)

        # legend
        box_w, box_h = 480, 210
        overlay_img = img.copy()
        cv2.rectangle(overlay_img, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
        img = cv2.addWeighted(overlay_img, 0.35, img, 0.65, 0)
        def dot(x, y, color, r=6): cv2.circle(img, (x, y), r, color, -1)
        y0 = 26
        dot(26, y0, GREEN); cv2.putText(img, "All SMPL vertices", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, R_RED); cv2.putText(img, "RIGHT Upper baseline", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, R_BLUE); cv2.putText(img, "RIGHT Lower baseline", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, L_MAG); cv2.putText(img, "LEFT  Upper baseline", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, L_ORNG); cv2.putText(img, "LEFT  Lower baseline", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, R_YELL); cv2.putText(img, f"RIGHT Upper utilized (|S|={len(util_RU)})", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, R_CYAN); cv2.putText(img, f"RIGHT Lower utilized (|S|={len(util_RL)})", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, L_YELL); cv2.putText(img, f"LEFT  Upper utilized (|S|={len(util_LU)})", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y0 += 22
        dot(26, y0, L_CYAN); cv2.putText(img, f"LEFT  Lower utilized (|S|={len(util_LL)})", (44, y0+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        out_path = os.path.join(overlays_dir, f"{idx:04d}_{split}_overlay_bilateral_arms.png")
        Image.fromarray(img).save(out_path)
        print(f"  → {out_path}")


# --------------------------- Main ---------------------------
def main():
    import torch

    ap = argparse.ArgumentParser(description="Bilateral Arms utilization → per-part CSV (+OBJs), + bilateral overlays")
    ap.add_argument("--sides", choices=["right","left","both"], default="both", help="Which side(s) to run.")
    ap.add_argument("--part", choices=["upper", "lower", "both"], default="both", help="Which part(s) to run.")
    ap.add_argument("--base", required=True, help="Folder of frames. If it has Correct/ and/or Incorrect/, labels are 1/0.")
    ap.add_argument("--out", required=True, help="Output root folder.")
    ap.add_argument("--seg_json", help="Path to smpl_vert_segmentation.json.")
    ap.add_argument("--seg", dest="seg_json_alias", help="Alias for --seg_json.")

    # Optional explicit keys and manual IDs per side/part
    ap.add_argument("--seg_key_upper_right", default=None, help="Explicit path for RIGHT UPPER, e.g. 'parts/rightUpperArm/verts'")
    ap.add_argument("--seg_key_lower_right", default=None, help="Explicit path for RIGHT LOWER, e.g. 'parts/rightForeArm/verts'")
    ap.add_argument("--seg_key_upper_left",  default=None, help="Explicit path for LEFT  UPPER, e.g. 'parts/leftUpperArm/verts'")
    ap.add_argument("--seg_key_lower_left",  default=None, help="Explicit path for LEFT  LOWER, e.g. 'parts/leftForeArm/verts'")

    ap.add_argument("--arm_ids_upper_right", default=None, help="Manual RIGHT upper ids: '1,2,3' or a file path.")
    ap.add_argument("--arm_ids_lower_right", default=None, help="Manual RIGHT lower ids: '1,2,3' or a file path.")
    ap.add_argument("--arm_ids_upper_left",  default=None, help="Manual LEFT  upper ids: '1,2,3' or a file path.")
    ap.add_argument("--arm_ids_lower_left",  default=None, help="Manual LEFT  lower ids: '1,2,3' or a file path.")

    ap.add_argument("--util_thresh_pct", type=float, default=0.4, help="Utilization threshold in PERCENT (≥).")
    ap.add_argument("--inflate_mm", type=float, default=0.0, help="Overlay-only inflation radius (mm).")
    ap.add_argument("--save_obj", action="store_true", help="Write per-frame OBJs (points) for each side/part.")
    args = ap.parse_args()

    seg_json_path = args.seg_json or args.seg_json_alias
    if not seg_json_path:
        raise SystemExit("Please supply --seg_json <path> (or --seg <path>).")

    start_dt = datetime.now(); t0 = time.time()
    gpu0 = nvidia_smi_snapshot()

    ensure_dir(args.out)
    with open(seg_json_path, "r") as f:
        seg = json.load(f)

    sides_to_run = ["right","left"] if args.sides == "both" else [args.sides]
    parts_to_run = ["upper","lower"] if args.part == "both" else [args.part]

    # helpers to read manual ids
    def _manual_ids(val: Optional[str]) -> List[int]:
        if not val: return []
        txt = open(val).read() if os.path.isfile(val) else val
        return sorted(set(int(x) for x in re.findall(r"\d+", txt)))

    key_map = {
        ("right","upper"): args.seg_key_upper_right,
        ("right","lower"): args.seg_key_lower_right,
        ("left","upper"):  args.seg_key_upper_left,
        ("left","lower"):  args.seg_key_lower_left,
    }
    man_map = {
        ("right","upper"): args.arm_ids_upper_right,
        ("right","lower"): args.arm_ids_lower_right,
        ("left","upper"):  args.arm_ids_upper_left,
        ("left","lower"):  args.arm_ids_lower_left,
    }

    summaries = []
    ids_map: Dict[tuple, List[int]] = {}
    util_map: Dict[tuple, List[int]] = {}

    # Resolve & run
    for side in sides_to_run:
        # resolve LOWER first (helps if we derive UPPER)
        order = ["lower","upper"] if "upper" in parts_to_run and "lower" in parts_to_run else parts_to_run
        cached_lower: List[int] = []
        for part in order:
            if part not in parts_to_run: 
                continue
            explicit = key_map[(side, part)]
            man = _manual_ids(man_map[(side, part)])

            if man:
                ids = man
                how = "manual"
            else:
                if part == "upper":
                    # try explicit or discover; if fail, derive from sideArm - rest
                    try:
                        ids, how = discover_arm_ids(seg, side, part, explicit_key=explicit)
                    except Exception as e:
                        print(f"[WARN] auto-discover {side}/{part} failed ({e}). Trying derivation.")
                        lower_for_side = cached_lower if cached_lower else []
                        ids = derive_upper_ids_from_side(seg, side, lower_for_side)
                        if not ids:
                            raise SystemExit(f"Failed to resolve {side}/{part} ids; provide --seg_key_* or --arm_ids_*")
                        how = "derived"
                else:
                    ids, how = discover_arm_ids(seg, side, part, explicit_key=explicit)

            print(f"[RESOLVE/{side}/{part}] {len(ids)} ids via {how}")

            part_out = os.path.join(args.out, side, part)
            ensure_dir(part_out)

            s = run_side_part(side, part, seg, ids, args.base, part_out,
                              args.util_thresh_pct, args.inflate_mm,
                              args.save_obj, save_overlay=False)
            summaries.append(s)
            ids_map[(side,part)]  = s["all_ids"]
            util_map[(side,part)] = s["utilized_ids"]

            if part == "lower":
                cached_lower = ids

    # Bilateral overlays only if both sides & both parts ran
    if set(sides_to_run) == {"right","left"} and set(parts_to_run) == {"upper","lower"}:
        comb_dir = os.path.join(args.out, "combined_bilateral")
        generate_bilateral_overlays(
            base_dir=args.base, out_dir=comb_dir,
            ids_RU=ids_map[("right","upper")], ids_RL=ids_map[("right","lower")],
            ids_LU=ids_map[("left","upper")],  ids_LL=ids_map[("left","lower")],
            util_RU=util_map[("right","upper")], util_RL=util_map[("right","lower")],
            util_LU=util_map[("left","upper")],  util_LL=util_map[("left","lower")],
            inflate_mm=args.inflate_mm
        )
    else:
        print("[INFO] Bilateral overlays skipped (need --sides both AND --part both).")

    # Save summary
    summary_path = os.path.join(args.out, "summary.json")
    with open(summary_path, "w") as f:
        json.dump({"parts": summaries}, f, indent=2)
    print("\n==================== SUMMARY ====================")
    for s in summaries:
        print(f"{s['side'].upper():>5} / {s['part'].upper():>5}: total={s['total_vertices']}, utilized={s['utilized_vertices']}")
    print(f"Saved: {summary_path}")

    # timing & gpu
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
