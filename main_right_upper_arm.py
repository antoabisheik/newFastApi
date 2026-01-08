# #!/usr/bin/env python3
# import os, re, json, ast, argparse
# import numpy as np
# import pandas as pd
# import cv2
# from PIL import Image

# # Optional neighbor inflation
# try:
#     from scipy.spatial import cKDTree as KDTree
#     _HAS_SCIPY = True
# except Exception:
#     _HAS_SCIPY = False

# from mesh_estimator import HumanMeshEstimator


# # ---------------------------
# # Helpers
# # ---------------------------
# def ensure_dir(p): os.makedirs(p, exist_ok=True)

# TOK_RIGHT = {"right", "r", "rt"}
# TOK_UPPER = {"upper", "up", "bicep", "shoulder"}
# TOK_ARM   = {"arm"}

# def _lower_tokens(s: str):
#     s = s.replace("-", "_")
#     return set(re.findall(r"[a-zA-Z]+", s.lower()))

# def _as_int_list_any(raw):
#     """Extract vertex ids from many representations."""
#     ids = set()
#     if raw is None:
#         return []
#     if isinstance(raw, dict):
#         it = list(raw.keys())
#     elif isinstance(raw, (list, tuple, set)):
#         it = list(raw)
#     else:
#         try:
#             maybe = ast.literal_eval(str(raw))
#             if isinstance(maybe, (list, tuple, set, dict)):
#                 return _as_int_list_any(maybe)
#         except Exception:
#             pass
#         it = re.findall(r"\d+", str(raw))
#     for x in it:
#         if isinstance(x, (int, np.integer)):
#             ids.add(int(x))
#         else:
#             m = re.search(r"\d+", str(x))
#             if m: ids.add(int(m.group(0)))
#     return sorted(ids)

# def _walk_json(d, path=""):
#     """Yield (path_str, value) pairs for every node."""
#     yield path, d
#     if isinstance(d, dict):
#         for k, v in d.items():
#             sub = f"{path}/{k}" if path else k
#             yield from _walk_json(v, sub)
#     elif isinstance(d, list):
#         # avoid recursing huge vertex-label lists
#         if len(d) < 200 and d and isinstance(d[0], (dict, list)):
#             for i, v in enumerate(d):
#                 sub = f"{path}[{i}]"
#                 yield from _walk_json(v, sub)

# def _looks_like_vertex_list(v):
#     """Heuristic: a list of ints with size 20..6890."""
#     if isinstance(v, list) and v and all(isinstance(x, (int, np.integer)) for x in v):
#         return 20 <= len(v) <= 6890
#     return False

# def _looks_like_label_array(v):
#     """A full per-vertex label array (length ~6890, ints)."""
#     return isinstance(v, list) and len(v) >= 6000 and all(isinstance(x, (int, np.integer)) for x in v)

# def _score_path_for_right_upper_arm(path):
#     toks = _lower_tokens(path)
#     score = 0
#     if toks & TOK_ARM:   score += 2
#     if toks & TOK_RIGHT: score += 3
#     if toks & TOK_UPPER: score += 3
#     # demote lower/forearm/hand
#     if "lower" in toks or "forearm" in toks or "hand" in toks or "wrist" in toks: score -= 5
#     if "left" in toks or "l" in toks: score -= 5
#     return score

# def list_candidate_paths(seg):
#     """Return possible (path, list/label) for right-upper-arm discovery."""
#     cands = []
#     for path, val in _walk_json(seg):
#         if isinstance(val, dict) and ("verts" in val or "indices" in val):
#             arr = val.get("verts", None) or val.get("indices", None)
#             if _looks_like_vertex_list(arr):
#                 cands.append((path + ("[/verts]" if "verts" in val else "[/indices]"), arr))
#         elif _looks_like_vertex_list(val):
#             cands.append((path, val))
#         elif _looks_like_label_array(val):
#             cands.append((path, {"label_array": True, "data": val}))
#     return cands

# def discover_right_upper_arm_ids(seg, explicit_key=None):
#     """Find ids via:
#        1) Explicit key path (if provided).
#        2) Vertex lists whose path contains tokens {right,upper,arm}.
#        3) Label-array + name->class mapping.
#     """
#     # 0) explicit key path (slash-separated)
#     if explicit_key:
#         node = seg
#         for p in explicit_key.split("/"):
#             if p == "": continue
#             if isinstance(node, dict) and p in node:
#                 node = node[p]
#             else:
#                 raise ValueError(f"--seg_key path not found: {explicit_key}")
#         # accept dict with verts/indices
#         if isinstance(node, dict) and ("verts" in node or "indices" in node):
#             ids = _as_int_list_any(node.get("verts", None) or node.get("indices", None))
#             return sorted(set(ids)), f"explicit:{explicit_key}"
#         ids = _as_int_list_any(node)
#         if ids:
#             return sorted(set(ids)), f"explicit:{explicit_key}"
#         raise ValueError(f"--seg_key points to a node without vertex ids: {explicit_key}")

#     # 1) gather candidates
#     cands = list_candidate_paths(seg)

#     # 2) label-array path + mapping
#     label_cands = [(p, v) for (p, v) in cands if isinstance(v, dict) and v.get("label_array")]
#     # try to find a mapping dict near the array
#     resolved_from_labels = None
#     for p, obj in label_cands:
#         labels = obj["data"]  # length ~6890
#         # search siblings/parents for a name->id dict
#         # heuristic: any dict containing numbers mapped from strings
#         best_map = None
#         best_path = None
#         for q, val in _walk_json(seg):
#             if not isinstance(val, dict): continue
#             # look for something like {"right_upper_arm": 17, ...}
#             items = list(val.items())
#             if not items: continue
#             # count string->int mapping
#             cnt = sum(1 for k, vv in items if isinstance(k, str) and isinstance(vv, (int, np.integer)))
#             if cnt < 3: continue
#             # contains an entry with right/upper/arm tokens?
#             for name, class_id in items:
#                 toks = _lower_tokens(name)
#                 if ("arm" in toks) and ("right" in toks) and ("upper" in toks):
#                     best_map, best_path = val, q
#                     target_id = int(class_id)
#                     idxs = [i for i, lab in enumerate(labels) if lab == target_id]
#                     if len(idxs) >= 20:
#                         resolved_from_labels = (idxs, f"{p} with map {best_path} key '{name}'=={target_id}")
#                         break
#             if resolved_from_labels: break
#         if resolved_from_labels: break

#     if resolved_from_labels:
#         ids, desc = resolved_from_labels
#         return sorted(set(ids)), f"label_array:{desc}"

#     # 3) pick the best vertex-list candidate by path score
#     scored = []
#     for p, v in cands:
#         if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
#             sc = _score_path_for_right_upper_arm(p)
#             if sc >= 4:  # must at least contain right & arm/upper
#                 scored.append((sc, p, v))
#     if scored:
#         scored.sort(reverse=True)  # high score first
#         sc, p, v = scored[0]
#         return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"

#     # 4) fallback: try any path that has 'arm' & 'right'
#     loose = []
#     for p, v in cands:
#         if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
#             toks = _lower_tokens(p)
#             if ("arm" in toks) and ("right" in toks):
#                 loose.append((p, v))
#     if loose:
#         p, v = loose[0]
#         return sorted(set(_as_int_list_any(v))), f"loose:{p}"

#     # give up
#     raise ValueError("Could not auto-discover right upper arm ids in the segmentation JSON.")

# def inflate_vertex_set(vertices_xyz: np.ndarray, seed_ids: list[int], radius: float):
#     if not _HAS_SCIPY or radius <= 0:
#         return sorted(set(seed_ids))
#     tree = KDTree(vertices_xyz)
#     mask = np.zeros((vertices_xyz.shape[0],), dtype=bool)
#     mask[seed_ids] = True
#     for sid in seed_ids:
#         idxs = tree.query_ball_point(vertices_xyz[sid], r=radius)
#         mask[idxs] = True
#     return np.flatnonzero(mask).tolist()

# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     verts_cam = vertices + cam_trans.reshape(1, 3)
#     z = np.clip(verts_cam[:, 2:3], 1e-6, None)
#     verts_2d = (verts_cam @ cam_int.T)[:, :2] / z
#     return verts_2d


# def list_images_with_labels(base_dir):
#     valid = (".png", ".jpg", ".jpeg")
#     out = []
#     correct = os.path.join(base_dir, "Correct")
#     incorrect = os.path.join(base_dir, "Incorrect")
#     if os.path.isdir(correct) or os.path.isdir(incorrect):
#         if os.path.isdir(correct):
#             for f in sorted(os.listdir(correct)):
#                 if f.lower().endswith(valid):
#                     out.append((os.path.join(correct, f), 1, "correct", f))
#         if os.path.isdir(incorrect):
#             for f in sorted(os.listdir(incorrect)):
#                 if f.lower().endswith(valid):
#                     out.append((os.path.join(incorrect, f), 0, "incorrect", f))
#     else:
#         for f in sorted(os.listdir(base_dir)):
#             if f.lower().endswith(valid):
#                 out.append((os.path.join(base_dir, f), 0, "base", f))
#     return out


# # ---------------------------
# # Main
# # ---------------------------
# def main():
#     ap = argparse.ArgumentParser(
#         description="Estimate SMPL, export ONLY right-upper-arm vertices to CSV, and overlay them in RED."
#     )
#     ap.add_argument("--base", required=True, help="Folder of images (or with Correct/Incorrect subfolders).")
#     ap.add_argument("--out", default="./output_right_upper_arm", help="Output folder.")
#     ap.add_argument("--seg_json", required=True, help="Path to smpl_vert_segmentation.json.")
#     ap.add_argument("--seg_key", default=None,
#                     help="Optional explicit path inside JSON, e.g. 'parts/rightUpperArm/verts'.")
#     ap.add_argument("--list_keys", action="store_true",
#                     help="Only list candidate JSON paths and exit.")
#     ap.add_argument("--inflate_mm", type=float, default=0.0,
#                     help="Expand seed vertices by radius (mm).")
#     ap.add_argument("--red_radius", type=int, default=4, help="Dot radius for right arm vertices.")
#     ap.add_argument("--green_radius", type=int, default=1, help="Dot radius for all vertices.")
#     ap.add_argument("--save_obj", action="store_true", help="Save per-frame and merged OBJ.")
#     ap.add_argument("--csv_use_inflated", action="store_true",
#                     help="Write inflated set (not only seeds) in CSV columns.")
#     args = ap.parse_args()

#     ensure_dir(args.out)
#     csv_path = os.path.join(args.out, "arms_right_upper_only.csv")
#     merged_obj_path = os.path.join(args.out, "merged_smpl_mesh.obj")

#     # --- Load segmentation JSON ---
#     with open(args.seg_json, "r") as f:
#         seg = json.load(f)

#     if args.list_keys:
#         print("=== Candidate arrays in segmentation JSON ===")
#         for p, v in list_candidate_paths(seg):
#             if isinstance(v, dict) and v.get("label_array"):
#                 print(f"[label_array] {p}  (len={len(v['data'])})")
#             else:
#                 print(f"[verts]       {p}  (len={len(v)})")
#         print("Tip: if you see the right-upper-arm path above, pass it with --seg_key '<path>'")
#         return

#     ids, how = discover_right_upper_arm_ids(seg, explicit_key=args.seg_key)
#     print(f"[SEG] Found right-upper-arm vertices: {len(ids)}  via {how}")

#     # --- Estimator ---
#     estimator = HumanMeshEstimator()
#     estimator.model.eval()
#     device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
#     estimator.model.to(device)

#     # --- Frames ---
#     frames = list_images_with_labels(args.base)
#     if not frames:
#         raise SystemExit(f"No images found under: {args.base}")
#     print(f"[INFO] Frames: {len(frames)}")

#     # CSV header (tuple columns)
#     csv_ids = ids[:]  # default: seed list
#     header = ["frame_number", "label"] + [f"smpl_v{vid}" for vid in csv_ids]
#     rows = []
#     all_obj_vertices = []
#     red_counts = []

#     for idx, (img_path, label, split, fname) in enumerate(frames):
#         print(f"\n[Frame {idx}] {split}/{fname}  (label={label})")

#         result = estimator.run_single_image(img_path)
#         if result is None:
#             print("  → No human detected; writing zeros.")
#             rows.append([idx, label] + ["(0.0, 0.0, 0.0)"] * len(csv_ids))
#             continue

#         verts = result["vertices"][0].cpu().numpy()      # (6890, 3)
#         cam_trans = result["cam_trans"][0].cpu().numpy() # (3,)
#         cam_int = result["cam_int"]                      # (3,3)

#         # optional inflation (for overlay fullness)
#         final_ids = ids
#         if args.inflate_mm > 0:
#             final_ids = inflate_vertex_set(verts, ids, radius=args.inflate_mm / 1000.0)
#             print(f"  seed={len(ids)}  inflated={len(final_ids)}  (radius={args.inflate_mm} mm)")
#             if args.csv_use_inflated:
#                 # switch CSV columns to the inflated set (only once, at first real frame)
#                 if len(rows) == 0:  # first successful frame
#                     csv_ids = sorted(set(final_ids))
#                     header = ["frame_number", "label"] + [f"smpl_v{vid}" for vid in csv_ids]
#                     print(f"  [CSV] columns switched to inflated set: {len(csv_ids)} vertices")

#         # collect tuples in CSV id order
#         tuples = []
#         for vid in csv_ids:
#             if 0 <= vid < verts.shape[0]:
#                 v = verts[vid]
#                 tuples.append(f"({v[0]:.7f}, {v[1]:.7f}, {v[2]:.7f})")
#             else:
#                 tuples.append("(0.0, 0.0, 0.0)")
#         rows.append([idx, label] + tuples)

#         # save per-frame OBJ?
#         if args.save_obj:
#             obj_path = os.path.join(args.out, f"{idx:04d}_{split}_smpl_mesh.obj")
#             with open(obj_path, "w") as f:
#                 for v in verts:
#                     f.write(f"v {v[0]} {v[1]} {v[2]}\n")
#             for i, v in enumerate(verts):
#                 all_obj_vertices.append(f"v {v[0]} {v[1]} {v[2]} # frame_{idx}_{split}_vertex_{i}")

#         # overlay
#         rendered = result["rendered_img"]
#         img = np.array(rendered)
#         if img.ndim == 4: img = img.squeeze(0)
#         img = np.clip(img, 0, 255).astype(np.uint8)
#         H, W = img.shape[:2]

#         pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)

#         # all verts in green
#         for xy in pts2d:
#             x, y = int(xy[0]), int(xy[1])
#             if 0 <= x < W and 0 <= y < H:
#                 cv2.circle(img, (x, y), args.green_radius, (0, 255, 0), -1)

#         # right upper arm in red
#         rc = 0
#         for vid in final_ids:
#             if 0 <= vid < len(pts2d):
#                 x, y = int(pts2d[vid][0]), int(pts2d[vid][1])
#                 if 0 <= x < W and 0 <= y < H:
#                     cv2.circle(img, (x, y), args.red_radius, (0, 0, 255), -1)
#                     rc += 1
#         red_counts.append(rc)

#         overlay_path = os.path.join(args.out, f"{idx:04d}_{split}_overlay_rightArm.png")
#         Image.fromarray(img).save(overlay_path)
#         print(f"  overlay → {overlay_path}   (red points: {rc})")

#     # write CSV
#     df = pd.DataFrame(rows, columns=header)
#     df.to_csv(csv_path, index=False)
#     print(f"\n[CSV] saved: {csv_path}  shape={df.shape}")

#     # merged obj
#     if args.save_obj and all_obj_vertices:
#         with open(merged_obj_path, "w") as f:
#             f.write("# merged meshes\n")
#             for line in all_obj_vertices:
#                 f.write(line + "\n")
#         print(f"[OBJ] merged → {merged_obj_path}")

#     # summary
#     if red_counts:
#         print(f"\n[SUMMARY] frames={len(frames)}  seed_ids={len(ids)}")
#         print(f"          red points drawn per frame (min/avg/max): "
#               f"{min(red_counts)}/{np.mean(red_counts):.1f}/{max(red_counts)}")
#     print("Done.")


# if __name__ == "__main__":
#     main()
#!/usr/bin/env python3















# #!/usr/bin/env python3
# """
# Right-upper-arm SMPL visualization + OBJ exports using utilization defined as:

#     pct_i = 100 * MI_sum_i / sum_j(MI_sum_j)

# where MI_sum_i is the cumulative motion intensity for vertex i across the run.
# Utilized vertices are those with pct_i >= --util_thresh_pct (default: 0.4%).

# Outputs per frame:
#   <out>/obj_arm/{idx}_{split}_arm_only.obj
#   <out>/obj_util/{idx}_{split}_arm_utilized.obj
#   <out>/{idx}_{split}_overlay_rightArm_util.png

# CSV:
#   <out>/utilized_keypoints.csv   # only utilized vertices per frame (frame_number,label,vertex_id,x,y,z,util_pct)

# Example:
# python right_arm_smpl_utilviz.py \
#   --base "/path/to/demo_images" \
#   --seg_json "/path/to/smpl_vert_segmentation.json" \
#   --seg_key rightArm \
#   --util_thresh_pct 0.4 \
#   --out "./output_right_upper_arm_util" \
#   --save_obj
# """
# import os, re, json, ast, argparse, time, subprocess, shutil
# from datetime import datetime
# import numpy as np
# import pandas as pd
# import cv2
# from PIL import Image

# # Optional neighbor inflation (for fuller arm highlight in overlays)
# try:
#     from scipy.spatial import cKDTree as KDTree
#     _HAS_SCIPY = True
# except Exception:
#     _HAS_SCIPY = False

# # Human mesh estimator (your project)
# from mesh_estimator import HumanMeshEstimator


# # --------------------------- Helpers & config ---------------------------
# def ensure_dir(p): os.makedirs(p, exist_ok=True)

# ACCEPT_VERTEX_KEYS = ("verts", "indices", "vertex_ids", "ids", "v_idxs", "vids")
# TOK_RIGHT = {"right", "r", "rt"}
# TOK_UPPER = {"upper", "up", "bicep", "shoulder"}
# TOK_ARM   = {"arm"}

# def _lower_tokens(s: str):
#     s = s.replace("-", "_")
#     return set(re.findall(r"[a-zA-Z]+", s.lower()))

# def _as_int_list_any(raw):
#     ids = set()
#     if raw is None: return []
#     if isinstance(raw, dict):
#         it = list(raw.keys())
#     elif isinstance(raw, (list, tuple, set)):
#         it = list(raw)
#     else:
#         try:
#             maybe = ast.literal_eval(str(raw))
#             if isinstance(maybe, (list, tuple, set, dict)):
#                 return _as_int_list_any(maybe)
#         except Exception:
#             pass
#         it = re.findall(r"\d+", str(raw))
#     for x in it:
#         if isinstance(x, (int, np.integer)):
#             ids.add(int(x))
#         else:
#             m = re.search(r"\d+", str(x))
#             if m: ids.add(int(m.group(0)))
#     return sorted(ids)

# def _walk_json(d, path=""):
#     yield path, d
#     if isinstance(d, dict):
#         for k, v in d.items():
#             sub = f"{path}/{k}" if path else k
#             yield from _walk_json(v, sub)
#     elif isinstance(d, list):
#         if len(d) < 200 and d and isinstance(d[0], (dict, list)):
#             for i, v in enumerate(d):
#                 sub = f"{path}[{i}]"
#                 yield from _walk_json(v, sub)

# def _looks_like_vertex_list(v):
#     return isinstance(v, list) and v and all(isinstance(x, (int, np.integer)) for x in v) and (20 <= len(v) <= 6890)

# def _looks_like_label_array(v):
#     return isinstance(v, list) and len(v) >= 6000 and all(isinstance(x, (int, np.integer)) for x in v)

# def _score_path_for_right_upper_arm(path):
#     toks = _lower_tokens(path)
#     score = 0
#     if toks & TOK_ARM:   score += 2
#     if toks & TOK_RIGHT: score += 3
#     if toks & TOK_UPPER: score += 3
#     if "lower" in toks or "forearm" in toks or "hand" in toks or "wrist" in toks: score -= 5
#     if "left" in toks or "l" in toks: score -= 5
#     return score

# def list_candidate_paths(seg):
#     cands = []
#     for path, val in _walk_json(seg):
#         if isinstance(val, dict) and any(k in val for k in ACCEPT_VERTEX_KEYS):
#             k = next(k for k in ACCEPT_VERTEX_KEYS if k in val)
#             arr = val[k]
#             if _looks_like_vertex_list(arr):
#                 cands.append((path + f"[/{k}]", arr))
#         elif _looks_like_vertex_list(val):
#             cands.append((path, val))
#         elif _looks_like_label_array(val):
#             cands.append((path, {"label_array": True, "data": val}))
#     return cands

# def discover_right_upper_arm_ids(seg, explicit_key=None):
#     if explicit_key:
#         node = seg
#         for p in explicit_key.split("/"):
#             if p == "": continue
#             if isinstance(node, dict) and p in node:
#                 node = node[p]
#             else:
#                 raise ValueError(f"--seg_key path not found: {explicit_key}")
#         if isinstance(node, dict) and any(k in node for k in ACCEPT_VERTEX_KEYS):
#             k = next(k for k in ACCEPT_VERTEX_KEYS if k in node)
#             ids = _as_int_list_any(node[k])
#             return sorted(set(ids)), f"explicit:{explicit_key}[{k}]"
#         ids = _as_int_list_any(node)
#         if ids:
#             return sorted(set(ids)), f"explicit:{explicit_key}"
#         raise ValueError(f"--seg_key points to a node without vertex ids: {explicit_key}")

#     cands = list_candidate_paths(seg)

#     # try label-array + map
#     for p, obj in cands:
#         if isinstance(obj, dict) and obj.get("label_array"):
#             labels = obj["data"]
#             for q, val in _walk_json(seg):
#                 if not isinstance(val, dict): continue
#                 items = list(val.items())
#                 cnt = sum(1 for k, vv in items if isinstance(k, str) and isinstance(vv, (int, np.integer)))
#                 if cnt < 3: continue
#                 for name, class_id in items:
#                     toks = _lower_tokens(name)
#                     if ("arm" in toks) and ("right" in toks) and ("upper" in toks):
#                         target_id = int(class_id)
#                         idxs = [i for i, lab in enumerate(labels) if lab == target_id]
#                         if len(idxs) >= 20:
#                             return sorted(set(idxs)), f"label_array:{p} with map {q} key '{name}'=={target_id}"

#     # heuristics
#     scored = []
#     for p, v in cands:
#         if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
#             sc = _score_path_for_right_upper_arm(p)
#             if sc >= 4:
#                 scored.append((sc, p, v))
#     if scored:
#         scored.sort(reverse=True)
#         sc, p, v = scored[0]
#         return sorted(set(_as_int_list_any(v))), f"heuristic:{p} (score={sc})"

#     loose = []
#     for p, v in cands:
#         if isinstance(v, list) and v and isinstance(v[0], (int, np.integer)):
#             toks = _lower_tokens(p)
#             if ("arm" in toks) and ("right" in toks):
#                 loose.append((p, v))
#     if loose:
#         p, v = loose[0]
#         return sorted(set(_as_int_list_any(v))), f"loose:{p}"

#     raise ValueError("Could not auto-discover right upper arm ids in the segmentation JSON.")

# def inflate_vertex_set(vertices_xyz: np.ndarray, seed_ids: list[int], radius: float):
#     if not _HAS_SCIPY or radius <= 0:
#         return sorted(set(seed_ids))
#     tree = KDTree(vertices_xyz)
#     mask = np.zeros((vertices_xyz.shape[0],), dtype=bool)
#     mask[seed_ids] = True
#     for sid in seed_ids:
#         idxs = tree.query_ball_point(vertices_xyz[sid], r=radius)
#         mask[idxs] = True
#     return np.flatnonzero(mask).tolist()

# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     verts_cam = vertices + cam_trans.reshape(1, 3)
#     z = np.clip(verts_cam[:, 2:3], 1e-6, None)
#     verts_2d = (verts_cam @ cam_int.T)[:, :2] / z
#     return verts_2d

# def list_images_with_labels(base_dir):
#     valid = (".png", ".jpg", ".jpeg")
#     out = []
#     correct = os.path.join(base_dir, "Correct")
#     incorrect = os.path.join(base_dir, "Incorrect")
#     if os.path.isdir(correct) or os.path.isdir(incorrect):
#         if os.path.isdir(correct):
#             for f in sorted(os.listdir(correct)):
#                 if f.lower().endswith(valid):
#                     out.append((os.path.join(correct, f), 1, "correct", f))
#         if os.path.isdir(incorrect):
#             for f in sorted(os.listdir(incorrect)):
#                 if f.lower().endswith(valid):
#                     out.append((os.path.join(incorrect, f), 0, "incorrect", f))
#     else:
#         for f in sorted(os.listdir(base_dir)):
#             if f.lower().endswith(valid):
#                 out.append((os.path.join(base_dir, f), 0, "base", f))
#     return out

# # -------------- GPU stats (best-effort) --------------
# def torch_peak_mem_mb(device):
#     try:
#         import torch
#         if torch.cuda.is_available():
#             return int(torch.cuda.max_memory_reserved(device) / (1024**2))
#     except Exception:
#         pass
#     return None

# def nvidia_smi_snapshot():
#     if shutil.which("nvidia-smi") is None:
#         return None
#     try:
#         q = "--query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits"
#         out = subprocess.check_output(["nvidia-smi"] + q.split(), stderr=subprocess.DEVNULL, text=True).strip()
#         line = out.splitlines()[0]
#         name, mem_used, mem_total, util = [t.strip() for t in line.split(",")]
#         return {"name": name, "mem_used_MB": int(mem_used), "mem_total_MB": int(mem_total), "util_pct": int(util)}
#     except Exception:
#         return None


# # --------------------------- Main ---------------------------
# def main():
#     import torch  # local import

#     ap = argparse.ArgumentParser(
#         description="SMPL overlay: right upper arm; utilization as pct_i = 100*MI_sum_i/sum_j(MI_sum_j)."
#     )
#     ap.add_argument("--base", required=True, help="Folder of images (or with Correct/Incorrect subfolders).")
#     ap.add_argument("--out", default="./output_right_upper_arm_util", help="Output folder.")

#     # segmentation
#     ap.add_argument("--seg_json", help="Path to smpl_vert_segmentation.json.")
#     ap.add_argument("--seg", dest="seg_json_alias", help="Alias for --seg_json.")
#     ap.add_argument("--seg_key", default=None, help="Explicit path/key to right arm list (e.g., 'rightArm' or 'parts/rightUpperArm/verts').")
#     ap.add_argument("--list_keys", action="store_true", help="Only list candidate JSON paths and exit.")
#     ap.add_argument("--arm_ids", type=str, default=None, help="Manual vertex IDs (comma/space) or a file with IDs (one per line).")

#     # visualization
#     ap.add_argument("--inflate_mm", type=float, default=0.0, help="Inflate arm ids by radius (mm) for overlay thickness.")
#     ap.add_argument("--green_radius", type=int, default=1, help="Dot radius for all verts.")
#     ap.add_argument("--red_radius", type=int, default=4, help="Dot radius for arm verts.")
#     ap.add_argument("--util_radius", type=int, default=6, help="Dot radius for utilized verts.")

#     # utilization threshold (PERCENT)
#     ap.add_argument("--util_thresh_pct", type=float, default=0.4, help="Utilization percentage threshold (e.g., 0.4 for 0.4%).")

#     # outputs
#     ap.add_argument("--save_obj", action="store_true", help="Write per-frame OBJs (arm-only & utilized-only).")
#     ap.add_argument("--csv_use_inflated", action="store_true", help="Legacy positional CSV uses inflated ids (not just seeds).")

#     args = ap.parse_args()
#     seg_json_path = args.seg_json or args.seg_json_alias
#     if not seg_json_path:
#         raise SystemExit("Please supply --seg_json <path> (or --seg <path>).")

#     # --- timing & GPU snapshot (start) ---
#     start_dt = datetime.now()
#     t0 = time.time()
#     gpu0 = nvidia_smi_snapshot()

#     ensure_dir(args.out)
#     obj_arm_dir = os.path.join(args.out, "obj_arm")
#     obj_util_dir = os.path.join(args.out, "obj_util")
#     ensure_dir(obj_arm_dir); ensure_dir(obj_util_dir)

#     csv_positional = os.path.join(args.out, "arms_right_upper_only.csv")  # diagnostic CSV of arm vertices per frame (tuple strings)
#     csv_utilized   = os.path.join(args.out, "utilized_keypoints.csv")     # utilized-only, long format

#     # --- Load segmentation JSON ---
#     with open(seg_json_path, "r") as f:
#         seg = json.load(f)

#     if args.list_keys:
#         print("=== Candidate arrays in segmentation JSON ===")
#         for p, v in list_candidate_paths(seg):
#             if isinstance(v, dict) and v.get("label_array"):
#                 print(f"[label_array] {p}  (len={len(v['data'])})")
#             else:
#                 print(f"[verts]       {p}  (len={len(v)})")
#         print("Pass --seg_key '<path or key>' to select the right upper arm explicitly.")
#         return

#     # --- Right upper arm vertex IDs ---
#     manual_ids = None
#     if args.arm_ids:
#         txt = open(args.arm_ids).read() if os.path.isfile(args.arm_ids) else args.arm_ids
#         manual_ids = sorted(set(int(x) for x in re.findall(r"\d+", txt)))
#     if manual_ids:
#         arm_ids, how = manual_ids, "manual:--arm_ids"
#     else:
#         arm_ids, how = discover_right_upper_arm_ids(seg, explicit_key=args.seg_key)
#     print(f"[SEG] Right-upper-arm vertices: {len(arm_ids)}  via {how}")

#     # --- Estimator ---
#     estimator = HumanMeshEstimator()
#     estimator.model.eval()
#     device = estimator.model.device if hasattr(estimator.model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     estimator.model.to(device)

#     # --- Frames list ---
#     frames = list_images_with_labels(args.base)
#     if not frames:
#         raise SystemExit(f"No images found under: {args.base}")
#     print(f"[INFO] Frames: {len(frames)}")

#     # ---------- PASS 1: run estimator, accumulate MI_sum over entire run ----------
#     # Store per-frame data for PASS 2
#     frame_store = []  # list of dicts with verts (6890x3), cam_trans, cam_int, rendered_img, label, split, idx, fname
#     prev_verts_by_split = {"correct": None, "incorrect": None, "base": None}
#     # MI_sum per arm vertex id
#     MI_sum = {vid: 0.0 for vid in arm_ids}

#     for idx, (img_path, label, split, fname) in enumerate(frames):
#         print(f"\n[Pass1: Frame {idx}] {split}/{fname}  (label={label})")
#         result = estimator.run_single_image(img_path)
#         if result is None:
#             print("  → No human detected; skipping motion accumulation (stores empty).")
#             frame_store.append({"idx": idx, "label": label, "split": split, "fname": fname, "verts": None})
#             continue

#         verts = result["vertices"][0].detach().cpu().numpy()     # (6890, 3)
#         cam_trans = result["cam_trans"][0].detach().cpu().numpy()
#         cam_int = result["cam_int"]
#         rendered = np.array(result["rendered_img"])
#         if rendered.ndim == 4: rendered = rendered.squeeze(0)
#         rendered = np.clip(rendered, 0, 255).astype(np.uint8)

#         frame_store.append({
#             "idx": idx, "label": label, "split": split, "fname": fname,
#             "verts": verts, "cam_trans": cam_trans, "cam_int": cam_int, "rendered": rendered
#         })

#         # accumulate MI_sum using 3D motion between consecutive frames (within the same split)
#         prev_verts = prev_verts_by_split.get(split)
#         if prev_verts is not None:
#             diffs = verts[arm_ids] - prev_verts[arm_ids]  # (N_arm, 3)
#             d = np.linalg.norm(diffs, axis=1)
#             for vid, delta in zip(arm_ids, d):
#                 MI_sum[vid] += float(delta)
#         prev_verts_by_split[split] = verts

#     # Convert MI_sum → pct with exact formula
#     total_MI = sum(MI_sum.values())
#     if total_MI <= 0:
#         print("\n[WARN] Total MI_sum is zero; no motion detected. All pct set to 0.")
#         util_pct = {vid: 0.0 for vid in arm_ids}
#     else:
#         util_pct = {vid: (100.0 * MI_sum[vid] / total_MI) for vid in arm_ids}

#     # Utilized set (constant across frames)
#     thresh = float(args.util_thresh_pct)
#     utilized_set = sorted([vid for vid in arm_ids if util_pct[vid] >= thresh])
#     print(f"\n[UTIL] Threshold = {thresh:.4f}%  → utilized vertices: {len(utilized_set)} / {len(arm_ids)}")
#     if len(utilized_set) == 0:
#         print("       (No vertices met the threshold; outputs will contain empty utilized subsets.)")

#     # If you want overlays thicker, inflate only for drawing (not for MI or utilized set)
#     def maybe_inflate_for_overlay(verts, ids):
#         if args.inflate_mm > 0 and verts is not None:
#             return inflate_vertex_set(verts, ids, radius=args.inflate_mm / 1000.0)
#         return ids

#     # ---------- PASS 2: write OBJs, overlays, CSVs ----------
#     obj_arm_dir = os.path.join(args.out, "obj_arm")
#     obj_util_dir = os.path.join(args.out, "obj_util")
#     ensure_dir(obj_arm_dir); ensure_dir(obj_util_dir)

#     # Diagnostic positional CSV (tuples per arm vertex per frame)
#     csv_ids = arm_ids[:]
#     if args.csv_use_inflated and frame_store and frame_store[0].get("verts") is not None:
#         csv_ids = maybe_inflate_for_overlay(frame_store[0]["verts"], arm_ids)
#     header_pos = ["frame_number", "label"] + [f"smpl_v{vid}" for vid in csv_ids]
#     rows_pos = []

#     # Utilized-only CSV (long format)
#     util_rows = []
#     util_header = ["frame_number", "label", "vertex_id", "x", "y", "z", "util_pct"]

#     GREEN  = (0, 255, 0)
#     RED    = (0,  0, 255)
#     YELLOW = (0, 255, 255)

#     for fr in frame_store:
#         idx, label, split, fname, verts = fr["idx"], fr["label"], fr["split"], fr["fname"], fr.get("verts")
#         print(f"\n[Pass2: Frame {idx}] {split}/{fname}  (label={label})")
#         if verts is None:
#             print("  → No data; writing zeros to positional CSV and skipping OBJs/overlay.")
#             rows_pos.append([idx, label] + ["(0.0, 0.0, 0.0)"] * len(csv_ids))
#             continue

#         cam_trans = fr["cam_trans"]; cam_int = fr["cam_int"]; img = fr["rendered"]
#         H, W = img.shape[:2]

#         # positional CSV tuples
#         tuples = []
#         for vid in csv_ids:
#             if 0 <= vid < verts.shape[0]:
#                 x, y, z = verts[vid]
#                 tuples.append(f"({x:.7f}, {y:.7f}, {z:.7f})")
#             else:
#                 tuples.append("(0.0, 0.0, 0.0)")
#         rows_pos.append([idx, label] + tuples)

#         # utilized rows (constant set)
#         for vid in utilized_set:
#             x, y, z = verts[vid]
#             util_rows.append([idx, label, int(vid), float(x), float(y), float(z), float(util_pct[vid])])

#         # OBJs
#         if args.save_obj:
#             # Arm-only
#             arm_for_obj = arm_ids  # full arm, not inflated
#             arm_obj_path = os.path.join(obj_arm_dir, f"{idx:04d}_{split}_arm_only.obj")
#             with open(arm_obj_path, "w") as f:
#                 f.write("# right upper arm vertices only (points)\n")
#                 for vid in arm_for_obj:
#                     x, y, z = verts[vid]
#                     f.write(f"v {x} {y} {z}\n")
#             print(f"  [OBJ] arm-only → {arm_obj_path} (verts: {len(arm_for_obj)})")

#             # Utilized-only (constant set)
#             util_obj_path = os.path.join(obj_util_dir, f"{idx:04d}_{split}_arm_utilized.obj")
#             with open(util_obj_path, "w") as f:
#                 f.write("# utilized right upper arm vertices only (points)\n")
#                 for vid in utilized_set:
#                     x, y, z = verts[vid]
#                     f.write(f"v {x} {y} {z}\n")
#             print(f"  [OBJ] utilized-only → {util_obj_path} (verts: {len(utilized_set)})")

#         # Overlay drawing
#         pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)

#         # all verts (green)
#         for xy in pts2d:
#             x2, y2 = int(xy[0]), int(xy[1])
#             if 0 <= x2 < W and 0 <= y2 < H:
#                 cv2.circle(img, (x2, y2), args.green_radius, GREEN, -1)

#         # arm (red) – maybe inflated for visibility
#         arm_for_overlay = maybe_inflate_for_overlay(verts, arm_ids)
#         for vid in arm_for_overlay:
#             if 0 <= vid < len(pts2d):
#                 x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
#                 if 0 <= x2 < W and 0 <= y2 < H:
#                     cv2.circle(img, (x2, y2), args.red_radius, RED, -1)

#         # utilized (yellow) – constant set
#         for vid in utilized_set:
#             x2, y2 = int(pts2d[vid][0]), int(pts2d[vid][1])
#             if 0 <= x2 < W and 0 <= y2 < H:
#                 cv2.circle(img, (x2, y2), args.util_radius, YELLOW, -1)

#         # legend
#         box_w, box_h = 320, 114
#         overlay_img = img.copy()
#         cv2.rectangle(overlay_img, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
#         img = cv2.addWeighted(overlay_img, 0.35, img, 0.65, 0)

#         def legend_dot(x, y, color, r=6):
#             cv2.circle(img, (x, y), r, color, -1)

#         base_y = 26
#         legend_dot(26, base_y, GREEN);  cv2.putText(img, "All SMPL vertices", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
#         base_y += 22
#         legend_dot(26, base_y, RED);    cv2.putText(img, "Right upper arm (baseline)", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
#         base_y += 22
#         legend_dot(26, base_y, YELLOW); cv2.putText(img, f"Utilized pct≥{thresh:.3f}%  (|S|={len(utilized_set)})", (44, base_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
#         base_y += 22
#         cv2.putText(img, "pct_i = 100 * MI_sum_i / sum_j MI_sum_j", (18, base_y+7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1, cv2.LINE_AA)

#         overlay_path = os.path.join(args.out, f"{idx:04d}_{split}_overlay_rightArm_util.png")
#         Image.fromarray(img).save(overlay_path)
#         print(f"  overlay → {overlay_path}")

#     # --- Write CSVs ---
#     df_pos = pd.DataFrame(rows_pos, columns=header_pos)
#     df_pos.to_csv(csv_positional, index=False)
#     print(f"\n[CSV] positional saved: {csv_positional}  shape={df_pos.shape}")

#     df_util = pd.DataFrame(util_rows, columns=util_header)
#     df_util.to_csv(csv_utilized, index=False)
#     print(f"[CSV] utilized-only saved: {csv_utilized}  rows={len(df_util)}")

#     # --- timing & GPU snapshot (end) ---
#     elapsed = time.time() - t0
#     end_dt = datetime.now()
#     peak_mb = torch_peak_mem_mb(device)
#     gpu1 = nvidia_smi_snapshot()

#     print("\n==================== RUN SUMMARY ====================")
#     print(f"Started : {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
#     print(f"Finished: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
#     print(f"Elapsed : {elapsed:.2f} s")
#     if peak_mb is not None:
#         print(f"PyTorch peak CUDA memory (max_reserved): {peak_mb} MB")
#     if gpu0:
#         print(f"GPU@start: {gpu0['name']} | {gpu0['mem_used_MB']}/{gpu0['mem_total_MB']} MB | util {gpu0['util_pct']}%")
#     if gpu1:
#         print(f"GPU@end  : {gpu1['name']} | {gpu1['mem_used_MB']}/{gpu1['mem_total_MB']} MB | util {gpu1['util_pct']}%")
#     print(f"Arm vertex count: {len(arm_ids)} | Utilized (pct≥{thresh:.3f}%): {len(utilized_set)}")
#     print("====================================================")
#     print("Done.")

# if __name__ == "__main__":
#     main()



















#!/usr/bin/env python3
"""
Bicep-curl: SMPL → Right-Upper-Arm Utilized-Only CSV (+ overlays + OBJs)

Utilization:
    pct_i = 100 * MI_sum_i / sum_j(MI_sum_j)

Utilized set S (GLOBAL across the run):
    S = { i in right-upper-arm | pct_i >= --util_thresh_pct }    # '>=' in PERCENT

CSV (training-ready):
    <out>/utilized_only_wide.csv
    Columns (exact order): frame_number, v<ID1>, v<ID2>, ..., v<IDK>, label
    Each v<ID> cell is a string tuple "(x, y, z)".
    label: 1 for frames under Correct/, 0 for frames under Incorrect/

Per-frame outputs:
    <out>/obj_arm/{idx:04d}_{split}_arm_only.obj
    <out>/obj_util/{idx:04d}_{split}_arm_utilized.obj
    <out>/{idx:04d}_{split}_overlay_rightArm_util.png

Aux:
    <out>/utilized_ids.txt
    <out>/utilized_pct.json

Run example:
python bicep_right_arm_util_csv.py \
  --base "/path/to/demo_images" \
  --seg_json "/path/to/smpl_vert_segmentation.json" \
  --seg_key rightArm \
  --util_thresh_pct 0.4 \
  --out "./output_bicepcurl_util" \
  --save_obj
"""
import os, re, json, ast, argparse, time, subprocess, shutil
from datetime import datetime
import numpy as np
import pandas as pd
import cv2
from PIL import Image

# Optional neighbor inflation (for thicker overlays only; not used in MI/utilized set)
try:
    from scipy.spatial import cKDTree as KDTree
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# Your project dependency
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
    # explicit path or key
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

    # scan candidates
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

    # heuristic path score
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

    # loose 'arm' & 'right'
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
        description="Bicep-curl: SMPL → right upper arm utilized-only CSV + overlays + OBJs."
    )
    ap.add_argument("--base", required=True, help="Folder of frames. Supports subfolders Correct/ and Incorrect/.")
    ap.add_argument("--out", default="./output_right_upper_arm_util", help="Output folder.")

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
    frames = list_images_with_labels(args.base)
    if not frames:
        raise SystemExit(f"No images found under: {args.base}")
    print(f"[INFO] Frames: {len(frames)}")

    # ---------- PASS 1: run estimator, accumulate MI_sum ----------
    frame_store = []               # to reuse in Pass 2
    prev_verts_by_split = {"correct": None, "incorrect": None, "base": None}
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
        print("       (No vertices met the threshold; CSV will include only frame_number,label with empty utilized columns.)")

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
    # CSV columns: frame_number, v<ID1>, v<ID2>, ..., v<IDK>, label
    wide_cols = ["frame_number"] + [f"v{vid}" for vid in utilized_set] + ["label"]
    rows_wide = []

    GREEN  = (0, 255, 0)
    RED    = (0,  0, 255)
    YELLOW = (0, 255, 255)

    for fr in frame_store:
        idx, label, split, fname, verts = fr["idx"], fr["label"], fr["split"], fr["fname"], fr.get("verts")
        print(f"\n[Pass2: Frame {idx}] {split}/{fname}  (label={label})")

        # CSV row scaffold
        row = {"frame_number": idx, "label": int(label)}
        for vid in utilized_set:
            row[f"v{vid}"] = "(0.0, 0.0, 0.0)"

        if verts is None:
            rows_wide.append([row.get(c, "") for c in wide_cols])
            print("  → No verts; CSV row filled with zeros; skipping files/overlay.")
            continue

        # fill tuple strings for utilized verts
        for vid in utilized_set:
            x, y, z = verts[vid]
            row[f"v{vid}"] = f"({x:.7f}, {y:.7f}, {z:.7f})"

        rows_wide.append([row.get(c, "") for c in wide_cols])

        # OBJs
        if args.save_obj:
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

        # Overlay drawing
        cam_trans = fr["cam_trans"]; cam_int = fr["cam_int"]; img = fr["rendered"]
        H, W = img.shape[:2]
        pts2d = project_vertices_perspective(verts, cam_trans, cam_int).astype(int)

        # all verts (green)
        for xy in pts2d:
            x2, y2 = int(xy[0]), int(xy[1])
            if 0 <= x2 < W and 0 <= y2 < H:
                cv2.circle(img, (x2, y2), args.green_radius, GREEN, -1)

        # arm (red) – maybe inflated for visibility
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

    # --- Write training-ready CSV (utilized-only wide) ---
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
