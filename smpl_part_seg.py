# smpl_part_seg.py
# Visualize SMPL body-part segmentation (supports 23+ parts).
# Reads vertex groups from smpl_vert_segmentation.json and overlays them on the original frame.

import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np


def project_vertices_perspective(vertices: np.ndarray,
                                 cam_trans: np.ndarray,
                                 cam_int: np.ndarray) -> np.ndarray:
    """
    Project SMPL vertices into image space using perspective projection.

    vertices: (6890,3) in SMPL coords
    cam_trans: (3,) translation (same space as vertices)
    cam_int: (3,3) camera intrinsics
    returns: (6890,2) pixel coords
    """
    verts_cam = vertices + cam_trans.reshape(1, 3)
    xy = verts_cam @ cam_int.T
    xy = xy[:, :2] / np.clip(verts_cam[:, 2:3], 1e-6, None)
    return xy


def build_part_color_map(part_names: List[str]) -> Dict[str, Tuple[int, int, int]]:
    """
    Assign distinct, bright BGR colors to each part.
    Expanded to cover >= 23 parts without repetition.
    """
    palette = [
        (0, 255, 255),   # yellow
        (0, 0, 255),     # red
        (255, 0, 0),     # blue
        (0, 255, 0),     # green
        (255, 255, 0),   # cyan
        (255, 0, 255),   # magenta
        (0, 128, 255),   # orange-ish
        (128, 0, 255),   # purple-ish
        (0, 255, 128),   # spring green
        (255, 128, 0),   # deep orange
        (128, 255, 0),   # chartreuse
        (255, 0, 128),   # hot pink
        (128, 128, 255), # light violet
        (0, 128, 128),   # teal
        (128, 0, 128),   # violet
        (128, 128, 0),   # olive
        (64, 0, 255),    # indigo
        (0, 64, 255),    # sky blue
        (64, 255, 0),    # lime
        (255, 64, 0),    # bright orange
        (0, 255, 64),    # aqua green
        (255, 0, 64),    # raspberry
        (192, 192, 192), # silver
        (0, 192, 255),   # light orange
        (255, 192, 0),   # light blue (BGR!)
        (192, 0, 255),   # lavender
        (0, 255, 192),   # sea green
    ]
    cmap = {}
    for i, name in enumerate(part_names):
        cmap[name] = palette[i % len(palette)]
    return cmap


def _faces_for_part(faces: np.ndarray, idx_set: set) -> np.ndarray:
    """
    Keep only faces whose 3 vertices all belong to the part.
    faces: (F,3)
    idx_set: set(vertex_ids)
    """
    a = np.isin(faces[:, 0], list(idx_set))
    b = np.isin(faces[:, 1], list(idx_set))
    c = np.isin(faces[:, 2], list(idx_set))
    keep = a & b & c
    return faces[keep]


def alpha_blend(base: np.ndarray, overlay: np.ndarray, alpha: float) -> np.ndarray:
    return cv2.addWeighted(overlay, alpha, base, 1.0 - alpha, 0.0)


def draw_part_segmentation(
    image_bgr: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    cam_trans: np.ndarray,
    cam_int: np.ndarray,
    segmentation_json_path: str,
    out_path: str,
    fill_alpha: float = 0.6,
    edge_alpha: float = 0.9,
    draw_vertex_dots: bool = False,
    legend: bool = True,
) -> str:
    """
    Paints per-part filled triangles over the image using the JSON parts list.

    Saves the composite to out_path and returns that path.
    If legend=True, also saves a legend PNG next to it.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(segmentation_json_path, "r") as f:
        vert_groups = json.load(f)  # dict: part_name -> [vertex_ids]

    pts2d = project_vertices_perspective(vertices, cam_trans, cam_int)
    H, W = image_bgr.shape[:2]
    base = image_bgr.copy()

    part_names = list(vert_groups.keys())
    color_map = build_part_color_map(part_names)

    fill_layer = np.zeros_like(base)

    # Fill triangles per part
    for part_name, idx_list in vert_groups.items():
        idx_set = set(idx_list)
        part_faces = _faces_for_part(faces, idx_set)
        color = color_map[part_name]

        for tri in part_faces:
            tri_pts = pts2d[tri].astype(np.int32)
            cv2.fillConvexPoly(fill_layer, tri_pts, color)

        if draw_vertex_dots:
            for vid in idx_list:
                x, y = pts2d[vid]
                xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < W and 0 <= yi < H:
                    cv2.circle(fill_layer, (xi, yi), 1, color, -1)

    comp = alpha_blend(base, fill_layer, fill_alpha)

    # Light edges for clarity
    edge_layer = comp.copy()
    for part_name, idx_list in vert_groups.items():
        idx_set = set(idx_list)
        part_faces = _faces_for_part(faces, idx_set)
        color = color_map[part_name]
        for tri in part_faces:
            tri_pts = pts2d[tri].astype(np.int32)
            cv2.polylines(edge_layer, [tri_pts], True, color, 1, lineType=cv2.LINE_AA)
    comp = alpha_blend(comp, edge_layer, edge_alpha)

    cv2.imwrite(out_path, comp)

    if legend:
        save_legend(color_map, os.path.splitext(out_path)[0] + "_legend.png")

    return out_path


def save_legend(color_map: Dict[str, Tuple[int, int, int]], save_path: str, cols: int = 3) -> None:
    """
    Create a small legend image mapping part_name -> color.
    """
    names = list(color_map.keys())
    cols = max(1, cols)
    rows = int(np.ceil(len(names) / cols))

    cell_w, cell_h = 420, 40
    pad = 8
    img_h = rows * (cell_h + pad) + pad
    img_w = cols * (cell_w + pad) + pad
    legend = np.ones((img_h, img_w, 3), dtype=np.uint8) * 30

    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, name in enumerate(names):
        r = i // cols
        c = i % cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + pad)
        color = color_map[name]
        cv2.rectangle(legend, (x0, y0), (x0 + cell_w, y0 + cell_h), (60, 60, 60), -1)
        cv2.rectangle(legend, (x0 + 6, y0 + 6), (x0 + 6 + 28, y0 + cell_h - 6), color, -1)
        cv2.putText(legend, name, (x0 + 46, y0 + cell_h - 12), font, 0.6, (240, 240, 240), 1, cv2.LINE_AA)

    cv2.imwrite(save_path, legend)

def save_obj(filename, vertices, faces):
    """
    Save SMPL mesh as .obj file
    vertices: (N,3)
    faces: (F,3)
    """
    with open(filename, 'w') as f:
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for tri in faces:
            # .obj uses 1-based indexing
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
