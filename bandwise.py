

# import os
# import json
# import numpy as np
# import pandas as pd
# from pathlib import Path
# from tqdm import tqdm
# import torch

# from mesh_estimator import HumanMeshEstimator   # CameraHMR

# # ============================================================
# # CONFIG
# # ============================================================

# BASE_DATA_DIR = Path("/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/test_model")
# OUTPUT_DIR = Path("processed_dataset_test")
# VERTEX_MAPPING_FILE = Path("/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/posture_pipeline/assets/vertex_index_mapping.json")
# TARGET_HEIGHT = 1.7


# # ============================================================
# # UTILITIES
# # ============================================================

# def to_numpy(x):
#     return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

# def normalize_and_center(vertices, target_height=1.7):
#     v = vertices.copy().astype(np.float32)

#     min_y, max_y = v[:, 1].min(), v[:, 1].max()
#     h = max_y - min_y
#     if h > 1e-8:
#         v *= (target_height / h)

#     v[:, 1] -= v[:, 1].min()
#     v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2
#     v[:, 2] -= (v[:, 2].min() + v[:, 2].max()) / 2

#     return v


# # ============================================================
# # VERTEX MAPPING
# # ============================================================

# def load_mapping(path: Path):
#     with open(path, "r") as f:
#         return json.load(f)

# def apply_vertex_mapping(vertices, mapping):
#     vertices = normalize_and_center(vertices, TARGET_HEIGHT)

#     out = []
#     for part in mapping["parts"]:
#         for joint in part.get("joints", []):
#             ids = np.array(joint["global_vertex_ids"])
#             out.append(vertices[ids])

#     return np.vstack(out) if len(out) else np.zeros((0, 3), dtype=np.float32)


# # ============================================================
# # PROCESS ONE FRAME
# # ============================================================

# def process_frame(frame_path, estimator, mapping):
#     res = estimator.run_single_image(str(frame_path))
#     if res is None:
#         return None

#     full_vertices = to_numpy(res["vertices"][0])
#     mapped = apply_vertex_mapping(full_vertices, mapping)
#     return mapped


# # ============================================================
# # MAIN PIPELINE
# # ============================================================

# def main():
#     print("\n============================")
#     print(" CSV-ONLY DATASET PIPELINE ")
#     print("============================\n")

#     OUTPUT_DIR.mkdir(exist_ok=True)

#     # Load mapping
#     mapping = load_mapping(VERTEX_MAPPING_FILE)
#     expected = mapping["summary"]["total_output_vertices"]

#     # Initialize SMPL estimator
#     estimator = HumanMeshEstimator()

#     dataset_rows = []

#     # Loop through correct & incorrect
#     for label, lbl_name in [(1, "correct"), (0, "incorrect")]:
#         base = BASE_DATA_DIR / lbl_name
#         if not base.exists():
#             print(f"⚠ Missing: {base}")
#             continue

#         for exercise_dir in sorted(base.iterdir()):
#             if not exercise_dir.is_dir():
#                 continue

#             print(f"\n📌 {lbl_name.upper()} → {exercise_dir.name}")

#             # The actual frames folder inside
#             frame_folder = next((x for x in exercise_dir.iterdir() if x.is_dir()), None)
#             if frame_folder is None:
#                 print(f"❌ No frame folder inside {exercise_dir}")
#                 continue

#             frame_paths = sorted(frame_folder.glob("*.jpg"))
#             print(f"   ▶ {len(frame_paths)} frames found")

#             # Process each frame
#             for idx, frame_path in enumerate(tqdm(frame_paths, desc=exercise_dir.name)):
#                 mapped = process_frame(frame_path, estimator, mapping)

#                 if mapped is None or mapped.shape[0] != expected:
#                     print(f"⚠ Skipping bad frame {frame_path}")
#                     continue

#                 # Flatten mapped vertices
#                 flat = mapped.reshape(-1)

#                 row = {
#                     "exercise": exercise_dir.name,
#                     "label": label,
#                     "frame": frame_path.name,
#                 }

#                 for i, v in enumerate(flat):
#                     row[f"f_{i}"] = v

#                 dataset_rows.append(row)

#     # ============================================================
#     # SAVE FINAL CSV ONLY
#     # ============================================================

#     df = pd.DataFrame(dataset_rows)
#     csv_path = OUTPUT_DIR / "bilstm_training_data.csv"
#     df.to_csv(csv_path, index=False)

#     print("\n============================")
#     print("      DATASET GENERATED     ")
#     print("============================")
#     print(f"✓ CSV saved at: {csv_path}")
#     print(f"✓ Total frames processed: {len(df)}")
#     print(f"✓ Features per frame: {df.shape[1] - 3} (flattened vertices)")
#     print("✓ No OBJ saved, no frames copied\n")


# if __name__ == "__main__":
#     main()










##############################   single folder  ######################################









import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import torch

from mesh_estimator import HumanMeshEstimator   # CameraHMR


# ============================================================
# CONFIG
# ============================================================

BASE_FRAME_DIR = Path("/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/test_main")

OUTPUT_DIR = Path("processed_test_dataset")
VERTEX_MAPPING_FILE = Path(
    "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/posture_pipeline/assets/vertex_index_mapping.json"
)

TARGET_HEIGHT = 1.7


# ============================================================
# UTILITIES
# ============================================================

def to_numpy(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

def normalize_and_center(vertices, target_height=1.7):
    v = vertices.copy().astype(np.float32)

    min_y, max_y = v[:, 1].min(), v[:, 1].max()
    h = max_y - min_y

    if h > 1e-8:
        v *= (target_height / h)

    # center
    v[:, 1] -= v[:, 1].min()
    v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2
    v[:, 2] -= (v[:, 2].min() + v[:, 2].max()) / 2

    return v


# ============================================================
# VERTEX MAPPING
# ============================================================

def load_mapping(path: Path):
    with open(path, "r") as f:
        return json.load(f)

def apply_vertex_mapping(vertices, mapping):
    vertices = normalize_and_center(vertices, TARGET_HEIGHT)

    extracted = []
    for part in mapping["parts"]:
        for joint in part.get("joints", []):
            ids = joint["global_vertex_ids"]
            extracted.append(vertices[ids])

    return np.vstack(extracted) if extracted else np.zeros((0, 3), dtype=np.float32)


# ============================================================
# PROCESS A SINGLE FRAME
# ============================================================

def process_frame(frame_path, estimator, mapping, expected_vertices):
    res = estimator.run_single_image(str(frame_path))
    if res is None:
        return None

    vertices = to_numpy(res["vertices"][0])
    mapped = apply_vertex_mapping(vertices, mapping)

    # guarantee consistent size
    if mapped.shape[0] != expected_vertices:
        print(f"⚠ Vertex mismatch at {frame_path.name}")
        return None

    return mapped


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    print("\n============================")
    print(" TEST MODE → CSV GENERATOR  ")
    print("============================\n")

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load mapping
    mapping = load_mapping(VERTEX_MAPPING_FILE)
    expected = mapping["summary"]["total_output_vertices"]

    # Initialize CameraHMR
    estimator = HumanMeshEstimator()

    # Load all frames in the folder
    frame_paths = sorted(BASE_FRAME_DIR.glob("*.jpg"))
    if len(frame_paths) == 0:
        print(f"❌ No frames found in: {BASE_FRAME_DIR}")
        return

    print(f"📁 Found {len(frame_paths)} frames")
    print(f"📌 Expected vertices per frame = {expected}")

    rows = []

    # Process every frame
    for idx, frame_path in enumerate(tqdm(frame_paths, desc="Processing frames")):

        mapped = process_frame(frame_path, estimator, mapping, expected)

        if mapped is None:
            print(f"Skipping: {frame_path.name}")
            continue

        flat = mapped.reshape(-1)

        row = {"frame": frame_path.name}
        for i, value in enumerate(flat):
            row[f"f_{i}"] = value

        rows.append(row)

    # ============================================================
    # SAVE CSV
    # ============================================================

    df = pd.DataFrame(rows)
    out_csv = OUTPUT_DIR / "processed_test_dataset.csv"
    df.to_csv(out_csv, index=False)

    print("\n============================")
    print("       TEST CSV READY       ")
    print("============================")
    print(f"✓ CSV saved at: {out_csv}")
    print(f"✓ Total processed frames: {len(df)}")
    print(f"✓ Per-frame features: {df.shape[1] - 1} (flattened mapped vertices)")
    print("✓ No labels, no OBJ, no extra folders.\n")


if __name__ == "__main__":
    main()
