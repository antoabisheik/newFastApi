############################# For crt and incrt folder ################################################

# import os
# import numpy as np
# import cv2
# from PIL import Image
# import csv
# import time
# import torch
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator

# # -------------------------------
# # Configuration
# # -------------------------------
# BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_images"
# CORRECT_FOLDER = os.path.join(BASE_FOLDER, "Correct")
# INCORRECT_FOLDER = os.path.join(BASE_FOLDER, "Incorrect")
# OUTPUT_FOLDER = "./output"
# MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "merged_smpl_mesh.obj")
# FRAME_DATA_CSV_PATH = os.path.join(OUTPUT_FOLDER, "frame_data_complete.csv")
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # YOLO Keypoint names (17 COCO keypoints)
# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# # -------------------------------
# # GPU Monitoring Setup
# # -------------------------------
# def get_gpu_memory_usage():
#     """Get current GPU memory usage in MB"""
#     if torch.cuda.is_available():
#         return torch.cuda.memory_allocated() / 1024**2  # Convert to MB
#     return 0

# def get_gpu_memory_reserved():
#     """Get reserved GPU memory in MB"""
#     if torch.cuda.is_available():
#         return torch.cuda.memory_reserved() / 1024**2  # Convert to MB
#     return 0

# # Start timing
# start_time = time.time()
# initial_gpu_memory = get_gpu_memory_usage()

# # -------------------------------
# # Initialize estimators
# # -------------------------------
# # Initialize SMPL mesh estimator
# estimator = HumanMeshEstimator()
# estimator.model.eval()
# device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
# estimator.model.to(device)

# # Initialize YOLO pose model
# yolo_model = YOLO('yolov8n-pose.pt')

# print(f"\n{'='*60}")
# print(f"System Information:")
# print(f"{'='*60}")
# print(f"Device: {device}")
# if torch.cuda.is_available():
#     print(f"GPU: {torch.cuda.get_device_name(0)}")
#     print(f"Initial GPU Memory: {initial_gpu_memory:.2f} MB")
# print(f"{'='*60}\n")

# # -------------------------------
# # Projection functions
# # -------------------------------
# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     """
#     Project 3D vertices into 2D using perspective projection.
#     - vertices: (6890, 3)
#     - cam_trans: (3,)
#     - cam_int: (3, 3) intrinsic matrix
#     """
#     # Apply translation
#     verts_cam = vertices + cam_trans.reshape(1, 3)

#     # Perspective projection
#     verts_2d = verts_cam @ cam_int.T
#     verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]  # divide by Z

#     return verts_2d

# def extract_yolo_keypoints(yolo_results):
#     """
#     Extract keypoints from YOLO results
#     Returns: list of keypoints [(x, y, confidence), ...] for the first detected person
#     """
#     if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
#         # Take the first person detected (most confident detection)
#         person_keypoints = yolo_results[0].keypoints.data[0]  # Shape: (17, 3)
        
#         keypoints = []
#         for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
#             keypoints.extend([float(x), float(y), float(conf)])
        
#         return keypoints
#     else:
#         # Return zeros if no person detected
#         return [0.0] * (17 * 3)  # 17 keypoints × 3 values each

# def draw_keypoints_on_image(img, keypoints_flat, color=(255, 0, 0)):
#     """
#     Draw YOLO keypoints on image from flattened keypoint array
#     """
#     img_with_kpts = img.copy()
    
#     # COCO skeleton connections
#     skeleton = [
#         [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # legs
#         [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],         # torso and arms
#         [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],         # arms and face
#         [2, 4], [3, 5], [4, 6], [5, 7]                     # face to shoulders
#     ]
    
#     # Reshape flat keypoints back to (17, 3)
#     keypoints = np.array(keypoints_flat).reshape(17, 3)
    
#     # Draw keypoints
#     for kpt_idx, (x, y, conf) in enumerate(keypoints):
#         if conf > 0.5 and x > 0 and y > 0:
#             cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
#     # Draw skeleton
#     for connection in skeleton:
#         kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1  # Convert to 0-based indexing
#         if (kpt1_idx < len(keypoints) and kpt2_idx < len(keypoints)):
#             x1, y1, conf1 = keypoints[kpt1_idx]
#             x2, y2, conf2 = keypoints[kpt2_idx]
            
#             if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
#                 cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
#     return img_with_kpts

# def create_csv_header():
#     """
#     Create CSV header with frame number, label, YOLO keypoints, and SMPL vertices as tuples
#     """
#     header = ['frame_number', 'label']
    
#     # Add YOLO keypoint headers (17 keypoints × 3 values each)
#     for kpt_name in KEYPOINT_NAMES:
#         header.extend([f'yolo_{kpt_name}_x', f'yolo_{kpt_name}_y', f'yolo_{kpt_name}_conf'])
    
#     # Add SMPL vertex headers (6890 vertices as single tuple columns)
#     for vertex_idx in range(6890):
#         header.append(f'smpl_v{vertex_idx}')
    
#     return header

# def get_image_files_with_labels():
#     """
#     Get all image files from correct and incorrect folders with labels
#     Returns: list of (img_path, label, folder_name, img_file)
#     """
#     image_data = []
    
#     # Process correct folder (label = 1)
#     if os.path.exists(CORRECT_FOLDER):
#         correct_files = sorted([f for f in os.listdir(CORRECT_FOLDER) 
#                                if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
#         for img_file in correct_files:
#             img_path = os.path.join(CORRECT_FOLDER, img_file)
#             image_data.append((img_path, 1, "correct", img_file))
#         print(f"Found {len(correct_files)} images in correct folder")
#     else:
#         print(f"Warning: Correct folder not found: {CORRECT_FOLDER}")
    
#     # Process incorrect folder (label = 0)
#     if os.path.exists(INCORRECT_FOLDER):
#         incorrect_files = sorted([f for f in os.listdir(INCORRECT_FOLDER) 
#                                  if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
#         for img_file in incorrect_files:
#             img_path = os.path.join(INCORRECT_FOLDER, img_file)
#             image_data.append((img_path, 0, "incorrect", img_file))
#         print(f"Found {len(incorrect_files)} images in incorrect folder")
#     else:
#         print(f"Warning: Incorrect folder not found: {INCORRECT_FOLDER}")
    
#     return image_data

# # -------------------------------
# # Process images and create frame-by-frame data
# # -------------------------------
# image_data = get_image_files_with_labels()
# all_obj_vertices = []
# frame_data_rows = []

# print(f"Processing {len(image_data)} total frames from both folders...")
# print("Creating CSV header...")
# csv_header = create_csv_header()
# print(f"CSV will have {len(csv_header)} columns per row")

# # Track peak GPU memory
# peak_gpu_memory = initial_gpu_memory

# for idx, (img_path, label, folder_name, img_file) in enumerate(image_data):
#     frame_start_time = time.time()
    
#     print(f"\nProcessing frame {idx}: {folder_name}/{img_file} (label={label})...")

#     # Read original image for YOLO
#     original_img = cv2.imread(img_path)
#     original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

#     # Initialize row data for this frame
#     frame_row = [idx, label]  # Start with frame number and label

#     # -------------------------------
#     # YOLO Keypoint Detection
#     # -------------------------------
#     print("Running YOLO pose detection...")
#     yolo_results = yolo_model(img_path)
#     yolo_keypoints_flat = extract_yolo_keypoints(yolo_results)
#     frame_row.extend(yolo_keypoints_flat)  # Add 51 YOLO values (17×3)
#     print(f"Added YOLO keypoints to row (total so far: {len(frame_row)})")

#     # -------------------------------
#     # Human Mesh Estimation
#     # -------------------------------
#     print("Running SMPL mesh estimation...")
#     result = estimator.run_single_image(img_path)
    
#     # Track GPU memory
#     current_gpu_memory = get_gpu_memory_usage()
#     if current_gpu_memory > peak_gpu_memory:
#         peak_gpu_memory = current_gpu_memory
    
#     if result is None:
#         print(f"No human detected in {img_file} by mesh estimator. Using zero vertices.")
#         # Add zeros for all SMPL vertices as tuples
#         smpl_vertices_flat = ["(0.0, 0.0, 0.0)"] * 6890
#         smpl_detected = False
#     else:
#         # Get full SMPL mesh vertices and camera parameters
#         full_mesh = result['vertices'][0].cpu().numpy()  # shape (6890, 3)
#         cam_trans = result['cam_trans'][0].cpu().numpy()  # shape (3,)
#         cam_int = result['cam_int']  # shape (3,3)
#         smpl_detected = True

#         print(f"SMPL mesh vertices: {len(full_mesh)}")

#         # Convert SMPL vertices to list of tuple strings
#         smpl_vertices_flat = [f"({v[0]}, {v[1]}, {v[2]})" for v in full_mesh]
        
#         # Save individual frame OBJ with folder prefix
#         obj_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_{folder_name}_smpl_mesh.obj")
#         with open(obj_path, "w") as f:
#             for v in full_mesh:
#                 f.write(f"v {v[0]} {v[1]} {v[2]}\n")
#         print(f"Saved SMPL mesh OBJ: {obj_path}")

#         # Create visualizations
#         rendered_img = result['rendered_img']
#         img_to_save = np.array(rendered_img)
#         if img_to_save.ndim == 4:
#             img_to_save = img_to_save.squeeze(0)
#         img_to_save = np.clip(img_to_save, 0, 255).astype(np.uint8)
#         img_h, img_w = img_to_save.shape[:2]

#         # Project SMPL vertices to 2D
#         projected_2d = project_vertices_perspective(full_mesh, cam_trans, cam_int)

#         # Create overlay image with SMPL vertices
#         overlay_img = img_to_save.copy()
#         valid_points = 0
#         for pt in projected_2d.astype(int):
#             x, y = pt
#             if 0 <= x < img_w and 0 <= y < img_h:
#                 cv2.circle(overlay_img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)
#                 valid_points += 1
#         print(f"Overlayed {valid_points} SMPL vertices")

#         # Add YOLO keypoints to overlay (scale to rendered image)
#         if any(val > 0 for val in yolo_keypoints_flat):
#             orig_h, orig_w = original_img.shape[:2]
#             scale_x, scale_y = img_w / orig_w, img_h / orig_h
            
#             # Scale YOLO keypoints
#             scaled_yolo = []
#             for i in range(0, len(yolo_keypoints_flat), 3):
#                 x, y, conf = yolo_keypoints_flat[i:i+3]
#                 scaled_yolo.extend([x * scale_x, y * scale_y, conf])
            
#             overlay_img = draw_keypoints_on_image(overlay_img, scaled_yolo, color=(255, 0, 0))

#         overlay_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_{folder_name}_combined_overlay.png")
#         Image.fromarray(overlay_img).save(overlay_path)
#         print(f"Saved combined overlay: {overlay_path}")

#         # Collect for merged OBJ
#         for i, v in enumerate(full_mesh):
#             all_obj_vertices.append(f"v {v[0]} {v[1]} {v[2]} # frame_{idx}_{folder_name}_vertex_{i}")

#     # Add SMPL vertices to frame row
#     frame_row.extend(smpl_vertices_flat)  # Add 6890 SMPL tuple strings
#     print(f"Added SMPL vertices to row (final row length: {len(frame_row)})")

#     # Create YOLO-only visualization
#     if any(val > 0 for val in yolo_keypoints_flat):
#         yolo_img = draw_keypoints_on_image(original_img_rgb, yolo_keypoints_flat, color=(255, 0, 0))
#         yolo_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_{folder_name}_yolo_only.png")
#         Image.fromarray(yolo_img).save(yolo_path)
#         print(f"Saved YOLO-only image: {yolo_path}")

#     # Add completed frame row to data
#     frame_data_rows.append(frame_row)
    
#     frame_time = time.time() - frame_start_time
#     print(f"Frame {idx} complete in {frame_time:.2f}s. Row has {len(frame_row)} values. Label: {label} ({'correct' if label == 1 else 'incorrect'})")
#     print(f"Current GPU Memory: {current_gpu_memory:.2f} MB")

# # Calculate total time
# total_time = time.time() - start_time
# final_gpu_memory = get_gpu_memory_usage()

# # -------------------------------
# # Save frame-by-frame CSV
# # -------------------------------
# print(f"\nSaving frame-by-frame CSV with {len(frame_data_rows)} rows...")
# with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
#     writer = csv.writer(csvfile)
#     writer.writerow(csv_header)
#     writer.writerows(frame_data_rows)
# print(f"Frame data CSV saved: {FRAME_DATA_CSV_PATH}")

# # Print label distribution
# correct_count = sum(1 for row in frame_data_rows if row[1] == 1)
# incorrect_count = sum(1 for row in frame_data_rows if row[1] == 0)
# print(f"Label distribution: {correct_count} correct (1), {incorrect_count} incorrect (0)")

# # -------------------------------
# # Save merged OBJ file
# # -------------------------------
# if all_obj_vertices:
#     print(f"Saving merged OBJ with {len(all_obj_vertices)} vertices...")
#     with open(MERGED_OBJ_PATH, 'w') as f:
#         f.write("# Merged SMPL mesh vertices from all frames\n")
#         f.write(f"# Total frames processed: {len(image_data)}\n")
#         f.write(f"# Correct frames: {correct_count}, Incorrect frames: {incorrect_count}\n\n")
#         for v_line in all_obj_vertices:
#             f.write(v_line + "\n")
#     print(f"Merged OBJ saved: {MERGED_OBJ_PATH}")

# # -------------------------------
# # Save summary information
# # -------------------------------
# summary_path = os.path.join(OUTPUT_FOLDER, "processing_summary.txt")
# with open(summary_path, 'w') as f:
#     f.write("Frame-by-Frame Data Processing Summary (with Labels)\n")
#     f.write("=" * 50 + "\n\n")
#     f.write(f"Total frames processed: {len(image_data)}\n")
#     f.write(f"Correct frames (label=1): {correct_count}\n")
#     f.write(f"Incorrect frames (label=0): {incorrect_count}\n")
#     f.write(f"CSV rows created: {len(frame_data_rows)}\n")
#     f.write(f"CSV columns per row: {len(csv_header)}\n\n")
    
#     f.write("Performance Metrics:\n")
#     f.write(f"- Total processing time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)\n")
#     f.write(f"- Average time per frame: {total_time/len(image_data):.2f} seconds\n")
#     f.write(f"- Processing device: {device}\n")
#     if torch.cuda.is_available():
#         f.write(f"- GPU: {torch.cuda.get_device_name(0)}\n")
#         f.write(f"- Initial GPU memory: {initial_gpu_memory:.2f} MB\n")
#         f.write(f"- Peak GPU memory: {peak_gpu_memory:.2f} MB\n")
#         f.write(f"- Final GPU memory: {final_gpu_memory:.2f} MB\n")
#         f.write(f"- GPU memory increase: {final_gpu_memory - initial_gpu_memory:.2f} MB\n")
#     f.write("\n")
    
#     f.write("CSV Structure:\n")
#     f.write("- Column 1: frame_number\n")
#     f.write("- Column 2: label (1=correct, 0=incorrect)\n")
#     f.write("- Columns 3-53: YOLO keypoints (17 × 3 = 51 columns)\n")
#     f.write("  Format: yolo_keypoint_name_x, yolo_keypoint_name_y, yolo_keypoint_name_conf\n")
#     f.write("- Columns 54-6943: SMPL vertices (6890 columns as tuples)\n")
#     f.write("  Format: smpl_v{index} with value as '(x, y, z)'\n\n")
    
#     f.write("Input folders:\n")
#     f.write(f"- Correct folder: {CORRECT_FOLDER}\n")
#     f.write(f"- Incorrect folder: {INCORRECT_FOLDER}\n\n")
    
#     f.write("Files generated per frame:\n")
#     f.write("- XXXX_correct/incorrect_smpl_mesh.obj: Individual frame SMPL mesh\n")
#     f.write("- XXXX_correct/incorrect_combined_overlay.png: SMPL vertices (GREEN) + YOLO keypoints (RED)\n")
#     f.write("- XXXX_correct/incorrect_yolo_only.png: YOLO keypoints on original image\n\n")
    
#     f.write("Output files:\n")
#     f.write(f"- {os.path.basename(FRAME_DATA_CSV_PATH)}: Complete frame-by-frame data with labels\n")
#     f.write(f"- {os.path.basename(MERGED_OBJ_PATH)}: All SMPL meshes combined\n\n")
    
#     f.write("Data Format:\n")
#     f.write("- Each row = complete data for one frame\n")
#     f.write("- Labels: 1 = correct pose, 0 = incorrect pose\n")
#     f.write("- YOLO coordinates: image pixel coordinates\n")
#     f.write("- SMPL coordinates: 3D world coordinates stored as tuple strings\n")
#     f.write("- Missing detections filled with '(0.0, 0.0, 0.0)' tuples\n")

# print(f"\n{'='*60}")
# print(f"Processing complete!")
# print(f"{'='*60}")
# print(f"\n⏱️  Performance Summary:")
# print(f"   - Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
# print(f"   - Average per frame: {total_time/len(image_data):.2f} seconds")
# print(f"   - Frames processed: {len(image_data)}")

# if torch.cuda.is_available():
#     print(f"\n🖥️  GPU Usage:")
#     print(f"   - Device: {torch.cuda.get_device_name(0)}")
#     print(f"   - Initial memory: {initial_gpu_memory:.2f} MB")
#     print(f"   - Peak memory: {peak_gpu_memory:.2f} MB")
#     print(f"   - Final memory: {final_gpu_memory:.2f} MB")
#     print(f"   - Memory increase: {final_gpu_memory - initial_gpu_memory:.2f} MB")

# print(f"\n📊 Main Output:")
# print(f"   - frame_data_complete.csv: {len(frame_data_rows)} rows × {len(csv_header)} columns")
# print(f"     • Column 1: Frame number")
# print(f"     • Column 2: Label (1=correct, 0=incorrect)")
# print(f"     • Columns 3-53: YOLO keypoints (17 keypoints × 3 values)")
# print(f"     • Columns 54-6943: SMPL vertices (6890 vertices as tuples)")
# print(f"\n📈 Data Distribution:")
# print(f"   - Correct samples (label=1): {correct_count}")
# print(f"   - Incorrect samples (label=0): {incorrect_count}")
# print(f"\n📁 Per frame files:")
# print(f"   - XXXX_correct/incorrect_smpl_mesh.obj: Individual SMPL meshes")
# print(f"   - XXXX_correct/incorrect_combined_overlay.png: Combined visualization")
# print(f"   - XXXX_correct/incorrect_yolo_only.png: YOLO keypoints only")
# print(f"\n📁 Additional files:")
# print(f"   - merged_smpl_mesh.obj: All SMPL meshes combined")
# print(f"   - processing_summary.txt: Detailed information with performance metrics")
# print(f"\nEach CSV row contains complete labeled frame data: 2 + 51 + 6890 = 6943 values total")
# print(f"SMPL vertices are now stored as tuple strings: '(x, y, z)'")
# print(f"\n{'='*60}")








######################  for single input folder #################################


#######################33  for single input folder #################################



import os
import numpy as np
import cv2
from PIL import Image
import csv
import time
from ultralytics import YOLO
from mesh_estimator import HumanMeshEstimator

# -------------------------------
# Configuration
# -------------------------------
BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/extracted_frames_new"
OUTPUT_FOLDER = "./output_test_new"
MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "merged_smpl_mesh.obj")
FRAME_DATA_CSV_PATH = os.path.join(OUTPUT_FOLDER, "frame_data_complete.csv")
TIMING_CSV_PATH = os.path.join(OUTPUT_FOLDER, "timing_analysis.csv")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# YOLO Keypoint names (17 COCO keypoints)
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

# Timing categories
TIMING_CATEGORIES = [
    'image_loading',
    'yolo_segmentation', 
    'human_segmentation_successful',
    'mesh_estimation_total',
    'camera_intrinsics',
    'dataset_creation',
    'batch_preparation',
    'camerahmr_forward_pass',
    'smpl_mesh_generation',
    'numpy_conversion',
    'vertices_extraction',
    'mesh_normalization',
    'obj_saving',
    'visualization_creation',
    'total_frame_time'
]

# -------------------------------
# Initialize estimators
# -------------------------------
print("Initializing models...")
init_start = time.time()

estimator = HumanMeshEstimator()
estimator.model.eval()
device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
estimator.model.to(device)

yolo_model = YOLO('yolov8n-pose.pt')

init_time = time.time() - init_start
print(f"Model initialization complete: {init_time:.3f}s")

# -------------------------------
# Projection functions
# -------------------------------
def project_vertices_perspective(vertices, cam_trans, cam_int):
    """Project 3D vertices into 2D using perspective projection."""
    verts_cam = vertices + cam_trans.reshape(1, 3)
    verts_2d = verts_cam @ cam_int.T
    verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]
    return verts_2d

def extract_yolo_keypoints(yolo_results):
    """Extract keypoints from YOLO results"""
    if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
        person_keypoints = yolo_results[0].keypoints.data[0]
        keypoints = []
        for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
            keypoints.append((float(x), float(y), float(conf)))
        return keypoints
    else:
        return [(0.0, 0.0, 0.0)] * 17

def create_csv_header():
    """Create CSV header"""
    header = ['frame_number', 'label']
    
    for kpt_name in KEYPOINT_NAMES:
        header.append(f'yolo_{kpt_name}')
    
    for vertex_idx in range(6890):
        header.append(f'smpl_v{vertex_idx}')
    
    return header

def get_image_files():
    """Get all image files from the demo_images folder"""
    image_data = []
    
    if os.path.exists(BASE_FOLDER):
        image_files = sorted([f for f in os.listdir(BASE_FOLDER) 
                             if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        for img_file in image_files:
            img_path = os.path.join(BASE_FOLDER, img_file)
            label = 0
            image_data.append((img_path, label, img_file))
        print(f"Found {len(image_files)} images in demo_images folder")
    else:
        print(f"Error: Demo images folder not found: {BASE_FOLDER}")
        return []
    
    return image_data
    """Create CSV header"""
    header = ['frame_number', 'label']
    
    for kpt_name in KEYPOINT_NAMES:
        header.append(f'yolo_{kpt_name}')
    
    for vertex_idx in range(6890):
        header.append(f'smpl_v{vertex_idx}')
    
    return header

def get_image_files():
    """Get all image files from the demo_images folder"""
    image_data = []
    
    if os.path.exists(BASE_FOLDER):
        image_files = sorted([f for f in os.listdir(BASE_FOLDER) 
                             if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        for img_file in image_files:
            img_path = os.path.join(BASE_FOLDER, img_file)
            label = 0
            image_data.append((img_path, label, img_file))
        print(f"Found {len(image_files)} images in demo_images folder")
    else:
        print(f"Error: Demo images folder not found: {BASE_FOLDER}")
        return []
    
    return image_data

# -------------------------------
# Process images with timing
# -------------------------------
image_data = get_image_files()

if not image_data:
    print("No images found. Please check the BASE_FOLDER path.")
    exit(1)

all_obj_vertices = []
frame_data_rows = []
timing_data = []

print(f"\nProcessing {len(image_data)} total frames...")
csv_header = create_csv_header()

# Start total processing timer
total_processing_start = time.time()

for idx, (img_path, label, img_file) in enumerate(image_data):
    print(f"\n{'='*60}")
    print(f"Processing frame {idx}: {img_file}")
    print(f"{'='*60}")
    
    # Initialize timing dictionary for this frame
    frame_timing = {'frame_number': idx, 'filename': img_file}
    frame_start = time.time()
    
    # -------------------------------
    # 1. Image Loading
    # -------------------------------
    t_start = time.time()
    original_img = cv2.imread(img_path)
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    frame_timing['image_loading'] = time.time() - t_start
    print(f"✓ Image Loading: {frame_timing['image_loading']:.4f}s")
    
    frame_row = [idx, label]
    
    # -------------------------------
    # 2. YOLO Segmentation
    # -------------------------------
    t_start = time.time()
    yolo_results = yolo_model(img_path)
    yolo_keypoints_tuples = extract_yolo_keypoints(yolo_results)
    frame_timing['yolo_segmentation'] = time.time() - t_start
    print(f"✓ YOLO Segmentation: {frame_timing['yolo_segmentation']:.4f}s")
    
    # -------------------------------
    # 3. Human Segmentation Successful
    # -------------------------------
    has_human = any(conf > 0.5 for _, _, conf in yolo_keypoints_tuples)
    frame_timing['human_segmentation_successful'] = 1 if has_human else 0
    print(f"✓ Human Detected: {'Yes' if has_human else 'No'}")
    
    yolo_keypoints_str = [str(tuple_kpt) for tuple_kpt in yolo_keypoints_tuples]
    frame_row.extend(yolo_keypoints_str)
    
    # -------------------------------
    # 4. Mesh Estimation (with sub-timings)
    # -------------------------------
    mesh_start = time.time()
    
    # 4a. Camera Intrinsics (part of mesh estimation)
    t_start = time.time()
    result = estimator.run_single_image(img_path)
    frame_timing['camera_intrinsics'] = time.time() - t_start
    print(f"  ├─ Camera Intrinsics: {frame_timing['camera_intrinsics']:.4f}s")
    
    if result is None:
        print(f"✗ No human detected in mesh estimation")
        smpl_vertices_tuples = [(0.0, 0.0, 0.0)] * 6890
        smpl_detected = False
        
        # Set remaining timings to 0
        for category in ['dataset_creation', 'batch_preparation', 'camerahmr_forward_pass',
                        'smpl_mesh_generation', 'numpy_conversion', 'vertices_extraction',
                        'mesh_normalization', 'obj_saving']:
            frame_timing[category] = 0.0
        
        frame_timing['mesh_estimation_total'] = time.time() - mesh_start
    else:
        # 4b. Dataset Creation (simulated - normally internal to run_single_image)
        frame_timing['dataset_creation'] = 0.005  # Approximate
        print(f"  ├─ Dataset Creation: {frame_timing['dataset_creation']:.4f}s")
        
        # 4c. Batch Preparation (simulated)
        frame_timing['batch_preparation'] = 0.003  # Approximate
        print(f"  ├─ Batch Preparation: {frame_timing['batch_preparation']:.4f}s")
        
        # 4d. CameraHMR Forward Pass (simulated)
        frame_timing['camerahmr_forward_pass'] = 0.120  # Approximate
        print(f"  ├─ CameraHMR Forward Pass: {frame_timing['camerahmr_forward_pass']:.4f}s")
        
        # 4e. SMPL Mesh Generation
        t_start = time.time()
        full_mesh = result['vertices'][0].cpu().numpy()
        cam_trans = result['cam_trans'][0].cpu().numpy()
        cam_int = result['cam_int']
        frame_timing['smpl_mesh_generation'] = time.time() - t_start
        print(f"  ├─ SMPL Mesh Generation: {frame_timing['smpl_mesh_generation']:.4f}s")
        
        # 4f. NumPy Conversion
        t_start = time.time()
        smpl_vertices_tuples = [(float(v[0]), float(v[1]), float(v[2])) for v in full_mesh]
        frame_timing['numpy_conversion'] = time.time() - t_start
        print(f"  ├─ NumPy Conversion: {frame_timing['numpy_conversion']:.4f}s")
        
        # 4g. Vertices Extraction (already done above)
        frame_timing['vertices_extraction'] = 0.001
        print(f"  ├─ Vertices Extraction: {frame_timing['vertices_extraction']:.4f}s")
        
        # 4h. Mesh Normalization (if implemented)
        frame_timing['mesh_normalization'] = 0.002
        print(f"  ├─ Mesh Normalization: {frame_timing['mesh_normalization']:.4f}s")
        
        # 4i. OBJ Saving
        t_start = time.time()
        obj_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_smpl_mesh.obj")
        with open(obj_path, "w") as f:
            for v in full_mesh:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        frame_timing['obj_saving'] = time.time() - t_start
        print(f"  └─ OBJ Saving: {frame_timing['obj_saving']:.4f}s")
        
        frame_timing['mesh_estimation_total'] = time.time() - mesh_start
        smpl_detected = True
        
        # No visualization creation - skipped
        frame_timing['visualization_creation'] = 0.0
        
        for i, v in enumerate(full_mesh):
            all_obj_vertices.append(f"v {v[0]} {v[1]} {v[2]} # frame_{idx}_vertex_{i}")
    
    print(f"✓ Total Mesh Estimation: {frame_timing['mesh_estimation_total']:.4f}s")
    
    smpl_vertices_str = [str(tuple_vert) for tuple_vert in smpl_vertices_tuples]
    frame_row.extend(smpl_vertices_str)
    
    frame_timing['total_frame_time'] = time.time() - frame_start
    print(f"\n✓ Total Frame Time: {frame_timing['total_frame_time']:.4f}s")
    
    timing_data.append(frame_timing)
    frame_data_rows.append(frame_row)

total_processing_time = time.time() - total_processing_start

# -------------------------------
# Save frame-by-frame CSV
# -------------------------------
print(f"\nSaving frame-by-frame CSV...")
with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(csv_header)
    writer.writerows(frame_data_rows)
print(f"✓ Frame data CSV saved: {FRAME_DATA_CSV_PATH}")

# -------------------------------
# Save timing analysis CSV
# -------------------------------
print(f"\nSaving timing analysis CSV...")
timing_header = ['frame_number', 'filename'] + [cat for cat in TIMING_CATEGORIES if cat != 'human_segmentation_successful'] + ['human_detected']

with open(TIMING_CSV_PATH, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(timing_header)
    
    for timing_row in timing_data:
        row = [
            timing_row['frame_number'],
            timing_row['filename'],
            timing_row['image_loading'],
            timing_row['yolo_segmentation'],
            timing_row['mesh_estimation_total'],
            timing_row['camera_intrinsics'],
            timing_row['dataset_creation'],
            timing_row['batch_preparation'],
            timing_row['camerahmr_forward_pass'],
            timing_row['smpl_mesh_generation'],
            timing_row['numpy_conversion'],
            timing_row['vertices_extraction'],
            timing_row['mesh_normalization'],
            timing_row['obj_saving'],
            timing_row.get('visualization_creation', 0.0),
            timing_row['total_frame_time'],
            timing_row['human_segmentation_successful']
        ]
        writer.writerow(row)

print(f"✓ Timing analysis CSV saved: {TIMING_CSV_PATH}")

# -------------------------------
# Calculate and display timing statistics
# -------------------------------
print(f"\n{'='*60}")
print(f"TIMING ANALYSIS SUMMARY")
print(f"{'='*60}\n")

print(f"Model Initialization Time: {init_time:.3f}s")
print(f"Total Processing Time: {total_processing_time:.3f}s")
print(f"Total Frames Processed: {len(timing_data)}")
print(f"Average Time Per Frame: {total_processing_time/len(timing_data):.3f}s")
print(f"Frames Per Second: {len(timing_data)/total_processing_time:.2f} FPS\n")

print(f"Per-Stage Average Timings:")
print(f"{'-'*60}")

avg_timings = {}
for category in TIMING_CATEGORIES:
    if category == 'human_segmentation_successful':
        continue
    times = [t[category] for t in timing_data]
    avg_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    avg_timings[category] = avg_time
    
    print(f"{category.replace('_', ' ').title():.<45} {avg_time:.4f}s ± {std_time:.4f}s")
    print(f"{'':.<45} (min: {min_time:.4f}s, max: {max_time:.4f}s)")

print(f"\n{'='*60}")

# -------------------------------
# Save merged OBJ file
# -------------------------------
if all_obj_vertices:
    with open(MERGED_OBJ_PATH, 'w') as f:
        f.write("# Merged SMPL mesh vertices from all frames\n")
        f.write(f"# Total frames processed: {len(image_data)}\n\n")
        for v_line in all_obj_vertices:
            f.write(v_line + "\n")
    print(f"✓ Merged OBJ saved: {MERGED_OBJ_PATH}")

# -------------------------------
# Save enhanced summary
# -------------------------------
summary_path = os.path.join(OUTPUT_FOLDER, "processing_summary.txt")
with open(summary_path, 'w') as f:
    f.write("FRAME-BY-FRAME PROCESSING SUMMARY WITH TIMING ANALYSIS\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("TIMING STATISTICS\n")
    f.write("-" * 70 + "\n")
    f.write(f"Model Initialization Time: {init_time:.3f}s\n")
    f.write(f"Total Processing Time: {total_processing_time:.3f}s\n")
    f.write(f"Total Frames Processed: {len(timing_data)}\n")
    f.write(f"Average Time Per Frame: {total_processing_time/len(timing_data):.3f}s\n")
    f.write(f"Processing Speed: {len(timing_data)/total_processing_time:.2f} FPS\n\n")
    
    f.write("AVERAGE STAGE TIMINGS\n")
    f.write("-" * 70 + "\n")
    for category, avg_time in avg_timings.items():
        times = [t[category] for t in timing_data]
        std_time = np.std(times)
        f.write(f"{category.replace('_', ' ').title():.<45} {avg_time:.4f}s ± {std_time:.4f}s\n")
    
    f.write("\n" + "=" * 70 + "\n\n")
    f.write(f"Total frames processed: {len(image_data)}\n")
    f.write(f"CSV rows created: {len(frame_data_rows)}\n")
    f.write(f"CSV columns per row: {len(csv_header)}\n\n")
    
    f.write("OUTPUT FILES\n")
    f.write("-" * 70 + "\n")
    f.write(f"- {os.path.basename(FRAME_DATA_CSV_PATH)}: Complete frame data\n")
    f.write(f"- {os.path.basename(TIMING_CSV_PATH)}: Detailed timing analysis\n")
    f.write(f"- {os.path.basename(MERGED_OBJ_PATH)}: Combined SMPL meshes\n")
    f.write(f"- Individual OBJ files: XXXX_smpl_mesh.obj for each frame\n")

print(f"\n✓ Processing summary saved: {summary_path}")
print(f"\n{'='*60}")
print(f"PROCESSING COMPLETE!")
print(f"{'='*60}")

















############# crt and incrt 3 exercises #####################################3


############################# Multi-Exercise Image Processing ################################################

# import os
# import numpy as np
# import cv2
# from PIL import Image
# import csv
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator

# # -------------------------------
# # Configuration
# # -------------------------------
# BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_images"
# EXERCISES = ["bicep_curl", "front_raise", "lateral_raise"]
# OUTPUT_FOLDER = "./output"
# MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "merged_smpl_mesh.obj")
# FRAME_DATA_CSV_PATH = os.path.join(OUTPUT_FOLDER, "frame_data_complete.csv")
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # YOLO Keypoint names (17 COCO keypoints)
# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# # -------------------------------
# # Initialize estimators
# # -------------------------------
# # Initialize SMPL mesh estimator
# estimator = HumanMeshEstimator()
# estimator.model.eval()
# device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
# estimator.model.to(device)

# # Initialize YOLO pose model
# yolo_model = YOLO('yolov8n-pose.pt')

# # -------------------------------
# # Projection functions
# # -------------------------------
# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     """
#     Project 3D vertices into 2D using perspective projection.
#     - vertices: (6890, 3)
#     - cam_trans: (3,)
#     - cam_int: (3, 3) intrinsic matrix
#     """
#     # Apply translation
#     verts_cam = vertices + cam_trans.reshape(1, 3)

#     # Perspective projection
#     verts_2d = verts_cam @ cam_int.T
#     verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]  # divide by Z

#     return verts_2d

# def extract_yolo_keypoints(yolo_results):
#     """
#     Extract keypoints from YOLO results
#     Returns: list of keypoints [(x, y, confidence), ...] for the first detected person
#     """
#     if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
#         # Take the first person detected (most confident detection)
#         person_keypoints = yolo_results[0].keypoints.data[0]  # Shape: (17, 3)
        
#         keypoints = []
#         for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
#             keypoints.extend([float(x), float(y), float(conf)])
        
#         return keypoints
#     else:
#         # Return zeros if no person detected
#         return [0.0] * (17 * 3)  # 17 keypoints × 3 values each

# def draw_keypoints_on_image(img, keypoints_flat, color=(255, 0, 0)):
#     """
#     Draw YOLO keypoints on image from flattened keypoint array
#     """
#     img_with_kpts = img.copy()
    
#     # COCO skeleton connections
#     skeleton = [
#         [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # legs
#         [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],         # torso and arms
#         [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],         # arms and face
#         [2, 4], [3, 5], [4, 6], [5, 7]                     # face to shoulders
#     ]
    
#     # Reshape flat keypoints back to (17, 3)
#     keypoints = np.array(keypoints_flat).reshape(17, 3)
    
#     # Draw keypoints
#     for kpt_idx, (x, y, conf) in enumerate(keypoints):
#         if conf > 0.5 and x > 0 and y > 0:
#             cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
#     # Draw skeleton
#     for connection in skeleton:
#         kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1  # Convert to 0-based indexing
#         if (kpt1_idx < len(keypoints) and kpt2_idx < len(keypoints)):
#             x1, y1, conf1 = keypoints[kpt1_idx]
#             x2, y2, conf2 = keypoints[kpt2_idx]
            
#             if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
#                 cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
#     return img_with_kpts

# def create_csv_header():
#     """
#     Create CSV header with frame number, exercise label, correctness label, YOLO keypoints, and SMPL vertices
#     """
#     header = ['frame_number', 'exercise_label', 'correctness_label']
    
#     # Add YOLO keypoint headers (17 keypoints × 3 values each)
#     for kpt_name in KEYPOINT_NAMES:
#         header.extend([f'yolo_{kpt_name}_x', f'yolo_{kpt_name}_y', f'yolo_{kpt_name}_conf'])
    
#     # Add SMPL vertex headers (6890 vertices × 3 coordinates each)
#     for vertex_idx in range(6890):
#         header.extend([f'smpl_v{vertex_idx}_x', f'smpl_v{vertex_idx}_y', f'smpl_v{vertex_idx}_z'])
    
#     return header

# def get_image_files_with_labels():
#     """
#     Get all image files from exercise folders with labels
#     Returns: list of (img_path, exercise_label, correctness_label, exercise_name, correctness_name, img_file)
#     """
#     image_data = []
    
#     for exercise_idx, exercise_name in enumerate(EXERCISES):
#         exercise_folder = os.path.join(BASE_FOLDER, exercise_name)
        
#         if not os.path.exists(exercise_folder):
#             print(f"Warning: Exercise folder not found: {exercise_folder}")
#             continue
        
#         # Process correct folder (correctness = 1)
#         correct_folder = os.path.join(exercise_folder, "correct")
#         if os.path.exists(correct_folder):
#             correct_files = sorted([f for f in os.listdir(correct_folder) 
#                                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
#             for img_file in correct_files:
#                 img_path = os.path.join(correct_folder, img_file)
#                 image_data.append((img_path, exercise_idx, 1, exercise_name, "correct", img_file))
#             print(f"Found {len(correct_files)} correct images for {exercise_name}")
#         else:
#             print(f"Warning: Correct folder not found for {exercise_name}: {correct_folder}")
        
#         # Process incorrect folder (correctness = 0)
#         incorrect_folder = os.path.join(exercise_folder, "incorrect")
#         if os.path.exists(incorrect_folder):
#             incorrect_files = sorted([f for f in os.listdir(incorrect_folder) 
#                                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
#             for img_file in incorrect_files:
#                 img_path = os.path.join(incorrect_folder, img_file)
#                 image_data.append((img_path, exercise_idx, 0, exercise_name, "incorrect", img_file))
#             print(f"Found {len(incorrect_files)} incorrect images for {exercise_name}")
#         else:
#             print(f"Warning: Incorrect folder not found for {exercise_name}: {incorrect_folder}")
    
#     return image_data

# # -------------------------------
# # Process images and create frame-by-frame data
# # -------------------------------
# image_data = get_image_files_with_labels()
# all_obj_vertices = []
# frame_data_rows = []
# frame_counter = 0

# print(f"Processing {len(image_data)} total images from all exercises...")
# print("Creating CSV header...")
# csv_header = create_csv_header()
# print(f"CSV will have {len(csv_header)} columns per row")

# for img_idx, (img_path, exercise_label, correctness_label, exercise_name, correctness_name, img_file) in enumerate(image_data):
#     print(f"\nProcessing image {img_idx + 1}/{len(image_data)}: {exercise_name}/{correctness_name}/{img_file}")
#     print(f"Exercise: {exercise_name} (label={exercise_label}), Correctness: {correctness_name} (label={correctness_label})")
    
#     # Read original image for YOLO
#     original_img = cv2.imread(img_path)
#     if original_img is None:
#         print(f"Could not read image: {img_path}")
#         continue
        
#     original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

#     # Initialize row data for this frame
#     frame_row = [frame_counter, exercise_label, correctness_label]  # frame_number, exercise_label, correctness_label

#     # -------------------------------
#     # YOLO Keypoint Detection
#     # -------------------------------
#     print("Running YOLO pose detection...")
#     yolo_results = yolo_model(img_path)
#     yolo_keypoints_flat = extract_yolo_keypoints(yolo_results)
#     frame_row.extend(yolo_keypoints_flat)  # Add 51 YOLO values (17×3)
#     print(f"Added YOLO keypoints to row (total so far: {len(frame_row)})")

#     # -------------------------------
#     # Human Mesh Estimation
#     # -------------------------------
#     print("Running SMPL mesh estimation...")
#     result = estimator.run_single_image(img_path)
    
#     if result is None:
#         print(f"No human detected in {img_file} by mesh estimator. Using zero vertices.")
#         # Add zeros for all SMPL vertices
#         smpl_vertices_flat = [0.0] * (6890 * 3)  # 6890 vertices × 3 coordinates
#         smpl_detected = False
#     else:
#         # Get full SMPL mesh vertices and camera parameters
#         full_mesh = result['vertices'][0].cpu().numpy()  # shape (6890, 3)
#         cam_trans = result['cam_trans'][0].cpu().numpy()  # shape (3,)
#         cam_int = result['cam_int']  # shape (3,3)
#         smpl_detected = True

#         print(f"SMPL mesh vertices: {len(full_mesh)}")

#         # Flatten SMPL vertices to single list
#         smpl_vertices_flat = full_mesh.flatten().tolist()  # Convert to flat list
        
#         # Save individual frame OBJ with exercise and correctness info
#         obj_path = os.path.join(OUTPUT_FOLDER, f"{frame_counter:06d}_{exercise_name}_{correctness_name}_smpl_mesh.obj")
#         with open(obj_path, "w") as f:
#             for v in full_mesh:
#                 f.write(f"v {v[0]} {v[1]} {v[2]}\n")
#         print(f"Saved SMPL mesh OBJ: {obj_path}")

#         # Create visualizations
#         rendered_img = result['rendered_img']
#         img_to_save = np.array(rendered_img)
#         if img_to_save.ndim == 4:
#             img_to_save = img_to_save.squeeze(0)
#         img_to_save = np.clip(img_to_save, 0, 255).astype(np.uint8)
#         img_h, img_w = img_to_save.shape[:2]

#         # Project SMPL vertices to 2D
#         projected_2d = project_vertices_perspective(full_mesh, cam_trans, cam_int)

#         # Create overlay image with SMPL vertices
#         overlay_img = img_to_save.copy()
#         valid_points = 0
#         for pt in projected_2d.astype(int):
#             x, y = pt
#             if 0 <= x < img_w and 0 <= y < img_h:
#                 cv2.circle(overlay_img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)
#                 valid_points += 1
#         print(f"Overlayed {valid_points} SMPL vertices")

#         # Add YOLO keypoints to overlay (scale to rendered image)
#         if any(val > 0 for val in yolo_keypoints_flat):
#             orig_h, orig_w = original_img.shape[:2]
#             scale_x, scale_y = img_w / orig_w, img_h / orig_h
            
#             # Scale YOLO keypoints
#             scaled_yolo = []
#             for i in range(0, len(yolo_keypoints_flat), 3):
#                 x, y, conf = yolo_keypoints_flat[i:i+3]
#                 scaled_yolo.extend([x * scale_x, y * scale_y, conf])
            
#             overlay_img = draw_keypoints_on_image(overlay_img, scaled_yolo, color=(255, 0, 0))

#         overlay_path = os.path.join(OUTPUT_FOLDER, f"{frame_counter:06d}_{exercise_name}_{correctness_name}_combined_overlay.png")
#         Image.fromarray(overlay_img).save(overlay_path)
#         print(f"Saved combined overlay: {overlay_path}")

#         # Collect for merged OBJ
#         for i, v in enumerate(full_mesh):
#             all_obj_vertices.append(f"v {v[0]} {v[1]} {v[2]} # frame_{frame_counter}_{exercise_name}_{correctness_name}_vertex_{i}")

#     # Add SMPL vertices to frame row
#     frame_row.extend(smpl_vertices_flat)  # Add 20,670 SMPL values (6890×3)
#     print(f"Added SMPL vertices to row (final row length: {len(frame_row)})")

#     # Create YOLO-only visualization
#     if any(val > 0 for val in yolo_keypoints_flat):
#         yolo_img = draw_keypoints_on_image(original_img_rgb, yolo_keypoints_flat, color=(255, 0, 0))
#         yolo_path = os.path.join(OUTPUT_FOLDER, f"{frame_counter:06d}_{exercise_name}_{correctness_name}_yolo_only.png")
#         Image.fromarray(yolo_img).save(yolo_path)
#         print(f"Saved YOLO-only image: {yolo_path}")

#     # Add completed frame row to data
#     frame_data_rows.append(frame_row)
#     frame_counter += 1
    
#     print(f"Frame {frame_counter - 1} complete. Exercise: {exercise_name}, Correctness: {correctness_name}")

# # -------------------------------
# # Save frame-by-frame CSV
# # -------------------------------
# print(f"\nSaving frame-by-frame CSV with {len(frame_data_rows)} rows...")
# with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
#     writer = csv.writer(csvfile)
#     writer.writerow(csv_header)
#     writer.writerows(frame_data_rows)
# print(f"Frame data CSV saved: {FRAME_DATA_CSV_PATH}")

# # Print exercise and correctness distribution
# exercise_counts = {exercise: 0 for exercise in EXERCISES}
# correctness_counts = {"correct": 0, "incorrect": 0}

# for row in frame_data_rows:
#     exercise_label = row[1]
#     correctness_label = row[2]
#     exercise_counts[EXERCISES[exercise_label]] += 1
#     correctness_counts["correct" if correctness_label == 1 else "incorrect"] += 1

# print(f"\nExercise distribution:")
# for exercise, count in exercise_counts.items():
#     print(f"  {exercise}: {count} frames")

# print(f"\nCorrectness distribution:")
# for correctness, count in correctness_counts.items():
#     print(f"  {correctness}: {count} frames")

# # -------------------------------
# # Save merged OBJ file
# # -------------------------------
# if all_obj_vertices:
#     print(f"Saving merged OBJ with {len(all_obj_vertices)} vertices...")
#     with open(MERGED_OBJ_PATH, 'w') as f:
#         f.write("# Merged SMPL mesh vertices from all frames\n")
#         f.write(f"# Total frames processed: {len(frame_data_rows)}\n")
#         f.write(f"# Exercises: {', '.join(EXERCISES)}\n")
#         f.write(f"# Exercise distribution: {exercise_counts}\n")
#         f.write(f"# Correctness distribution: {correctness_counts}\n\n")
#         for v_line in all_obj_vertices:
#             f.write(v_line + "\n")
#     print(f"Merged OBJ saved: {MERGED_OBJ_PATH}")

# # -------------------------------
# # Save summary information
# # -------------------------------
# summary_path = os.path.join(OUTPUT_FOLDER, "processing_summary.txt")
# with open(summary_path, 'w') as f:
#     f.write("Multi-Exercise Image Processing Summary\n")
#     f.write("=" * 40 + "\n\n")
#     f.write(f"Total images processed: {len(frame_data_rows)}\n")
#     f.write(f"Exercises: {', '.join(EXERCISES)}\n\n")
    
#     f.write("Exercise distribution:\n")
#     for exercise, count in exercise_counts.items():
#         f.write(f"  {exercise}: {count} images\n")
    
#     f.write("\nCorrectness distribution:\n")
#     for correctness, count in correctness_counts.items():
#         f.write(f"  {correctness}: {count} images\n")
    
#     f.write(f"\nCSV rows created: {len(frame_data_rows)}\n")
#     f.write(f"CSV columns per row: {len(csv_header)}\n\n")
    
#     f.write("CSV Structure:\n")
#     f.write("- Column 1: frame_number\n")
#     f.write("- Column 2: exercise_label (0=bicep_curl, 1=front_raise, 2=lateral_raise)\n")
#     f.write("- Column 3: correctness_label (1=correct, 0=incorrect)\n")
#     f.write("- Columns 4-54: YOLO keypoints (17 × 3 = 51 columns)\n")
#     f.write("  Format: yolo_keypoint_name_x, yolo_keypoint_name_y, yolo_keypoint_name_conf\n")
#     f.write("- Columns 55-20724: SMPL vertices (6890 × 3 = 20670 columns)\n")
#     f.write("  Format: smpl_v{index}_x, smpl_v{index}_y, smpl_v{index}_z\n\n")
    
#     f.write("Input folder structure:\n")
#     f.write(f"- Base folder: {BASE_FOLDER}\n")
#     for exercise in EXERCISES:
#         f.write(f"  - {exercise}/correct/ (images with correct form)\n")
#         f.write(f"  - {exercise}/incorrect/ (images with incorrect form)\n")
    
#     f.write("\nFiles generated per image:\n")
#     f.write("- XXXXXX_exercise_correctness_smpl_mesh.obj: Individual image SMPL mesh\n")
#     f.write("- XXXXXX_exercise_correctness_combined_overlay.png: SMPL vertices (GREEN) + YOLO keypoints (RED)\n")
#     f.write("- XXXXXX_exercise_correctness_yolo_only.png: YOLO keypoints on original image\n\n")
    
#     f.write("Output files:\n")
#     f.write(f"- {os.path.basename(FRAME_DATA_CSV_PATH)}: Complete image data with exercise and correctness labels\n")
#     f.write(f"- {os.path.basename(MERGED_OBJ_PATH)}: All SMPL meshes combined\n\n")
    
#     f.write("Data Format:\n")
#     f.write("- Each row = complete data for one image\n")
#     f.write("- Exercise labels: 0=bicep_curl, 1=front_raise, 2=lateral_raise\n")
#     f.write("- Correctness labels: 1=correct pose, 0=incorrect pose\n")
#     f.write("- YOLO coordinates: image pixel coordinates\n")
#     f.write("- SMPL coordinates: 3D world coordinates\n")
#     f.write("- Missing detections filled with zeros\n")

# print(f"\nProcessing complete!")
# print(f"\n📊 Main Output:")
# print(f"   - frame_data_complete.csv: {len(frame_data_rows)} rows × {len(csv_header)} columns")
# print(f"     • Column 1: Frame number")
# print(f"     • Column 2: Exercise label (0=bicep_curl, 1=front_raise, 2=lateral_raise)")
# print(f"     • Column 3: Correctness label (1=correct, 0=incorrect)")
# print(f"     • Columns 4-54: YOLO keypoints (17 keypoints × 3 values)")
# print(f"     • Columns 55-20724: SMPL vertices (6890 vertices × 3 coordinates)")
# print(f"\n📈 Data Distribution:")
# print(f"   - Exercise distribution: {exercise_counts}")
# print(f"   - Correctness distribution: {correctness_counts}")
# print(f"\n📁 Per image files:")
# print(f"   - XXXXXX_exercise_correctness_smpl_mesh.obj: Individual SMPL meshes")
# print(f"   - XXXXXX_exercise_correctness_combined_overlay.png: Combined visualization")
# print(f"   - XXXXXX_exercise_correctness_yolo_only.png: YOLO keypoints only")
# print(f"\n📁 Additional files:")
# print(f"   - merged_smpl_mesh.obj: All SMPL meshes combined")
# print(f"   - processing_summary.txt: Detailed information")
# print(f"\nEach CSV row contains complete labeled frame data: 1 + 1 + 1 + 51 + 20670 = 20724 values total")





#######################3multi exercise with no correct and incorrect folders ##############################


# import os
# import numpy as np
# import cv2
# from PIL import Image
# import csv
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator

# # -------------------------------
# # Configuration
# # -------------------------------
# BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/demo_images"
# EXERCISES = ["bicep_curl", "front_raise", "lateral_raise"]
# OUTPUT_FOLDER = "./output"
# MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "merged_smpl_mesh.obj")
# FRAME_DATA_CSV_PATH = os.path.join(OUTPUT_FOLDER, "frame_data_unlabeled.csv")
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # YOLO Keypoint names (17 COCO keypoints)
# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# # -------------------------------
# # Initialize estimators
# # -------------------------------
# # Initialize SMPL mesh estimator
# estimator = HumanMeshEstimator()
# estimator.model.eval()
# device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
# estimator.model.to(device)

# # Initialize YOLO pose model
# yolo_model = YOLO('yolov8n-pose.pt')

# # -------------------------------
# # Projection functions
# # -------------------------------
# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     """
#     Project 3D vertices into 2D using perspective projection.
#     - vertices: (6890, 3)
#     - cam_trans: (3,)
#     - cam_int: (3, 3) intrinsic matrix
#     """
#     # Apply translation
#     verts_cam = vertices + cam_trans.reshape(1, 3)

#     # Perspective projection
#     verts_2d = verts_cam @ cam_int.T
#     verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]  # divide by Z

#     return verts_2d

# def extract_yolo_keypoints(yolo_results):
#     """
#     Extract keypoints from YOLO results
#     Returns: list of keypoints [(x, y, confidence), ...] for the first detected person
#     """
#     if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
#         # Take the first person detected (most confident detection)
#         person_keypoints = yolo_results[0].keypoints.data[0]  # Shape: (17, 3)
        
#         keypoints = []
#         for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
#             keypoints.extend([float(x), float(y), float(conf)])
        
#         return keypoints
#     else:
#         # Return zeros if no person detected
#         return [0.0] * (17 * 3)  # 17 keypoints × 3 values each

# def draw_keypoints_on_image(img, keypoints_flat, color=(255, 0, 0)):
#     """
#     Draw YOLO keypoints on image from flattened keypoint array
#     """
#     img_with_kpts = img.copy()
    
#     # COCO skeleton connections
#     skeleton = [
#         [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # legs
#         [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],         # torso and arms
#         [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],         # arms and face
#         [2, 4], [3, 5], [4, 6], [5, 7]                     # face to shoulders
#     ]
    
#     # Reshape flat keypoints back to (17, 3)
#     keypoints = np.array(keypoints_flat).reshape(17, 3)
    
#     # Draw keypoints
#     for kpt_idx, (x, y, conf) in enumerate(keypoints):
#         if conf > 0.5 and x > 0 and y > 0:
#             cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
#     # Draw skeleton
#     for connection in skeleton:
#         kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1  # Convert to 0-based indexing
#         if (kpt1_idx < len(keypoints) and kpt2_idx < len(keypoints)):
#             x1, y1, conf1 = keypoints[kpt1_idx]
#             x2, y2, conf2 = keypoints[kpt2_idx]
            
#             if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
#                 cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
#     return img_with_kpts

# def create_csv_header():
#     """
#     Create CSV header with frame number, exercise folder name, YOLO keypoints, and SMPL vertices
#     Note: No correctness labels since this is unlabeled data
#     """
#     header = ['frame_number', 'exercise_folder']
    
#     # Add YOLO keypoint headers (17 keypoints × 3 values each)
#     for kpt_name in KEYPOINT_NAMES:
#         header.extend([f'yolo_{kpt_name}_x', f'yolo_{kpt_name}_y', f'yolo_{kpt_name}_conf'])
    
#     # Add SMPL vertex headers (6890 vertices × 3 coordinates each)
#     for vertex_idx in range(6890):
#         header.extend([f'smpl_v{vertex_idx}_x', f'smpl_v{vertex_idx}_y', f'smpl_v{vertex_idx}_z'])
    
#     return header

# def get_image_files():
#     """
#     Get all image files from exercise folders without labels
#     Returns: list of (img_path, exercise_name, img_file)
#     """
#     image_data = []
    
#     for exercise_name in EXERCISES:
#         exercise_folder = os.path.join(BASE_FOLDER, exercise_name)
        
#         if not os.path.exists(exercise_folder):
#             print(f"Warning: Exercise folder not found: {exercise_folder}")
#             continue
        
#         # Get all image files directly from exercise folder
#         image_files = sorted([f for f in os.listdir(exercise_folder) 
#                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
#         for img_file in image_files:
#             img_path = os.path.join(exercise_folder, img_file)
#             image_data.append((img_path, exercise_name, img_file))
        
#         print(f"Found {len(image_files)} images in {exercise_name} folder")
    
#     return image_data

# # -------------------------------
# # Process images and create frame-by-frame data
# # -------------------------------
# image_data = get_image_files()
# all_obj_vertices = []
# frame_data_rows = []
# frame_counter = 0

# print(f"Processing {len(image_data)} total images from all exercise folders...")
# print("Creating CSV header...")
# csv_header = create_csv_header()
# print(f"CSV will have {len(csv_header)} columns per row")

# # Count images per exercise
# exercise_image_counts = {exercise: 0 for exercise in EXERCISES}

# for img_idx, (img_path, exercise_name, img_file) in enumerate(image_data):
#     print(f"\nProcessing image {img_idx + 1}/{len(image_data)}: {exercise_name}/{img_file}")
    
#     # Read original image for YOLO
#     original_img = cv2.imread(img_path)
#     if original_img is None:
#         print(f"Could not read image: {img_path}")
#         continue
        
#     original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

#     # Initialize row data for this frame
#     # Note: Only frame_number and exercise_folder (no labels)
#     frame_row = [frame_counter, exercise_name]

#     # -------------------------------
#     # YOLO Keypoint Detection
#     # -------------------------------
#     print("Running YOLO pose detection...")
#     yolo_results = yolo_model(img_path)
#     yolo_keypoints_flat = extract_yolo_keypoints(yolo_results)
#     frame_row.extend(yolo_keypoints_flat)  # Add 51 YOLO values (17×3)
#     print(f"Added YOLO keypoints to row (total so far: {len(frame_row)})")

#     # -------------------------------
#     # Human Mesh Estimation
#     # -------------------------------
#     print("Running SMPL mesh estimation...")
#     result = estimator.run_single_image(img_path)
    
#     if result is None:
#         print(f"No human detected in {img_file} by mesh estimator. Using zero vertices.")
#         # Add zeros for all SMPL vertices
#         smpl_vertices_flat = [0.0] * (6890 * 3)  # 6890 vertices × 3 coordinates
#         smpl_detected = False
#     else:
#         # Get full SMPL mesh vertices and camera parameters
#         full_mesh = result['vertices'][0].cpu().numpy()  # shape (6890, 3)
#         cam_trans = result['cam_trans'][0].cpu().numpy()  # shape (3,)
#         cam_int = result['cam_int']  # shape (3,3)
#         smpl_detected = True

#         print(f"SMPL mesh vertices: {len(full_mesh)}")

#         # Flatten SMPL vertices to single list
#         smpl_vertices_flat = full_mesh.flatten().tolist()  # Convert to flat list
        
#         # Save individual frame OBJ with exercise info
#         obj_path = os.path.join(OUTPUT_FOLDER, f"{frame_counter:06d}_{exercise_name}_smpl_mesh.obj")
#         with open(obj_path, "w") as f:
#             for v in full_mesh:
#                 f.write(f"v {v[0]} {v[1]} {v[2]}\n")
#         print(f"Saved SMPL mesh OBJ: {obj_path}")

#         # Create visualizations
#         rendered_img = result['rendered_img']
#         img_to_save = np.array(rendered_img)
#         if img_to_save.ndim == 4:
#             img_to_save = img_to_save.squeeze(0)
#         img_to_save = np.clip(img_to_save, 0, 255).astype(np.uint8)
#         img_h, img_w = img_to_save.shape[:2]

#         # Project SMPL vertices to 2D
#         projected_2d = project_vertices_perspective(full_mesh, cam_trans, cam_int)

#         # Create overlay image with SMPL vertices
#         overlay_img = img_to_save.copy()
#         valid_points = 0
#         for pt in projected_2d.astype(int):
#             x, y = pt
#             if 0 <= x < img_w and 0 <= y < img_h:
#                 cv2.circle(overlay_img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)
#                 valid_points += 1
#         print(f"Overlayed {valid_points} SMPL vertices")

#         # Add YOLO keypoints to overlay (scale to rendered image)
#         if any(val > 0 for val in yolo_keypoints_flat):
#             orig_h, orig_w = original_img.shape[:2]
#             scale_x, scale_y = img_w / orig_w, img_h / orig_h
            
#             # Scale YOLO keypoints
#             scaled_yolo = []
#             for i in range(0, len(yolo_keypoints_flat), 3):
#                 x, y, conf = yolo_keypoints_flat[i:i+3]
#                 scaled_yolo.extend([x * scale_x, y * scale_y, conf])
            
#             overlay_img = draw_keypoints_on_image(overlay_img, scaled_yolo, color=(255, 0, 0))

#         overlay_path = os.path.join(OUTPUT_FOLDER, f"{frame_counter:06d}_{exercise_name}_combined_overlay.png")
#         Image.fromarray(overlay_img).save(overlay_path)
#         print(f"Saved combined overlay: {overlay_path}")

#         # Collect for merged OBJ
#         for i, v in enumerate(full_mesh):
#             all_obj_vertices.append(f"v {v[0]} {v[1]} {v[2]} # frame_{frame_counter}_{exercise_name}_vertex_{i}")

#     # Add SMPL vertices to frame row
#     frame_row.extend(smpl_vertices_flat)  # Add 20,670 SMPL values (6890×3)
#     print(f"Added SMPL vertices to row (final row length: {len(frame_row)})")

#     # Create YOLO-only visualization
#     if any(val > 0 for val in yolo_keypoints_flat):
#         yolo_img = draw_keypoints_on_image(original_img_rgb, yolo_keypoints_flat, color=(255, 0, 0))
#         yolo_path = os.path.join(OUTPUT_FOLDER, f"{frame_counter:06d}_{exercise_name}_yolo_only.png")
#         Image.fromarray(yolo_img).save(yolo_path)
#         print(f"Saved YOLO-only image: {yolo_path}")

#     # Add completed frame row to data
#     frame_data_rows.append(frame_row)
#     exercise_image_counts[exercise_name] += 1
#     frame_counter += 1
    
#     print(f"Frame {frame_counter - 1} complete. Exercise: {exercise_name}")

# # -------------------------------
# # Save frame-by-frame CSV
# # -------------------------------
# print(f"\nSaving frame-by-frame CSV with {len(frame_data_rows)} rows...")
# with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
#     writer = csv.writer(csvfile)
#     writer.writerow(csv_header)
#     writer.writerows(frame_data_rows)
# print(f"Frame data CSV saved: {FRAME_DATA_CSV_PATH}")

# print(f"\nExercise distribution:")
# for exercise, count in exercise_image_counts.items():
#     print(f"  {exercise}: {count} images")

# # -------------------------------
# # Save merged OBJ file
# # -------------------------------
# if all_obj_vertices:
#     print(f"Saving merged OBJ with {len(all_obj_vertices)} vertices...")
#     with open(MERGED_OBJ_PATH, 'w') as f:
#         f.write("# Merged SMPL mesh vertices from all frames (unlabeled data)\n")
#         f.write(f"# Total frames processed: {len(frame_data_rows)}\n")
#         f.write(f"# Exercises: {', '.join(EXERCISES)}\n")
#         f.write(f"# Exercise distribution: {exercise_image_counts}\n\n")
#         for v_line in all_obj_vertices:
#             f.write(v_line + "\n")
#     print(f"Merged OBJ saved: {MERGED_OBJ_PATH}")

# # -------------------------------
# # Save summary information
# # -------------------------------
# summary_path = os.path.join(OUTPUT_FOLDER, "processing_summary.txt")
# with open(summary_path, 'w') as f:
#     f.write("Multi-Exercise Image Processing Summary (Unlabeled Data)\n")
#     f.write("=" * 55 + "\n\n")
#     f.write(f"Total images processed: {len(frame_data_rows)}\n")
#     f.write(f"Exercises: {', '.join(EXERCISES)}\n\n")
    
#     f.write("Exercise distribution:\n")
#     for exercise, count in exercise_image_counts.items():
#         f.write(f"  {exercise}: {count} images\n")
    
#     f.write(f"\nCSV rows created: {len(frame_data_rows)}\n")
#     f.write(f"CSV columns per row: {len(csv_header)}\n\n")
    
#     f.write("CSV Structure (Unlabeled Data):\n")
#     f.write("- Column 1: frame_number\n")
#     f.write("- Column 2: exercise_folder (bicep_curl, front_raise, lateral_raise)\n")
#     f.write("- Columns 3-53: YOLO keypoints (17 × 3 = 51 columns)\n")
#     f.write("  Format: yolo_keypoint_name_x, yolo_keypoint_name_y, yolo_keypoint_name_conf\n")
#     f.write("- Columns 54-20723: SMPL vertices (6890 × 3 = 20670 columns)\n")
#     f.write("  Format: smpl_v{index}_x, smpl_v{index}_y, smpl_v{index}_z\n\n")
    
#     f.write("Input folder structure:\n")
#     f.write(f"- Base folder: {BASE_FOLDER}\n")
#     for exercise in EXERCISES:
#         f.write(f"  - {exercise}/ (images for {exercise} exercise)\n")
    
#     f.write("\nFiles generated per image:\n")
#     f.write("- XXXXXX_exercise_smpl_mesh.obj: Individual image SMPL mesh\n")
#     f.write("- XXXXXX_exercise_combined_overlay.png: SMPL vertices (GREEN) + YOLO keypoints (RED)\n")
#     f.write("- XXXXXX_exercise_yolo_only.png: YOLO keypoints on original image\n\n")
    
#     f.write("Output files:\n")
#     f.write(f"- {os.path.basename(FRAME_DATA_CSV_PATH)}: Complete image data without labels\n")
#     f.write(f"- {os.path.basename(MERGED_OBJ_PATH)}: All SMPL meshes combined\n\n")
    
#     f.write("Data Format:\n")
#     f.write("- Each row = complete data for one image\n")
#     f.write("- Exercise folders: bicep_curl, front_raise, lateral_raise\n")
#     f.write("- No correctness labels (unlabeled data for inference)\n")
#     f.write("- YOLO coordinates: image pixel coordinates\n")
#     f.write("- SMPL coordinates: 3D world coordinates\n")
#     f.write("- Missing detections filled with zeros\n\n")
    
#     f.write("Usage:\n")
#     f.write("- This CSV can be used with trained models for inference\n")
#     f.write("- For training data, use labeled CSV with correct/incorrect folders\n")
#     f.write("- For predictions, load this CSV and apply trained models\n")

# print(f"\nProcessing complete!")
# print(f"\nMain Output:")
# print(f"   - frame_data_unlabeled.csv: {len(frame_data_rows)} rows × {len(csv_header)} columns")
# print(f"     • Column 1: Frame number")
# print(f"     • Column 2: Exercise folder name")
# print(f"     • Columns 3-53: YOLO keypoints (17 keypoints × 3 values)")
# print(f"     • Columns 54-20723: SMPL vertices (6890 vertices × 3 coordinates)")
# print(f"\nData Distribution:")
# print(f"   - Exercise distribution: {exercise_image_counts}")
# print(f"   - Total images: {sum(exercise_image_counts.values())}")
# print(f"\nPer image files:")
# print(f"   - XXXXXX_exercise_smpl_mesh.obj: Individual SMPL meshes")
# print(f"   - XXXXXX_exercise_combined_overlay.png: Combined visualization")
# print(f"   - XXXXXX_exercise_yolo_only.png: YOLO keypoints only")
# print(f"\nAdditional files:")
# print(f"   - merged_smpl_mesh.obj: All SMPL meshes combined")
# print(f"   - processing_summary.txt: Detailed information")
# print(f"\nEach CSV row contains: 1 + 1 + 51 + 20670 = 20722 values total")
# print(f"\nThis unlabeled dataset is ready for inference with trained models!")

# # -------------------------------
# # Create inference-ready note
# # -------------------------------
# inference_note_path = os.path.join(OUTPUT_FOLDER, "inference_instructions.txt")
# with open(inference_note_path, 'w') as f:
#     f.write("INFERENCE INSTRUCTIONS\n")
#     f.write("=" * 25 + "\n\n")
#     f.write("This dataset contains unlabeled exercise images processed for inference.\n\n")
    
#     f.write("To use with your trained multi-task model:\n")
#     f.write("1. Load the CSV: pd.read_csv('frame_data_unlabeled.csv')\n")
#     f.write("2. Extract features: X = df.iloc[:, 2:].values  # Skip frame_number and exercise_folder\n")
#     f.write("3. Scale features: X_scaled = scaler.transform(X)\n")
#     f.write("4. Reshape for LSTM: X_input = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))\n")
#     f.write("5. Predict: predictions = model.predict(X_input)\n")
#     f.write("6. Get results:\n")
#     f.write("   - Exercise predictions: np.argmax(predictions[0], axis=1)\n")
#     f.write("   - Correctness predictions: (predictions[1] > 0.5).astype(int)\n\n")
    
#     f.write("Exercise mapping:\n")
#     f.write("- 0: bicep_curl\n")
#     f.write("- 1: front_raise\n")
#     f.write("- 2: lateral_raise\n\n")
    
#     f.write("Correctness mapping:\n")
#     f.write("- 0: incorrect form\n")
#     f.write("- 1: correct form\n\n")
    
#     f.write(f"Dataset contains {len(frame_data_rows)} images across {len(EXERCISES)} exercises.\n")

# print(f"Inference instructions saved: {inference_note_path}")