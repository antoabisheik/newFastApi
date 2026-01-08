# import os
# import numpy as np
# import cv2
# from PIL import Image
# import csv
# import threading
# import queue
# import time
# import glob
# import re
# from collections import deque
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator
# import signal
# import sys

# # -------------------------------
# # Configuration
# # -------------------------------
# # Create organized folder structure
# MAIN_OUTPUT_FOLDER = "./rtsp_output"
# RAW_FRAMES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "raw_frames")
# PROCESSED_IMAGES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "processed_images")
# OBJ_FILES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "obj_files")
# CSV_FILES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "csv_files")
# VIDEO_OUTPUT_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "videos")

# # Create subfolders for different types of processed images
# YOLO_ONLY_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "yolo_only")
# COMBINED_OVERLAY_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "combined_overlay")
# SMPL_RENDERED_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "smpl_rendered")

# # Create all directories
# folders_to_create = [
#     MAIN_OUTPUT_FOLDER, RAW_FRAMES_FOLDER, PROCESSED_IMAGES_FOLDER,
#     OBJ_FILES_FOLDER, CSV_FILES_FOLDER, YOLO_ONLY_FOLDER,
#     COMBINED_OVERLAY_FOLDER, SMPL_RENDERED_FOLDER, VIDEO_OUTPUT_FOLDER
# ]

# for folder in folders_to_create:
#     os.makedirs(folder, exist_ok=True)

# # File paths
# MERGED_OBJ_PATH = os.path.join(OBJ_FILES_FOLDER, "merged_smpl_mesh.obj")
# FRAME_DATA_CSV_PATH = os.path.join(CSV_FILES_FOLDER, "frame_data_complete.csv")
# PROCESSING_LOG_PATH = os.path.join(CSV_FILES_FOLDER, "processing_log.csv")
# POST_PROCESSING_LOG_PATH = os.path.join(CSV_FILES_FOLDER, "post_processing_log.csv")

# # Video output path (only combined overlay video)
# COMBINED_VIDEO_PATH = os.path.join(VIDEO_OUTPUT_FOLDER, "combined_overlay.mp4")

# # Threading configuration
# BATCH_SIZE = 64  # Collect every 64 frames for processing
# FRAME_BUFFER_SIZE = 1000  # Maximum frames to keep in raw frame buffer
# BATCH_BUFFER_SIZE = 20  # Maximum batches waiting for processing
# PROCESSING_FPS = 25  # Process frames at 15 FPS
# FRAME_SKIP_INTERVAL = 1.0 / PROCESSING_FPS  # Time between processed frames

# # Video configuration
# VIDEO_FPS = 25  # Output video frame rate
# VIDEO_CODEC = 'mp4v'  # Video codec

# # YOLO Keypoint names (17 COCO keypoints)
# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# # Global variables for thread communication
# raw_frame_queue = queue.Queue(maxsize=FRAME_BUFFER_SIZE)  # Thread 1 -> Thread 2
# batch_queue = queue.Queue(maxsize=BATCH_BUFFER_SIZE)      # Thread 2 -> Thread 3
# results_queue = queue.Queue()                             # Thread 3 -> Main
# stop_threads = threading.Event()
# processing_complete = threading.Event()

# # Global data storage for proper cleanup
# all_frame_data = []
# all_processing_log = []
# all_obj_vertices = []
# processed_frame_numbers = set()  # Track which frames have been processed

# # Frame counters for different threads
# captured_frame_count = 0
# selected_frame_count = 0
# processed_frame_count = 0

# # -------------------------------
# # Signal handler for graceful shutdown
# # -------------------------------
# def signal_handler(signum, frame):
#     print(f"\n🛑 Received signal {signum} - Initiating graceful shutdown...")
#     stop_threads.set()

# signal.signal(signal.SIGINT, signal_handler)
# signal.signal(signal.SIGTERM, signal_handler)

# # -------------------------------
# # Initialize estimators (will be done in processing thread)
# # -------------------------------
# estimator = None
# yolo_model = None

# def init_models():
#     """Initialize models in processing thread to avoid CUDA context issues"""
#     global estimator, yolo_model
    
#     try:
#         # Initialize SMPL mesh estimator
#         estimator = HumanMeshEstimator()
#         estimator.model.eval()
#         device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
#         estimator.model.to(device)
        
#         # Initialize YOLO pose model
#         yolo_model = YOLO('yolov8n-pose.pt')
#         print("Models initialized successfully")
#         return True
#     except Exception as e:
#         print(f"Error initializing models: {e}")
#         return False

# # -------------------------------
# # Utility functions
# # -------------------------------
# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     """Project 3D vertices into 2D using perspective projection."""
#     verts_cam = vertices + cam_trans.reshape(1, 3)
#     verts_2d = verts_cam @ cam_int.T
#     verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]
#     return verts_2d

# def extract_yolo_keypoints(yolo_results):
#     """Extract keypoints from YOLO results"""
#     try:
#         if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
#             person_keypoints = yolo_results[0].keypoints.data[0]
#             keypoints = []
#             for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
#                 keypoints.extend([float(x), float(y), float(conf)])
#             return keypoints
#         else:
#             return [0.0] * (17 * 3)
#     except Exception as e:
#         print(f"Error extracting YOLO keypoints: {e}")
#         return [0.0] * (17 * 3)

# def draw_keypoints_on_image(img, keypoints_flat, color=(255, 0, 0)):
#     """Draw YOLO keypoints on image from flattened keypoint array"""
#     img_with_kpts = img.copy()
    
#     skeleton = [
#         [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
#         [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
#         [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
#         [2, 4], [3, 5], [4, 6], [5, 7]
#     ]
    
#     keypoints = np.array(keypoints_flat).reshape(17, 3)
    
#     # Draw keypoints
#     for kpt_idx, (x, y, conf) in enumerate(keypoints):
#         if conf > 0.5 and x > 0 and y > 0:
#             cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
#     # Draw skeleton
#     for connection in skeleton:
#         kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1
#         if (kpt1_idx < len(keypoints) and kpt2_idx < len(keypoints)):
#             x1, y1, conf1 = keypoints[kpt1_idx]
#             x2, y2, conf2 = keypoints[kpt2_idx]
            
#             if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
#                 cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
#     return img_with_kpts

# def create_csv_header():
#     """Create CSV header with frame number, timestamp, YOLO keypoints, and SMPL vertices as tuples"""
#     header = ['frame_number', 'timestamp', 'label']
    
#     # Add YOLO keypoint headers
#     for kpt_name in KEYPOINT_NAMES:
#         header.extend([f'yolo_{kpt_name}_x', f'yolo_{kpt_name}_y', f'yolo_{kpt_name}_conf'])
    
#     # Add SMPL vertex headers as single columns (tuples will be stored as strings)
#     for vertex_idx in range(6890):
#         header.append(f'smpl_v{vertex_idx}')
    
#     return header

# def create_processing_log_header():
#     """Create header for processing log CSV"""
#     return ['frame_number', 'timestamp', 'processing_time', 'yolo_detected', 'smpl_detected', 'batch_id', 'processing_type', 'error_message']

# def get_frame_number_from_filename(filename):
#     """Extract frame number from filename like 'frame_000001.jpg'"""
#     match = re.search(r'frame_(\d+)', filename)
#     return int(match.group(1)) if match else None

# def get_timestamp_from_frame_number(frame_number):
#     """Generate timestamp for post-processing (approximate)"""
#     # Approximate timestamp based on frame number and processing FPS
#     return time.time() - (frame_number * FRAME_SKIP_INTERVAL)

# def process_single_frame(frame_path, frame_number, timestamp, batch_id, processing_type="live"):
#     """Process a single frame through YOLO and SMPL pipeline"""
#     global processed_frame_numbers, all_frame_data, all_processing_log, all_obj_vertices
    
#     processing_start_time = time.time()
#     error_message = ""
#     yolo_detected = False
#     smpl_detected = False
    
#     try:
#         # Initialize row data for this frame
#         frame_row = [frame_number, timestamp, 0]  # frame_number, timestamp, label (default 0)
        
#         # Load the frame
#         frame = cv2.imread(frame_path)
#         if frame is None:
#             raise Exception(f"Could not load frame from {frame_path}")
        
#         # -------------------------------
#         # YOLO Keypoint Detection
#         # -------------------------------
#         yolo_results = yolo_model(frame_path)
#         yolo_keypoints_flat = extract_yolo_keypoints(yolo_results)
#         frame_row.extend(yolo_keypoints_flat)
        
#         # Check if YOLO detected anything
#         yolo_detected = any(val > 0.5 for val in yolo_keypoints_flat[2::3])
        
#         # -------------------------------
#         # Human Mesh Estimation
#         # -------------------------------
#         result = estimator.run_single_image(frame_path)
        
#         if result is None:
#             smpl_vertices_tuples = ["(0.000000,0.000000,0.000000)"] * 6890
#             smpl_detected = False
#         else:
#             smpl_detected = True
#             # Get SMPL mesh data
#             full_mesh = result['vertices'][0].cpu().numpy()
#             cam_trans = result['cam_trans'][0].cpu().numpy()
#             cam_int = result['cam_int']
            
#             # Flatten SMPL vertices as tuples (x,y,z) for CSV
#             smpl_vertices_tuples = []
#             for i in range(0, len(full_mesh), 1):
#                 vertex = full_mesh[i]
#                 smpl_vertices_tuples.append(f"({vertex[0]:.6f},{vertex[1]:.6f},{vertex[2]:.6f})")
            
#             # Save individual frame OBJ
#             obj_path = os.path.join(OBJ_FILES_FOLDER, f"frame_{frame_number:06d}_smpl_mesh.obj")
#             with open(obj_path, "w") as f:
#                 f.write(f"# SMPL mesh for frame {frame_number}\n")
#                 f.write(f"# Timestamp: {timestamp}\n")
#                 f.write(f"# Batch: {batch_id}\n")
#                 f.write(f"# Processing type: {processing_type}\n\n")
#                 for v in full_mesh:
#                     f.write(f"v {v[0]} {v[1]} {v[2]}\n")
            
#             # Create visualizations
#             rendered_img = result['rendered_img']
#             img_to_save = np.array(rendered_img)
#             if img_to_save.ndim == 4:
#                 img_to_save = img_to_save.squeeze(0)
#             img_to_save = np.clip(img_to_save, 0, 255).astype(np.uint8)
#             img_h, img_w = img_to_save.shape[:2]
            
#             # Save SMPL rendered image
#             smpl_rendered_path = os.path.join(SMPL_RENDERED_FOLDER, f"frame_{frame_number:06d}_smpl_rendered.png")
#             Image.fromarray(img_to_save).save(smpl_rendered_path)
            
#             # Project SMPL vertices to 2D and create overlay
#             projected_2d = project_vertices_perspective(full_mesh, cam_trans, cam_int)
#             overlay_img = img_to_save.copy()
            
#             valid_points = 0
#             for pt in projected_2d.astype(int):
#                 x, y = pt
#                 if 0 <= x < img_w and 0 <= y < img_h:
#                     cv2.circle(overlay_img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)
#                     valid_points += 1
            
#             # Add YOLO keypoints to overlay
#             if yolo_detected:
#                 orig_h, orig_w = frame.shape[:2]
#                 scale_x, scale_y = img_w / orig_w, img_h / orig_h
                
#                 scaled_yolo = []
#                 for i in range(0, len(yolo_keypoints_flat), 3):
#                     x, y, conf = yolo_keypoints_flat[i:i+3]
#                     scaled_yolo.extend([x * scale_x, y * scale_y, conf])
                
#                 overlay_img = draw_keypoints_on_image(overlay_img, scaled_yolo, color=(255, 0, 0))
            
#             overlay_path = os.path.join(COMBINED_OVERLAY_FOLDER, f"frame_{frame_number:06d}_combined_overlay.png")
#             Image.fromarray(overlay_img).save(overlay_path)
            
#             # Collect for merged OBJ
#             for i, v in enumerate(full_mesh):
#                 all_obj_vertices.append(f"v {v[0]} {v[1]} {v[2]} # frame_{frame_number}_vertex_{i}_batch_{batch_id}_{processing_type}")
        
#         # Add SMPL vertices as tuples to frame row
#         frame_row.extend(smpl_vertices_tuples)
        
#         # Create YOLO-only visualization
#         if yolo_detected:
#             frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             yolo_img = draw_keypoints_on_image(frame_rgb, yolo_keypoints_flat, color=(255, 0, 0))
#             yolo_path = os.path.join(YOLO_ONLY_FOLDER, f"frame_{frame_number:06d}_yolo_only.png")
#             Image.fromarray(yolo_img).save(yolo_path)
        
#         # Add completed frame row to global data
#         all_frame_data.append(frame_row)
#         processed_frame_numbers.add(frame_number)
        
#         processing_success = True
        
#     except Exception as e:
#         error_message = str(e)
#         print(f"❌ Error processing frame {frame_number}: {e}")
#         # Add empty row with zeros to maintain data structure
#         frame_row = [frame_number, timestamp, 0] + [0.0] * (17 * 3) + ["(0.000000,0.000000,0.000000)"] * 6890
#         all_frame_data.append(frame_row)
#         processed_frame_numbers.add(frame_number)
#         processing_success = False
    
#     # Calculate processing time
#     processing_time = time.time() - processing_start_time
    
#     # Add to processing log
#     log_row = [frame_number, timestamp, processing_time, yolo_detected, smpl_detected, batch_id, processing_type, error_message]
#     all_processing_log.append(log_row)
    
#     return {
#         'frame_number': frame_number,
#         'timestamp': timestamp,
#         'processing_time': processing_time,
#         'yolo_detected': yolo_detected,
#         'smpl_detected': smpl_detected,
#         'processed': processing_success
#     }

# def post_process_remaining_frames():
#     """Post-process any frames that weren't processed during live capture"""
#     print("\n🔄 Starting post-processing of remaining frames...")
    
#     if not os.path.exists(RAW_FRAMES_FOLDER):
#         print("⚠️  No raw frames folder found, skipping post-processing")
#         return 0
    
#     # Get all raw frame files
#     frame_files = glob.glob(os.path.join(RAW_FRAMES_FOLDER, "frame_*.jpg"))
#     if not frame_files:
#         print("⚠️  No raw frame files found, skipping post-processing")
#         return 0
    
#     # Sort frame files by frame number
#     frame_files.sort(key=lambda x: get_frame_number_from_filename(os.path.basename(x)) or 0)
    
#     # Find frames that haven't been processed
#     unprocessed_frames = []
#     for frame_file in frame_files:
#         frame_number = get_frame_number_from_filename(os.path.basename(frame_file))
#         if frame_number is not None and frame_number not in processed_frame_numbers:
#             unprocessed_frames.append((frame_file, frame_number))
    
#     if not unprocessed_frames:
#         print("✅ All frames have been processed during live capture")
#         return 0
    
#     print(f"📋 Found {len(unprocessed_frames)} unprocessed frames out of {len(frame_files)} total frames")
#     print(f"🔧 Processing coverage during live capture: {len(processed_frame_numbers)}/{len(frame_files)} ({len(processed_frame_numbers)/len(frame_files)*100:.1f}%)")
    
#     # Initialize models if not already done
#     global estimator, yolo_model
#     if estimator is None or yolo_model is None:
#         print("🤖 Initializing models for post-processing...")
#         if not init_models():
#             print("❌ Failed to initialize models for post-processing")
#             return 0
    
#     # Process remaining frames
#     processed_count = 0
#     batch_size = 32  # Smaller batch size for post-processing
    
#     print(f"🚀 Processing {len(unprocessed_frames)} remaining frames in batches of {batch_size}")
    
#     for i in range(0, len(unprocessed_frames), batch_size):
#         batch = unprocessed_frames[i:i+batch_size]
#         batch_id = f"post_{i//batch_size + 1}"
        
#         batch_start_time = time.time()
#         print(f"📦 Post-processing batch {batch_id}: frames {batch[0][1]} to {batch[-1][1]} ({len(batch)} frames)")
        
#         batch_results = []
#         for frame_file, frame_number in batch:
#             timestamp = get_timestamp_from_frame_number(frame_number)
#             result = process_single_frame(frame_file, frame_number, timestamp, batch_id, "post")
#             batch_results.append(result)
#             processed_count += 1
            
#             # Show progress every 10 frames
#             if processed_count % 10 == 0:
#                 progress = processed_count / len(unprocessed_frames) * 100
#                 print(f"   📊 Post-processing progress: {processed_count}/{len(unprocessed_frames)} ({progress:.1f}%)")
        
#         batch_time = time.time() - batch_start_time
#         avg_frame_time = batch_time / len(batch)
#         print(f"✅ Batch {batch_id} complete: {batch_time:.1f}s total, {avg_frame_time:.2f}s/frame")
    
#     print(f"🏁 Post-processing complete! Processed {processed_count} additional frames")
#     return processed_count

# def create_videos_from_images():
#     """Create video only from combined overlay images"""
#     print("🎬 Creating video from combined overlay images...")
    
#     video_config = {
#         'name': 'Combined Overlay',
#         'folder': COMBINED_OVERLAY_FOLDER,
#         'output': COMBINED_VIDEO_PATH,
#         'pattern': 'frame_*_combined_overlay.png',
#         'sort_key': lambda x: int(x.split('_')[1])
#     }
    
#     created_videos = []
    
#     try:
#         # Get all combined overlay image files
#         if not os.path.exists(video_config['folder']):
#             print(f"⚠️  Folder {video_config['folder']} does not exist, no video will be created")
#             return created_videos
            
#         image_files = []
#         for file in os.listdir(video_config['folder']):
#             if '_combined_overlay.png' in file:
#                 image_files.append(file)
        
#         if not image_files:
#             print(f"⚠️  No combined overlay images found, no video will be created")
#             return created_videos
        
#         # Sort files by frame number
#         image_files.sort(key=video_config['sort_key'])
        
#         print(f"📹 Creating combined overlay video with {len(image_files)} frames...")
        
#         # Read first image to get dimensions
#         first_img_path = os.path.join(video_config['folder'], image_files[0])
#         first_img = cv2.imread(first_img_path)
#         if first_img is None:
#             print(f"❌ Could not read first image {first_img_path}, no video created")
#             return created_videos
            
#         height, width, _ = first_img.shape
        
#         # Create video writer
#         fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
#         out = cv2.VideoWriter(video_config['output'], fourcc, VIDEO_FPS, (width, height))
        
#         if not out.isOpened():
#             print(f"❌ Could not create video writer for combined overlay video")
#             return created_videos
        
#         # Write frames to video
#         frames_written = 0
#         for img_file in image_files:
#             img_path = os.path.join(video_config['folder'], img_file)
#             img = cv2.imread(img_path)
            
#             if img is not None:
#                 # Resize if necessary
#                 if img.shape[:2] != (height, width):
#                     img = cv2.resize(img, (width, height))
#                 out.write(img)
#                 frames_written += 1
#             else:
#                 print(f"⚠️  Could not read image {img_path}")
        
#         out.release()
        
#         if frames_written > 0:
#             file_size = os.path.getsize(video_config['output']) / (1024 * 1024)  # MB
#             print(f"✅ Combined overlay video created: {video_config['output']}")
#             print(f"   📊 {frames_written} frames, {width}x{height}, {VIDEO_FPS}fps, {file_size:.1f}MB")
#             created_videos.append(video_config['output'])
#         else:
#             print(f"❌ No frames written for combined overlay video")
#             if os.path.exists(video_config['output']):
#                 os.remove(video_config['output'])
                
#     except Exception as e:
#         print(f"❌ Error creating combined overlay video: {e}")
    
#     return created_videos

# def save_final_data():
#     """Save all collected data to files"""
#     global all_frame_data, all_processing_log, all_obj_vertices
    
#     print("💾 Saving final data files...")
#     files_saved = []
    
#     try:
#         # Sort all data by frame number before saving
#         all_frame_data.sort(key=lambda x: x[0])  # Sort by frame_number (first column)
#         all_processing_log.sort(key=lambda x: x[0])  # Sort by frame_number (first column)
        
#         # Save main CSV if we have data
#         if all_frame_data:
#             csv_header = create_csv_header()
#             with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(csv_header)
#                 writer.writerows(all_frame_data)
#             print(f"✅ Frame data CSV saved: {FRAME_DATA_CSV_PATH} ({len(all_frame_data)} rows)")
#             files_saved.append(FRAME_DATA_CSV_PATH)
        
#         # Save processing log CSV if we have data
#         if all_processing_log:
#             log_header = create_processing_log_header()
#             with open(PROCESSING_LOG_PATH, 'w', newline='') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(log_header)
#                 writer.writerows(all_processing_log)
#             print(f"✅ Processing log CSV saved: {PROCESSING_LOG_PATH} ({len(all_processing_log)} rows)")
#             files_saved.append(PROCESSING_LOG_PATH)
        
#         # Save merged OBJ if we have vertices
#         if all_obj_vertices:
#             with open(MERGED_OBJ_PATH, 'w') as f:
#                 f.write("# Merged SMPL mesh vertices from RTSP stream\n")
#                 f.write(f"# Total frames processed: {len(all_frame_data)}\n")
#                 f.write(f"# Processing completed: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
#                 for v_line in all_obj_vertices:
#                     f.write(v_line + "\n")
#             print(f"✅ Merged OBJ saved: {MERGED_OBJ_PATH} ({len(all_obj_vertices)} vertices)")
#             files_saved.append(MERGED_OBJ_PATH)
        
#         # Save processing summary with post-processing stats
#         summary_path = os.path.join(CSV_FILES_FOLDER, "processing_summary.txt")
#         with open(summary_path, 'w') as f:
#             f.write("RTSP Stream Processing Summary\n")
#             f.write("=" * 40 + "\n\n")
            
#             # Basic stats
#             f.write(f"Total frames captured: {captured_frame_count}\n")
#             f.write(f"Total frames selected for processing: {selected_frame_count}\n")
#             f.write(f"Total frames processed: {len(all_frame_data)}\n")
#             f.write(f"Processing rate: {PROCESSING_FPS} FPS\n\n")
            
#             # Processing breakdown
#             if all_processing_log:
#                 live_processing = [row for row in all_processing_log if row[6] == "live"]
#                 post_processing = [row for row in all_processing_log if row[6] == "post"]
                
#                 f.write("Processing Breakdown:\n")
#                 f.write(f"  Live processing: {len(live_processing)} frames\n")
#                 f.write(f"  Post-processing: {len(post_processing)} frames\n")
                
#                 if len(live_processing) > 0:
#                     live_coverage = len(live_processing) / selected_frame_count * 100 if selected_frame_count > 0 else 0
#                     f.write(f"  Live processing coverage: {live_coverage:.1f}%\n")
                
#                 f.write("\n")
                
#                 # Detection stats
#                 yolo_detections = sum(1 for row in all_processing_log if row[3])
#                 smpl_detections = sum(1 for row in all_processing_log if row[4])
#                 total_processing_time = sum(row[2] for row in all_processing_log)
                
#                 f.write(f"Frames with YOLO detections: {yolo_detections} ({yolo_detections/len(all_processing_log)*100:.1f}%)\n")
#                 f.write(f"Frames with SMPL detections: {smpl_detections} ({smpl_detections/len(all_processing_log)*100:.1f}%)\n")
#                 f.write(f"Average processing time per frame: {total_processing_time/len(all_processing_log):.2f}s\n")
#                 f.write(f"Total processing time: {total_processing_time:.1f}s\n\n")
            
#             f.write("Folder Structure:\n")
#             f.write(f"- {RAW_FRAMES_FOLDER}: Original RTSP frames\n")
#             f.write(f"- {YOLO_ONLY_FOLDER}: YOLO keypoint visualizations\n")
#             f.write(f"- {COMBINED_OVERLAY_FOLDER}: SMPL + YOLO combined\n")
#             f.write(f"- {SMPL_RENDERED_FOLDER}: SMPL mesh renderings\n")
#             f.write(f"- {OBJ_FILES_FOLDER}: Individual and merged OBJ files\n")
#             f.write(f"- {CSV_FILES_FOLDER}: Data and log files\n")
#             f.write(f"- {VIDEO_OUTPUT_FOLDER}: Generated videos\n")
        
#         print(f"✅ Summary saved: {summary_path}")
#         files_saved.append(summary_path)
        
#     except Exception as e:
#         print(f"❌ Error saving final data: {e}")
    
#     return files_saved

# # -------------------------------
# # Thread 1: Continuous RTSP Frame Capture
# # -------------------------------
# def rtsp_capture_thread(rtsp_url):
#     """Thread 1: Continuously capture ALL frames from RTSP stream"""
#     global captured_frame_count
    
#     print(f"🎥 Thread 1: Starting continuous RTSP capture from: {rtsp_url}")
    
#     cap = cv2.VideoCapture(rtsp_url)
#     if not cap.isOpened():
#         print(f"❌ Error: Could not open RTSP stream: {rtsp_url}")
#         stop_threads.set()
#         return
    
#     # Set buffer size to reduce latency
#     cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
#     print("✅ Thread 1: RTSP capture started - capturing ALL frames continuously")
    
#     try:
#         while not stop_threads.is_set():
#             ret, frame = cap.read()
#             if not ret:
#                 print("⚠️  Thread 1: Failed to read frame from RTSP stream")
#                 time.sleep(0.1)
#                 continue
            
#             timestamp = time.time()
#             frame_info = {
#                 'frame_number': captured_frame_count,
#                 'frame': frame.copy(),
#                 'timestamp': timestamp
#             }
            
#             try:
#                 # Add frame to queue (non-blocking)
#                 raw_frame_queue.put(frame_info, timeout=0.01)
#                 captured_frame_count += 1
                
#                 # Print status every 1000 frames
#                 if captured_frame_count % 1000 == 0:
#                     print(f"🎬 Thread 1: Captured {captured_frame_count} total frames | Queue: {raw_frame_queue.qsize()}")
                    
#             except queue.Full:
#                 # If queue is full, drop the frame and continue
#                 # This ensures we never block the capture thread
#                 if captured_frame_count % 100 == 0:  # Print warning occasionally
#                     print(f"⚠️  Thread 1: Raw frame queue full, dropping frame {captured_frame_count}")
#                 captured_frame_count += 1
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 1: Error in capture thread: {e}")
#     finally:
#         cap.release()
#         print(f"🛑 Thread 1: RTSP capture stopped. Total frames captured: {captured_frame_count}")
        
#         # Signal end of capture
#         try:
#             raw_frame_queue.put(None, timeout=5.0)  # Sentinel value
#         except queue.Full:
#             print("⚠️  Thread 1: Could not send stop signal")

# # -------------------------------
# # Thread 2: Frame Selection and Batching (15 FPS)
# # -------------------------------
# def frame_selection_thread():
#     """Thread 2: Select frames at 15 FPS and create batches of 64 frames"""
#     global selected_frame_count
    
#     print("📦 Thread 2: Starting frame selection and batching at 15 FPS")
    
#     last_selection_time = 0
#     frame_buffer = []
#     batch_counter = 0
    
#     print("✅ Thread 2: Frame selection thread ready")
    
#     try:
#         while True:
#             try:
#                 # Get frame from raw capture queue
#                 frame_info = raw_frame_queue.get(timeout=2.0)
                
#                 # Check for sentinel value
#                 if frame_info is None:
#                     print("📝 Thread 2: Received stop signal from capture thread")
#                     break
                
#                 current_time = frame_info['timestamp']
                
#                 # Check if enough time has passed for 15 FPS (1/15 = 0.0667 seconds)
#                 if current_time - last_selection_time >= FRAME_SKIP_INTERVAL:
#                     # Save raw frame to disk
#                     raw_frame_path = os.path.join(RAW_FRAMES_FOLDER, f"frame_{frame_info['frame_number']:06d}.jpg")
#                     cv2.imwrite(raw_frame_path, frame_info['frame'])
                    
#                     # Add to batch buffer
#                     frame_buffer.append(frame_info)
#                     selected_frame_count += 1
#                     last_selection_time = current_time
                    
#                     # When we have 64 frames, send batch for processing
#                     if len(frame_buffer) == BATCH_SIZE:
#                         batch_counter += 1
#                         try:
#                             batch_queue.put(frame_buffer.copy(), timeout=0.1)
#                             print(f"📦 Thread 2: Sent batch {batch_counter} with frames {frame_buffer[0]['frame_number']}-{frame_buffer[-1]['frame_number']} | Selected: {selected_frame_count} | Queue: {batch_queue.qsize()}")
#                             frame_buffer.clear()
                            
#                         except queue.Full:
#                             print("⚠️  Thread 2: Batch queue full, dropping oldest batch")
#                             try:
#                                 batch_queue.get_nowait()  # Remove oldest
#                                 batch_queue.put(frame_buffer.copy(), timeout=0.1)  # Add newest
#                                 print("🔄 Thread 2: Replaced oldest batch with newest")
#                             except:
#                                 pass
#                             frame_buffer.clear()
                
#                 # Print selection status every 1000 captured frames
#                 if frame_info['frame_number'] % 1000 == 0:
#                     selection_rate = selected_frame_count / (frame_info['frame_number'] + 1) * 100
#                     print(f"📊 Thread 2: Selection rate: {selection_rate:.1f}% ({selected_frame_count}/{frame_info['frame_number'] + 1})")
                    
#             except queue.Empty:
#                 if stop_threads.is_set():
#                     print("🛑 Thread 2: Received stop signal")
#                     break
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 2: Critical error in selection thread: {e}")
#     finally:
#         # Send any remaining frames as final batch
#         if len(frame_buffer) > 0:
#             batch_counter += 1
#             try:
#                 batch_queue.put(frame_buffer.copy(), timeout=5.0)
#                 print(f"📦 Thread 2: Sent final batch {batch_counter} with {len(frame_buffer)} frames")
#             except queue.Full:
#                 print("⚠️  Thread 2: Could not send final batch")
        
#         # Signal end of batching
#         try:
#             batch_queue.put(None, timeout=5.0)  # Sentinel value
#         except queue.Full:
#             print("⚠️  Thread 2: Could not send stop signal to processing thread")
        
#         print(f"🛑 Thread 2: Frame selection stopped. Selected {selected_frame_count} frames in {batch_counter} batches")

# # -------------------------------
# # Thread 3: YOLO + SMPL Processing
# # -------------------------------
# def model_processing_thread():
#     """Thread 3: Process batches of frames with YOLO and SMPL models"""
#     global all_frame_data, all_processing_log, all_obj_vertices, processed_frame_count
    
#     print("🤖 Thread 3: Starting model processing thread...")
    
#     # Initialize models in this thread
#     if not init_models():
#         print("❌ Thread 3: Failed to initialize models")
#         processing_complete.set()
#         return
    
#     batch_counter = 0
#     total_processing_time = 0
    
#     print("✅ Thread 3: Model processing thread ready")
    
#     try:
#         while True:
#             try:
#                 # Get batch of frames
#                 batch_frames = batch_queue.get(timeout=5.0)
                
#                 # Check for sentinel value
#                 if batch_frames is None:
#                     print("📝 Thread 3: Received stop signal from selection thread")
#                     break
                
#                 batch_counter += 1
#                 batch_start_time = time.time()
#                 print(f"🔄 Thread 3: Processing batch {batch_counter} with {len(batch_frames)} frames...")
                
#                 batch_results = []
                
#                 for frame_info in batch_frames:
#                     frame_number = frame_info['frame_number']
#                     frame = frame_info['frame']
#                     timestamp = frame_info['timestamp']
                    
#                     # Save frame as temporary image for processing
#                     temp_img_path = os.path.join(RAW_FRAMES_FOLDER, f"temp_frame_{frame_number}.jpg")
#                     cv2.imwrite(temp_img_path, frame)
                    
#                     # Process the frame
#                     result = process_single_frame(temp_img_path, frame_number, timestamp, batch_counter, "live")
#                     batch_results.append(result)
#                     processed_frame_count += 1
                    
#                     # Clean up temporary file
#                     if os.path.exists(temp_img_path):
#                         os.remove(temp_img_path)
                
#                 # Send batch results
#                 results_queue.put(batch_results)
                
#                 batch_time = time.time() - batch_start_time
#                 avg_frame_time = batch_time / len(batch_frames)
#                 effective_fps = len(batch_frames) / batch_time
#                 print(f"✅ Thread 3: Batch {batch_counter} complete | {batch_time:.1f}s total | {avg_frame_time:.2f}s/frame | {effective_fps:.1f} FPS | Queue: {batch_queue.qsize()}")
                
#                 # Check for stop signal periodically
#                 if stop_threads.is_set():
#                     print("🛑 Thread 3: Received stop signal during batch processing")
#                     break
                
#             except queue.Empty:
#                 if stop_threads.is_set():
#                     print("🛑 Thread 3: Received stop signal")
#                     break
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 3: Critical error in processing thread: {e}")
#     finally:
#         processing_complete.set()
#         print(f"🏁 Thread 3: Model processing thread stopped. Processed {processed_frame_count} frames in {batch_counter} batches")

# # -------------------------------
# # Main execution
# # -------------------------------
# def main():
#     global all_frame_data, all_processing_log, all_obj_vertices
#     global captured_frame_count, selected_frame_count, processed_frame_count
    
#     # RTSP credentials  
#     ip = "192.168.0.106"
#     username = "admin"
#     password = "admin@123"
    
#     # Construct RTSP URL
#     rtsp_url = f"rtsp://{username}:{password}@{ip}:554/cam/realmonitor?channel=1&subtype=0"
    
#     print("🚀 Starting Enhanced 3-Thread RTSP SMPL Processing System with Post-Processing")
#     print(f"📡 RTSP URL: {rtsp_url}")
#     print(f"⚙️  Processing rate: {PROCESSING_FPS} FPS (1 frame every {FRAME_SKIP_INTERVAL:.3f}s)")
#     print(f"📦 Batch size: {BATCH_SIZE} frames")
#     print(f"📁 Main output folder: {MAIN_OUTPUT_FOLDER}")
#     print(f"🎬 Video output: {VIDEO_FPS}fps, codec: {VIDEO_CODEC}")
#     print("\n🔧 Thread Architecture:")
#     print("   🧵 Thread 1: Continuous RTSP capture (ALL frames)")
#     print(f"   🧵 Thread 2: Frame selection at {PROCESSING_FPS} FPS + batching")
#     print("   🧵 Thread 3: YOLO + SMPL processing")
#     print("   🔄 Post-Processing: Handle any missed frames after capture")
#     print(f"\n📂 Folder structure:")
#     print(f"  📁 {RAW_FRAMES_FOLDER} - Selected frames at {PROCESSING_FPS} FPS")
#     print(f"  📁 {PROCESSED_IMAGES_FOLDER}")
#     print(f"     📁 {YOLO_ONLY_FOLDER} - YOLO keypoints only")
#     print(f"     📁 {COMBINED_OVERLAY_FOLDER} - SMPL + YOLO combined")
#     print(f"     📁 {SMPL_RENDERED_FOLDER} - SMPL mesh renderings")
#     print(f"  📁 {OBJ_FILES_FOLDER} - Individual and merged OBJ files")
#     print(f"  📁 {CSV_FILES_FOLDER} - Data and log CSV files")
#     print(f"  📁 {VIDEO_OUTPUT_FOLDER} - Combined overlay video")
#     print("\n💡 Key Improvements:")
#     print("   ✅ 100% processing coverage with post-processing fallback")
#     print("   ✅ Frame verification to ensure no missed frames") 
#     print("   ✅ Separate processing logs for live vs post-processing")
#     print("   ✅ Enhanced error handling and recovery")
#     print("\n⚡ All threads run in parallel for real-time processing")
#     print("🛑 Press Ctrl+C to stop recording gracefully\n")
    
#     # Create and start all three threads
#     capture_thread = threading.Thread(target=rtsp_capture_thread, args=(rtsp_url,), daemon=True)
#     selection_thread = threading.Thread(target=frame_selection_thread, daemon=True)
#     processing_thread = threading.Thread(target=model_processing_thread, daemon=True)
    
#     # Start threads in order
#     capture_thread.start()
#     time.sleep(1)  # Give capture thread time to start
#     selection_thread.start()
#     time.sleep(1)  # Give selection thread time to start
#     processing_thread.start()
    
#     processed_frames = 0
#     last_status_time = time.time()
    
#     try:
#         print("🎬 All threads started - Processing frames at 15 FPS")
#         print("📊 Live Status:")
#         print("   Captured | Selected | Processed | YOLO | SMPL | Queues")
#         print("   ---------|----------|-----------|------|------|-------")
        
#         # Monitor threads and handle results
#         while capture_thread.is_alive() or selection_thread.is_alive() or processing_thread.is_alive() or not results_queue.empty():
#             try:
#                 # Check for processing results
#                 results = results_queue.get(timeout=0.5)
                
#                 yolo_count = sum(1 for r in results if r['yolo_detected'])
#                 smpl_count = sum(1 for r in results if r['smpl_detected'])
#                 processed_frames += len(results)
                
#                 # Print status every batch
#                 raw_queue_size = raw_frame_queue.qsize()
#                 batch_queue_size = batch_queue.qsize()
                
#                 print(f"   {captured_frame_count:8d} | {selected_frame_count:8d} | {processed_frames:9d} | {yolo_count:4d} | {smpl_count:4d} | {raw_queue_size:2d}/{batch_queue_size:2d}")
                
#                 # Print detailed summary every 5 batches
#                 if processed_frames % (BATCH_SIZE * 5) == 0:
#                     current_time = time.time()
#                     time_elapsed = current_time - last_status_time
                    
#                     print(f"\n📈 Summary after {processed_frames} processed frames:")
#                     if captured_frame_count > 0:
#                         selection_rate = selected_frame_count / captured_frame_count * 100
#                         processing_rate = processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
#                         print(f"   🎯 Selection rate: {selection_rate:.1f}% ({selected_frame_count}/{captured_frame_count})")
#                         print(f"   🔄 Processing rate: {processing_rate:.1f}% ({processed_frames}/{selected_frame_count})")
                    
#                     threads_status = f"Capture={capture_thread.is_alive()}, Selection={selection_thread.is_alive()}, Processing={processing_thread.is_alive()}"
#                     print(f"   🧵 Thread status: {threads_status}")
#                     print(f"   📦 Queue sizes: Raw={raw_queue_size}, Batch={batch_queue_size}\n")
                    
#                     last_status_time = current_time
                        
#             except queue.Empty:
#                 # Show periodic status even when no new results
#                 if time.time() - last_status_time > 10.0:  # Every 10 seconds
#                     if capture_thread.is_alive() or selection_thread.is_alive() or processing_thread.is_alive():
#                         threads_alive = sum([capture_thread.is_alive(), selection_thread.is_alive(), processing_thread.is_alive()])
#                         print(f"⏳ Status: {threads_alive}/3 threads active | Queues: {raw_frame_queue.qsize()}/{batch_queue.qsize()}")
#                         last_status_time = time.time()
#                 continue
                
#     except KeyboardInterrupt:
#         pass  # Signal handler will take care of this
    
#     # Ensure graceful shutdown
#     if not stop_threads.is_set():
#         stop_threads.set()
    
#     print("\n\n🛑 Initiating graceful shutdown of all threads...")
    
#     # Wait for threads to finish in reverse order (processing -> selection -> capture)
#     print("⏳ Waiting for processing thread to finish...")
#     if processing_thread.is_alive():
#         processing_thread.join(timeout=60.0)
#         if processing_thread.is_alive():
#             print("⚠️  Processing thread didn't stop gracefully")
#         else:
#             print("✅ Processing thread stopped")
    
#     print("⏳ Waiting for selection thread to finish...")
#     if selection_thread.is_alive():
#         selection_thread.join(timeout=10.0)
#         if selection_thread.is_alive():
#             print("⚠️  Selection thread didn't stop gracefully")
#         else:
#             print("✅ Selection thread stopped")
    
#     print("⏳ Waiting for capture thread to finish...")
#     if capture_thread.is_alive():
#         capture_thread.join(timeout=10.0)
#         if capture_thread.is_alive():
#             print("⚠️  Capture thread didn't stop gracefully")
#         else:
#             print("✅ Capture thread stopped")
    
#     # Process any remaining results from live processing
#     print("📋 Collecting final results from live processing...")
#     remaining_results = 0
#     try:
#         while True:
#             results = results_queue.get_nowait()
#             for result in results:
#                 remaining_results += 1
#                 rtsp_url = "http://192.168.0.106/"

#     except queue.Empty:
#         pass
    
#     if remaining_results > 0:
#         print(f"📊 Processed {remaining_results} additional frames during shutdown")
    
#     # === POST-PROCESSING PHASE ===
#     print(f"\n🔄 === POST-PROCESSING PHASE ===")
#     print(f"📊 Live processing completed: {len(processed_frame_numbers)} frames processed")
    
#     # Run post-processing to handle any missed frames
#     post_processed_count = post_process_remaining_frames()
    
#     # Final verification
#     raw_frame_files = glob.glob(os.path.join(RAW_FRAMES_FOLDER, "frame_*.jpg"))
#     total_raw_frames = len(raw_frame_files)
#     total_processed_frames = len(all_frame_data)
    
#     print(f"\n📊 Final Processing Verification:")
#     print(f"   🎬 Total frames saved to disk: {total_raw_frames}")
#     print(f"   🔄 Total frames processed (live): {processed_frames}")
#     print(f"   🔄 Total frames processed (post): {post_processed_count}")
#     print(f"   ✅ Total frames in final dataset: {total_processed_frames}")
#     print(f"   📈 Processing coverage: {total_processed_frames}/{total_raw_frames} ({total_processed_frames/total_raw_frames*100 if total_raw_frames > 0 else 0:.1f}%)")
    
#     if total_processed_frames == total_raw_frames:
#         print("   🎉 100% processing coverage achieved!")
#     elif total_processed_frames > total_raw_frames * 0.95:
#         print("   ✅ Excellent processing coverage (>95%)")
#     else:
#         print("   ⚠️  Some frames may still be unprocessed")
    
#     # Save all data to files
#     saved_files = save_final_data()
    
#     # Create video from processed images
#     created_videos = create_videos_from_images()
    
#     # Final status
#     print(f"\n✅ All processing complete!")
#     print(f"📈 Final Statistics:")
#     print(f"   🎬 Total frames captured: {captured_frame_count}")
#     print(f"   📋 Total frames selected: {selected_frame_count}")
#     print(f"   🔄 Total frames processed (live): {processed_frames}")
#     print(f"   🔄 Total frames processed (post): {post_processed_count}")
#     print(f"   ✅ Total frames in dataset: {total_processed_frames}")
    
#     if captured_frame_count > 0:
#         selection_rate = selected_frame_count / captured_frame_count * 100
#         live_processing_rate = processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
#         final_processing_rate = total_processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
        
#         print(f"   📊 Selection efficiency: {selection_rate:.1f}%")
#         print(f"   📊 Live processing efficiency: {live_processing_rate:.1f}%")
#         print(f"   📊 Final processing efficiency: {final_processing_rate:.1f}%")
    
#     print(f"\n💾 Files saved: {len(saved_files)}")
#     for file_path in saved_files:
#         print(f"   📄 {file_path}")
    
#     print(f"\n🎬 Videos created: {len(created_videos)}")
#     for video_path in created_videos:
#         file_size = os.path.getsize(video_path) / (1024 * 1024) if os.path.exists(video_path) else 0
#         print(f"   🎥 {video_path} ({file_size:.1f}MB)")
    
#     print(f"\n📂 Final output summary:")
    
#     # Count files in each folder
#     try:
#         raw_count = len([f for f in os.listdir(RAW_FRAMES_FOLDER) if f.startswith('frame_')]) if os.path.exists(RAW_FRAMES_FOLDER) else 0
#         yolo_count = len(os.listdir(YOLO_ONLY_FOLDER)) if os.path.exists(YOLO_ONLY_FOLDER) else 0
#         combined_count = len(os.listdir(COMBINED_OVERLAY_FOLDER)) if os.path.exists(COMBINED_OVERLAY_FOLDER) else 0
#         smpl_count = len(os.listdir(SMPL_RENDERED_FOLDER)) if os.path.exists(SMPL_RENDERED_FOLDER) else 0
#         obj_count = len([f for f in os.listdir(OBJ_FILES_FOLDER) if f.endswith('.obj')]) if os.path.exists(OBJ_FILES_FOLDER) else 0
#         csv_count = len([f for f in os.listdir(CSV_FILES_FOLDER) if f.endswith('.csv')]) if os.path.exists(CSV_FILES_FOLDER) else 0
#         video_count = len([f for f in os.listdir(VIDEO_OUTPUT_FOLDER) if f.endswith('.mp4')]) if os.path.exists(VIDEO_OUTPUT_FOLDER) else 0
        
#         print(f"   📁 {RAW_FRAMES_FOLDER} - {raw_count} frames at 15 FPS")
#         print(f"   📁 {YOLO_ONLY_FOLDER} - {yolo_count} YOLO visualizations") 
#         print(f"   📁 {COMBINED_OVERLAY_FOLDER} - {combined_count} combined overlays")
#         print(f"   📁 {SMPL_RENDERED_FOLDER} - {smpl_count} SMPL renderings")
#         print(f"   📁 {OBJ_FILES_FOLDER} - {obj_count} OBJ files")
#         print(f"   📁 {CSV_FILES_FOLDER} - {csv_count} CSV files")
#         print(f"   📁 {VIDEO_OUTPUT_FOLDER} - {video_count} video files")
        
#     except Exception as e:
#         print(f"   ⚠️  Error counting output files: {e}")
    
#     print(f"\n🎉 Enhanced processing complete with {final_processing_rate:.1f}% coverage!")
#     print("   ✅ Post-processing ensures no frames are missed")
#     print("   ✅ Comprehensive logging for both live and post-processing")
#     print("   ✅ Robust error handling and recovery")
#     print(f"   📁 Check the folders above for your complete dataset and video.")
    
#     return total_processed_frames

# if __name__ == "__main__":
#     main()





########################################################## RTSP with time for single person ###########################################################################




import os
import numpy as np
import cv2
from PIL import Image
import csv
import threading
import queue
import time
import glob
import re
from collections import deque
from ultralytics import YOLO
from mesh_estimator import HumanMeshEstimator
import signal
import sys

# -------------------------------
# Configuration
# -------------------------------
# Create organized folder structure
MAIN_OUTPUT_FOLDER = "./rtsp_output"
RAW_FRAMES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "raw_frames")
PROCESSED_IMAGES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "processed_images")
OBJ_FILES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "obj_files")
CSV_FILES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "csv_files")
VIDEO_OUTPUT_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "videos")

# Create subfolders for different types of processed images
YOLO_ONLY_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "yolo_only")
COMBINED_OVERLAY_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "combined_overlay")
SMPL_RENDERED_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "smpl_rendered")

# Create all directories
folders_to_create = [
    MAIN_OUTPUT_FOLDER, RAW_FRAMES_FOLDER, PROCESSED_IMAGES_FOLDER,
    OBJ_FILES_FOLDER, CSV_FILES_FOLDER, YOLO_ONLY_FOLDER,
    COMBINED_OVERLAY_FOLDER, SMPL_RENDERED_FOLDER, VIDEO_OUTPUT_FOLDER
]

for folder in folders_to_create:
    os.makedirs(folder, exist_ok=True)

# File paths
MERGED_OBJ_PATH = os.path.join(OBJ_FILES_FOLDER, "merged_smpl_mesh.obj")
FRAME_DATA_CSV_PATH = os.path.join(CSV_FILES_FOLDER, "frame_data_complete.csv")
PROCESSING_LOG_PATH = os.path.join(CSV_FILES_FOLDER, "processing_log.csv")
POST_PROCESSING_LOG_PATH = os.path.join(CSV_FILES_FOLDER, "post_processing_log.csv")

# Video output path (only combined overlay video)
COMBINED_VIDEO_PATH = os.path.join(VIDEO_OUTPUT_FOLDER, "combined_overlay.mp4")

# Threading configuration
BATCH_SIZE = 64
FRAME_BUFFER_SIZE = 1000
BATCH_BUFFER_SIZE = 20
PROCESSING_FPS = 25
FRAME_SKIP_INTERVAL = 1.0 / PROCESSING_FPS

# Video configuration
VIDEO_FPS = 25
VIDEO_CODEC = 'mp4v'

# YOLO Keypoint names (17 COCO keypoints)
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

# Global variables for thread communication
raw_frame_queue = queue.Queue(maxsize=FRAME_BUFFER_SIZE)
batch_queue = queue.Queue(maxsize=BATCH_BUFFER_SIZE)
results_queue = queue.Queue()
stop_threads = threading.Event()
processing_complete = threading.Event()

# Global data storage
all_frame_data = []
all_processing_log = []
all_obj_vertices = []
processed_frame_numbers = set()
batch_timing_log = []

# Frame counters
captured_frame_count = 0
selected_frame_count = 0
processed_frame_count = 0
pipeline_start_time = None

# -------------------------------
# Signal handler for graceful shutdown
# -------------------------------
def signal_handler(signum, frame):
    print(f"\n🛑 Received signal {signum} - Initiating graceful shutdown...")
    stop_threads.set()

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# -------------------------------
# Initialize estimators
# -------------------------------
estimator = None
yolo_model = None

def init_models():
    """Initialize models in processing thread to avoid CUDA context issues"""
    global estimator, yolo_model
    
    try:
        estimator = HumanMeshEstimator()
        estimator.model.eval()
        device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
        estimator.model.to(device)
        
        yolo_model = YOLO('yolov8n-pose.pt')
        print("✅ Models initialized successfully")
        return True
    except Exception as e:
        print(f"❌ Error initializing models: {e}")
        return False

# -------------------------------
# NEW: Mesh Normalization Function
# -------------------------------
def normalize_mesh_fixed_position(vertices: np.ndarray, target_height: float = 1.7) -> np.ndarray:
    """
    Normalize SMPL vertices so that:
      - body height is fixed (target_height)
      - pelvis is centered at origin (0,0,0)
      - body is distance-invariant (near/far camera)
    """
    v = vertices.copy().astype(np.float32)

    # Compute height along Y-axis
    min_y, max_y = v[:, 1].min(), v[:, 1].max()
    height = max_y - min_y
    if height < 1e-6:
        return v

    # Scale to canonical height
    scale = target_height / height
    v *= scale

    # Estimate pelvis center (midpoint between left/right hips)
    # Approximate vertex indices near pelvis for SMPL model
    left_hip_idx = 3020
    right_hip_idx = 689
    pelvis_center = (v[left_hip_idx] + v[right_hip_idx]) / 2.0

    # Translate pelvis to origin
    v -= pelvis_center

    # Shift so feet are resting at y = 0
    min_y_new = v[:, 1].min()
    v[:, 1] -= min_y_new

    return v

# -------------------------------
# Utility functions
# -------------------------------
def project_vertices_perspective(vertices, cam_trans, cam_int):
    """Project 3D vertices into 2D using perspective projection."""
    verts_cam = vertices + cam_trans.reshape(1, 3)
    verts_2d = verts_cam @ cam_int.T
    verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]
    return verts_2d

def extract_yolo_keypoints(yolo_results):
    """Extract keypoints from YOLO results"""
    try:
        if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
            person_keypoints = yolo_results[0].keypoints.data[0]
            keypoints = []
            for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
                keypoints.extend([float(x), float(y), float(conf)])
            return keypoints
        else:
            return [0.0] * (17 * 3)
    except Exception as e:
        print(f"Error extracting YOLO keypoints: {e}")
        return [0.0] * (17 * 3)

def draw_keypoints_on_image(img, keypoints_flat, color=(255, 0, 0)):
    """Draw YOLO keypoints on image from flattened keypoint array"""
    img_with_kpts = img.copy()
    
    skeleton = [
        [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
        [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
        [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
        [2, 4], [3, 5], [4, 6], [5, 7]
    ]
    
    keypoints = np.array(keypoints_flat).reshape(17, 3)
    
    # Draw keypoints
    for kpt_idx, (x, y, conf) in enumerate(keypoints):
        if conf > 0.5 and x > 0 and y > 0:
            cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
    # Draw skeleton
    for connection in skeleton:
        kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1
        if (kpt1_idx < len(keypoints) and kpt2_idx < len(keypoints)):
            x1, y1, conf1 = keypoints[kpt1_idx]
            x2, y2, conf2 = keypoints[kpt2_idx]
            
            if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
                cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
    return img_with_kpts

def create_csv_header():
    """Create CSV header with frame number, timestamp, YOLO keypoints, and SMPL vertices as tuples"""
    header = ['frame_number', 'timestamp', 'label']
    
    for kpt_name in KEYPOINT_NAMES:
        header.extend([f'yolo_{kpt_name}_x', f'yolo_{kpt_name}_y', f'yolo_{kpt_name}_conf'])
    
    for vertex_idx in range(6890):
        header.append(f'smpl_v{vertex_idx}')
    
    return header

def create_processing_log_header():
    """Create header for processing log CSV"""
    return ['frame_number', 'timestamp', 'processing_time', 'yolo_detected', 'smpl_detected', 'batch_id', 'processing_type', 'error_message']

def create_batch_timing_header():
    return ['batch_id', 'phase', 'start_time', 'end_time', 'duration_sec', 'num_frames', 'avg_sec_per_frame', 'effective_fps']

def get_frame_number_from_filename(filename):
    """Extract frame number from filename like 'frame_000001.jpg'"""
    match = re.search(r'frame_(\d+)', filename)
    return int(match.group(1)) if match else None

def get_timestamp_from_frame_number(frame_number):
    """Generate timestamp for post-processing (approximate)"""
    return time.time() - (frame_number * FRAME_SKIP_INTERVAL)

def process_single_frame(frame_path, frame_number, timestamp, batch_id, processing_type="live"):
    """Process a single frame through YOLO and SMPL pipeline with normalization"""
    global processed_frame_numbers, all_frame_data, all_processing_log, all_obj_vertices
    
    processing_start_time = time.time()
    error_message = ""
    yolo_detected = False
    smpl_detected = False
    
    try:
        frame_row = [frame_number, timestamp, 0]
        
        frame = cv2.imread(frame_path)
        if frame is None:
            raise Exception(f"Could not load frame from {frame_path}")
        
        # -------------------------------
        # YOLO Keypoint Detection
        # -------------------------------
        yolo_results = yolo_model(frame_path)
        yolo_keypoints_flat = extract_yolo_keypoints(yolo_results)
        frame_row.extend(yolo_keypoints_flat)
        yolo_detected = any(val > 0.5 for val in yolo_keypoints_flat[2::3])
        
        # -------------------------------
        # Human Mesh Estimation
        # -------------------------------
        result = estimator.run_single_image(frame_path)
        
        if result is None:
            smpl_vertices_tuples = ["(0.000000,0.000000,0.000000)"] * 6890
            smpl_detected = False
        else:
            smpl_detected = True
            full_mesh = result['vertices'][0].cpu().numpy()
            cam_trans = result['cam_trans'][0].cpu().numpy()
            cam_int = result['cam_int']
            
            # ✅ NEW: normalize to canonical position + scale
            normalized_mesh = normalize_mesh_fixed_position(full_mesh, target_height=1.7)
            
            # Convert to CSV tuple strings
            smpl_vertices_tuples = [
                f"({v[0]:.6f},{v[1]:.6f},{v[2]:.6f})" for v in normalized_mesh
            ]
            
            # Save per-frame OBJ (normalized mesh)
            obj_path = os.path.join(OBJ_FILES_FOLDER, f"frame_{frame_number:06d}_smpl_mesh.obj")
            with open(obj_path, "w") as f:
                f.write(f"# Normalized SMPL mesh for frame {frame_number}\n")
                f.write(f"# Timestamp: {timestamp}\n")
                f.write(f"# Batch: {batch_id}\n")
                f.write(f"# Processing type: {processing_type}\n\n")
                for v in normalized_mesh:
                    f.write(f"v {v[0]} {v[1]} {v[2]}\n")
            
            # Rendered image from SMPL result
            rendered_img = result['rendered_img']
            img_to_save = np.array(rendered_img)
            if img_to_save.ndim == 4:
                img_to_save = img_to_save.squeeze(0)
            img_to_save = np.clip(img_to_save, 0, 255).astype(np.uint8)
            img_h, img_w = img_to_save.shape[:2]
            
            smpl_rendered_path = os.path.join(
                SMPL_RENDERED_FOLDER, f"frame_{frame_number:06d}_smpl_rendered.png"
            )
            Image.fromarray(img_to_save).save(smpl_rendered_path)
            
            # Project normalized vertices (no distance bias)
            projected_2d = project_vertices_perspective(normalized_mesh, cam_trans, cam_int)
            overlay_img = img_to_save.copy()
            
            for pt in projected_2d.astype(int):
                x, y = pt
                if 0 <= x < img_w and 0 <= y < img_h:
                    cv2.circle(overlay_img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)
            
            # Add YOLO overlay
            if yolo_detected:
                orig_h, orig_w = frame.shape[:2]
                scale_x, scale_y = img_w / orig_w, img_h / orig_h
                scaled_yolo = []
                for i in range(0, len(yolo_keypoints_flat), 3):
                    x, y, conf = yolo_keypoints_flat[i:i+3]
                    scaled_yolo.extend([x * scale_x, y * scale_y, conf])
                overlay_img = draw_keypoints_on_image(overlay_img, scaled_yolo, color=(255, 0, 0))
            
            overlay_path = os.path.join(
                COMBINED_OVERLAY_FOLDER, f"frame_{frame_number:06d}_combined_overlay.png"
            )
            Image.fromarray(overlay_img).save(overlay_path)
            
            # Append normalized vertices to global OBJ aggregator
            for i, v in enumerate(normalized_mesh):
                all_obj_vertices.append(
                    f"v {v[0]} {v[1]} {v[2]} # frame_{frame_number}_vertex_{i}_batch_{batch_id}_{processing_type}"
                )
        
        frame_row.extend(smpl_vertices_tuples)
        
        # YOLO-only visualization
        if yolo_detected:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yolo_img = draw_keypoints_on_image(frame_rgb, yolo_keypoints_flat, color=(255, 0, 0))
            yolo_path = os.path.join(YOLO_ONLY_FOLDER, f"frame_{frame_number:06d}_yolo_only.png")
            Image.fromarray(yolo_img).save(yolo_path)
        
        all_frame_data.append(frame_row)
        processed_frame_numbers.add(frame_number)
        processing_success = True

    except Exception as e:
        error_message = str(e)
        print(f"❌ Error processing frame {frame_number}: {e}")
        frame_row = [frame_number, timestamp, 0] + [0.0] * (17 * 3) + ["(0.000000,0.000000,0.000000)"] * 6890
        all_frame_data.append(frame_row)
        processed_frame_numbers.add(frame_number)
        processing_success = False
    
    processing_time = time.time() - processing_start_time
    log_row = [
        frame_number, timestamp, processing_time,
        yolo_detected, smpl_detected, batch_id, processing_type, error_message
    ]
    all_processing_log.append(log_row)
    
    return {
        'frame_number': frame_number,
        'timestamp': timestamp,
        'processing_time': processing_time,
        'yolo_detected': yolo_detected,
        'smpl_detected': smpl_detected,
        'processed': processing_success
    }

def post_process_remaining_frames():
    """Post-process any frames that weren't processed during live capture"""
    print("\n🔄 Starting post-processing of remaining frames...")
    
    if not os.path.exists(RAW_FRAMES_FOLDER):
        print("⚠️  No raw frames folder found, skipping post-processing")
        return 0
    
    frame_files = glob.glob(os.path.join(RAW_FRAMES_FOLDER, "frame_*.jpg"))
    if not frame_files:
        print("⚠️  No raw frame files found, skipping post-processing")
        return 0
    
    frame_files.sort(key=lambda x: get_frame_number_from_filename(os.path.basename(x)) or 0)
    
    unprocessed_frames = []
    for frame_file in frame_files:
        frame_number = get_frame_number_from_filename(os.path.basename(frame_file))
        if frame_number is not None and frame_number not in processed_frame_numbers:
            unprocessed_frames.append((frame_file, frame_number))
    
    if not unprocessed_frames:
        print("✅ All frames have been processed during live capture")
        return 0
    
    print(f"📋 Found {len(unprocessed_frames)} unprocessed frames out of {len(frame_files)} total frames")
    print(f"🔧 Processing coverage during live capture: {len(processed_frame_numbers)}/{len(frame_files)} ({len(processed_frame_numbers)/len(frame_files)*100:.1f}%)")
    
    global estimator, yolo_model, batch_timing_log
    if estimator is None or yolo_model is None:
        print("🤖 Initializing models for post-processing...")
        if not init_models():
            print("❌ Failed to initialize models for post-processing")
            return 0
    
    processed_count = 0
    batch_size = 32
    
    print(f"🚀 Processing {len(unprocessed_frames)} remaining frames in batches of {batch_size}")
    
    for i in range(0, len(unprocessed_frames), batch_size):
        batch = unprocessed_frames[i:i+batch_size]
        batch_id = f"post_{i//batch_size + 1}"
        
        batch_start_time = time.time()
        print(f"📦 Post-processing batch {batch_id}: frames {batch[0][1]} to {batch[-1][1]} ({len(batch)} frames)")
        
        for frame_file, frame_number in batch:
            timestamp = get_timestamp_from_frame_number(frame_number)
            result = process_single_frame(frame_file, frame_number, timestamp, batch_id, "post")
            processed_count += 1
            
            if processed_count % 10 == 0:
                progress = processed_count / len(unprocessed_frames) * 100
                print(f"   📊 Post-processing progress: {processed_count}/{len(unprocessed_frames)} ({progress:.1f}%)")
        
        batch_time = time.time() - batch_start_time
        avg_frame_time = batch_time / len(batch)
        effective_fps = len(batch) / batch_time if batch_time > 0 else 0.0
        print(f"✅ Batch {batch_id} complete: {batch_time:.1f}s total, {avg_frame_time:.2f}s/frame")
        
        batch_timing_log.append([
            str(batch_id),
            "post",
            batch_start_time,
            batch_start_time + batch_time,
            batch_time,
            len(batch),
            avg_frame_time,
            effective_fps
        ])
    
    print(f"🏁 Post-processing complete! Processed {processed_count} additional frames")
    return processed_count

def create_videos_from_images():
    """Create video only from combined overlay images"""
    print("🎬 Creating video from combined overlay images...")
    
    created_videos = []
    
    try:
        if not os.path.exists(COMBINED_OVERLAY_FOLDER):
            print(f"⚠️  Folder {COMBINED_OVERLAY_FOLDER} does not exist, no video will be created")
            return created_videos
            
        image_files = [f for f in os.listdir(COMBINED_OVERLAY_FOLDER) if '_combined_overlay.png' in f]
        
        if not image_files:
            print(f"⚠️  No combined overlay images found, no video will be created")
            return created_videos
        
        image_files.sort(key=lambda x: int(x.split('_')[1]))
        
        print(f"📹 Creating combined overlay video with {len(image_files)} frames...")
        
        first_img_path = os.path.join(COMBINED_OVERLAY_FOLDER, image_files[0])
        first_img = cv2.imread(first_img_path)
        if first_img is None:
            print(f"❌ Could not read first image {first_img_path}, no video created")
            return created_videos
            
        height, width, _ = first_img.shape
        
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        out = cv2.VideoWriter(COMBINED_VIDEO_PATH, fourcc, VIDEO_FPS, (width, height))
        
        if not out.isOpened():
            print(f"❌ Could not create video writer for combined overlay video")
            return created_videos
        
        frames_written = 0
        for img_file in image_files:
            img_path = os.path.join(COMBINED_OVERLAY_FOLDER, img_file)
            img = cv2.imread(img_path)
            
            if img is not None:
                if img.shape[:2] != (height, width):
                    img = cv2.resize(img, (width, height))
                out.write(img)
                frames_written += 1
            else:
                print(f"⚠️  Could not read image {img_path}")
        
        out.release()
        
        if frames_written > 0:
            file_size = os.path.getsize(COMBINED_VIDEO_PATH) / (1024 * 1024)
            print(f"✅ Combined overlay video created: {COMBINED_VIDEO_PATH}")
            print(f"   📊 {frames_written} frames, {width}x{height}, {VIDEO_FPS}fps, {file_size:.1f}MB")
            created_videos.append(COMBINED_VIDEO_PATH)
        else:
            print(f"❌ No frames written for combined overlay video")
            if os.path.exists(COMBINED_VIDEO_PATH):
                os.remove(COMBINED_VIDEO_PATH)
                
    except Exception as e:
        print(f"❌ Error creating combined overlay video: {e}")
    
    return created_videos

def save_final_data(total_execution_time_sec=None):
    """Save all collected data to files"""
    global all_frame_data, all_processing_log, all_obj_vertices, batch_timing_log
    
    print("💾 Saving final data files...")
    files_saved = []
    
    try:
        all_frame_data.sort(key=lambda x: x[0])
        all_processing_log.sort(key=lambda x: x[0])
        
        if all_frame_data:
            csv_header = create_csv_header()
            with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(csv_header)
                writer.writerows(all_frame_data)
            print(f"✅ Frame data CSV saved: {FRAME_DATA_CSV_PATH} ({len(all_frame_data)} rows)")
            files_saved.append(FRAME_DATA_CSV_PATH)
        
        if all_processing_log:
            log_header = create_processing_log_header()
            with open(PROCESSING_LOG_PATH, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(log_header)
                writer.writerows(all_processing_log)
            print(f"✅ Processing log CSV saved: {PROCESSING_LOG_PATH} ({len(all_processing_log)} rows)")
            files_saved.append(PROCESSING_LOG_PATH)
        
        if batch_timing_log:
            batch_header = create_batch_timing_header()
            with open(POST_PROCESSING_LOG_PATH, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(batch_header)
                writer.writerows(batch_timing_log)
            print(f"✅ Batch timing CSV saved: {POST_PROCESSING_LOG_PATH} ({len(batch_timing_log)} batches)")
            files_saved.append(POST_PROCESSING_LOG_PATH)
        
        if all_obj_vertices:
            with open(MERGED_OBJ_PATH, 'w') as f:
                f.write("# Merged normalized SMPL mesh vertices from RTSP stream\n")
                f.write(f"# Total frames processed: {len(all_frame_data)}\n")
                f.write(f"# Normalization: height=1.7m, pelvis-centered, feet at y=0\n")
                f.write(f"# Processing completed: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                for v_line in all_obj_vertices:
                    f.write(v_line + "\n")
            print(f"✅ Merged normalized OBJ saved: {MERGED_OBJ_PATH} ({len(all_obj_vertices)} vertices)")
            files_saved.append(MERGED_OBJ_PATH)
        
        summary_path = os.path.join(CSV_FILES_FOLDER, "processing_summary.txt")
        with open(summary_path, 'w') as f:
            f.write("RTSP Stream Processing Summary (with Mesh Normalization)\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Total frames captured: {captured_frame_count}\n")
            f.write(f"Total frames selected for processing: {selected_frame_count}\n")
            f.write(f"Total frames processed: {len(all_frame_data)}\n")
            f.write(f"Processing rate target: {PROCESSING_FPS} FPS\n\n")
            
            f.write("✨ Mesh Normalization Applied:\n")
            f.write("  - Target height: 1.7 meters\n")
            f.write("  - Pelvis centered at origin (0,0,0)\n")
            f.write("  - Feet positioned at y=0\n")
            f.write("  - Distance-invariant representation\n\n")
            
            if total_execution_time_sec is not None:
                f.write(f"Total execution time: {total_execution_time_sec:.2f} seconds ({total_execution_time_sec/60.0:.2f} minutes)\n\n")
            
            if all_processing_log:
                live_processing = [row for row in all_processing_log if row[6] == "live"]
                post_processing = [row for row in all_processing_log if row[6] == "post"]
                
                f.write("Processing Breakdown:\n")
                f.write(f"  Live processing: {len(live_processing)} frames\n")
                f.write(f"  Post-processing: {len(post_processing)} frames\n")
                
                if len(live_processing) > 0:
                    live_coverage = len(live_processing) / selected_frame_count * 100 if selected_frame_count > 0 else 0
                    f.write(f"  Live processing coverage: {live_coverage:.1f}%\n")
                
                f.write("\n")
                
                yolo_detections = sum(1 for row in all_processing_log if row[3])
                smpl_detections = sum(1 for row in all_processing_log if row[4])
                total_processing_time = sum(row[2] for row in all_processing_log)
                
                f.write(f"Frames with YOLO detections: {yolo_detections} ({yolo_detections/len(all_processing_log)*100:.1f}%)\n")
                f.write(f"Frames with SMPL detections: {smpl_detections} ({smpl_detections/len(all_processing_log)*100:.1f}%)\n")
                f.write(f"Average processing time per frame: {total_processing_time/len(all_processing_log):.2f}s\n")
                f.write(f"Total processing time (sum of per-frame): {total_processing_time:.1f}s\n\n")
            
            if batch_timing_log:
                live_batches = [b for b in batch_timing_log if b[1] == "live"]
                post_batches = [b for b in batch_timing_log if b[1] == "post"]
                f.write("Batch Timing Summary:\n")
                f.write(f"  Live batches: {len(live_batches)}\n")
                f.write(f"  Post batches: {len(post_batches)}\n")
                avg_live = (sum(b[4] for b in live_batches) / len(live_batches)) if live_batches else 0.0
                avg_post = (sum(b[4] for b in post_batches) / len(post_batches)) if post_batches else 0.0
                f.write(f"  Avg live batch duration: {avg_live:.2f}s\n")
                f.write(f"  Avg post batch duration: {avg_post:.2f}s\n\n")
            
            f.write("Folder Structure:\n")
            f.write(f"- {RAW_FRAMES_FOLDER}: Original RTSP frames\n")
            f.write(f"- {YOLO_ONLY_FOLDER}: YOLO keypoint visualizations\n")
            f.write(f"- {COMBINED_OVERLAY_FOLDER}: SMPL + YOLO combined\n")
            f.write(f"- {SMPL_RENDERED_FOLDER}: SMPL mesh renderings\n")
            f.write(f"- {OBJ_FILES_FOLDER}: Individual and merged OBJ files (normalized)\n")
            f.write(f"- {CSV_FILES_FOLDER}: Data and log files\n")
            f.write(f"- {VIDEO_OUTPUT_FOLDER}: Generated videos\n")
        
        print(f"✅ Summary saved: {summary_path}")
        files_saved.append(summary_path)
        
    except Exception as e:
        print(f"❌ Error saving final data: {e}")
    
    return files_saved

# -------------------------------
# Thread 1: Continuous RTSP Frame Capture
# -------------------------------
def rtsp_capture_thread(rtsp_url):
    """Thread 1: Continuously capture ALL frames from RTSP stream"""
    global captured_frame_count
    
    print(f"🎥 Thread 1: Starting continuous RTSP capture from: {rtsp_url}")
    
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print(f"❌ Error: Could not open RTSP stream: {rtsp_url}")
        stop_threads.set()
        return
    
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    print("✅ Thread 1: RTSP capture started - capturing ALL frames continuously")
    
    try:
        while not stop_threads.is_set():
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Thread 1: Failed to read frame from RTSP stream")
                time.sleep(0.1)
                continue
            
            timestamp = time.time()
            frame_info = {
                'frame_number': captured_frame_count,
                'frame': frame.copy(),
                'timestamp': timestamp
            }
            
            try:
                raw_frame_queue.put(frame_info, timeout=0.01)
                captured_frame_count += 1
                
                if captured_frame_count % 1000 == 0:
                    print(f"🎬 Thread 1: Captured {captured_frame_count} total frames | Queue: {raw_frame_queue.qsize()}")
                    
            except queue.Full:
                if captured_frame_count % 100 == 0:
                    print(f"⚠️  Thread 1: Raw frame queue full, dropping frame {captured_frame_count}")
                captured_frame_count += 1
                continue
                
    except Exception as e:
        print(f"❌ Thread 1: Error in capture thread: {e}")
    finally:
        cap.release()
        print(f"🛑 Thread 1: RTSP capture stopped. Total frames captured: {captured_frame_count}")
        
        try:
            raw_frame_queue.put(None, timeout=5.0)
        except queue.Full:
            print("⚠️  Thread 1: Could not send stop signal")

# -------------------------------
# Thread 2: Frame Selection and Batching
# -------------------------------
def frame_selection_thread():
    """Thread 2: Select frames at PROCESSING_FPS and create batches of BATCH_SIZE frames"""
    global selected_frame_count
    
    print(f"📦 Thread 2: Starting frame selection and batching at {PROCESSING_FPS} FPS")
    
    last_selection_time = 0
    frame_buffer = []
    batch_counter = 0
    
    print("✅ Thread 2: Frame selection thread ready")
    
    try:
        while True:
            try:
                frame_info = raw_frame_queue.get(timeout=2.0)
                
                if frame_info is None:
                    print("📝 Thread 2: Received stop signal from capture thread")
                    break
                
                current_time = frame_info['timestamp']
                
                if current_time - last_selection_time >= FRAME_SKIP_INTERVAL:
                    raw_frame_path = os.path.join(RAW_FRAMES_FOLDER, f"frame_{frame_info['frame_number']:06d}.jpg")
                    cv2.imwrite(raw_frame_path, frame_info['frame'])
                    
                    frame_buffer.append(frame_info)
                    selected_frame_count += 1
                    last_selection_time = current_time
                    
                    if len(frame_buffer) == BATCH_SIZE:
                        batch_counter += 1
                        try:
                            batch_queue.put(frame_buffer.copy(), timeout=0.1)
                            print(f"📦 Thread 2: Sent batch {batch_counter} with frames {frame_buffer[0]['frame_number']}-{frame_buffer[-1]['frame_number']} | Selected: {selected_frame_count} | Queue: {batch_queue.qsize()}")
                            frame_buffer.clear()
                            
                        except queue.Full:
                            print("⚠️  Thread 2: Batch queue full, dropping oldest batch")
                            try:
                                batch_queue.get_nowait()
                                batch_queue.put(frame_buffer.copy(), timeout=0.1)
                                print("🔄 Thread 2: Replaced oldest batch with newest")
                            except:
                                pass
                            frame_buffer.clear()
                
                if frame_info['frame_number'] % 1000 == 0:
                    selection_rate = selected_frame_count / (frame_info['frame_number'] + 1) * 100
                    print(f"📊 Thread 2: Selection rate: {selection_rate:.1f}% ({selected_frame_count}/{frame_info['frame_number'] + 1})")
                    
            except queue.Empty:
                if stop_threads.is_set():
                    print("🛑 Thread 2: Received stop signal")
                    break
                continue
                
    except Exception as e:
        print(f"❌ Thread 2: Critical error in selection thread: {e}")
    finally:
        if len(frame_buffer) > 0:
            batch_counter += 1
            try:
                batch_queue.put(frame_buffer.copy(), timeout=5.0)
                print(f"📦 Thread 2: Sent final batch {batch_counter} with {len(frame_buffer)} frames")
            except queue.Full:
                print("⚠️  Thread 2: Could not send final batch")
        
        try:
            batch_queue.put(None, timeout=5.0)
        except queue.Full:
            print("⚠️  Thread 2: Could not send stop signal to processing thread")
        
        print(f"🛑 Thread 2: Frame selection stopped. Selected {selected_frame_count} frames in {batch_counter} batches")

# -------------------------------
# Thread 3: YOLO + SMPL Processing
# -------------------------------
def model_processing_thread():
    """Thread 3: Process batches of frames with YOLO and SMPL models"""
    global all_frame_data, all_processing_log, all_obj_vertices, processed_frame_count, batch_timing_log
    
    print("🤖 Thread 3: Starting model processing thread...")
    
    if not init_models():
        print("❌ Thread 3: Failed to initialize models")
        processing_complete.set()
        return
    
    batch_counter = 0
    
    print("✅ Thread 3: Model processing thread ready")
    
    try:
        while True:
            try:
                batch_frames = batch_queue.get(timeout=5.0)
                
                if batch_frames is None:
                    print("📝 Thread 3: Received stop signal from selection thread")
                    break
                
                batch_counter += 1
                batch_start_time = time.time()
                print(f"🔄 Thread 3: Processing batch {batch_counter} with {len(batch_frames)} frames...")
                
                batch_results = []
                
                for frame_info in batch_frames:
                    frame_number = frame_info['frame_number']
                    frame = frame_info['frame']
                    timestamp = frame_info['timestamp']
                    
                    temp_img_path = os.path.join(RAW_FRAMES_FOLDER, f"temp_frame_{frame_number}.jpg")
                    cv2.imwrite(temp_img_path, frame)
                    
                    result = process_single_frame(temp_img_path, frame_number, timestamp, batch_counter, "live")
                    batch_results.append(result)
                    processed_frame_count += 1
                    
                    if os.path.exists(temp_img_path):
                        os.remove(temp_img_path)
                
                results_queue.put(batch_results)
                
                batch_time = time.time() - batch_start_time
                avg_frame_time = batch_time / len(batch_frames)
                effective_fps = len(batch_frames) / batch_time if batch_time > 0 else 0.0
                print(f"✅ Thread 3: Batch {batch_counter} complete | {batch_time:.1f}s total | {avg_frame_time:.2f}s/frame | {effective_fps:.1f} FPS | Queue: {batch_queue.qsize()}")
                
                batch_timing_log.append([
                    str(batch_counter),
                    "live",
                    batch_start_time,
                    batch_start_time + batch_time,
                    batch_time,
                    len(batch_frames),
                    avg_frame_time,
                    effective_fps
                ])
                
                if stop_threads.is_set():
                    print("🛑 Thread 3: Received stop signal during batch processing")
                    break
                
            except queue.Empty:
                if stop_threads.is_set():
                    print("🛑 Thread 3: Received stop signal")
                    break
                continue
                
    except Exception as e:
        print(f"❌ Thread 3: Critical error in processing thread: {e}")
    finally:
        processing_complete.set()
        print(f"🏁 Thread 3: Model processing thread stopped. Processed {processed_frame_count} frames in {batch_counter} batches")

# -------------------------------
# Main execution
# -------------------------------
def main():
    global all_frame_data, all_processing_log, all_obj_vertices
    global captured_frame_count, selected_frame_count, processed_frame_count
    global pipeline_start_time
    
    pipeline_start_time = time.time()
    
    # RTSP credentials  
    ip = "192.168.0.106"
    username = "admin"
    password = "admin@123"
    
    rtsp_url = f"rtsp://{username}:{password}@{ip}:554/cam/realmonitor?channel=1&subtype=0"
    
    print("🚀 Starting Enhanced 3-Thread RTSP SMPL Processing System with Mesh Normalization")
    print(f"📡 RTSP URL: {rtsp_url}")
    print(f"⚙️  Processing rate: {PROCESSING_FPS} FPS (1 frame every {FRAME_SKIP_INTERVAL:.3f}s)")
    print(f"📦 Batch size: {BATCH_SIZE} frames")
    print(f"📁 Main output folder: {MAIN_OUTPUT_FOLDER}")
    print(f"🎬 Video output: {VIDEO_FPS}fps, codec: {VIDEO_CODEC}")
    print("\n✨ Mesh Normalization Features:")
    print("   📏 Fixed body height: 1.7 meters")
    print("   🎯 Pelvis centered at origin (0,0,0)")
    print("   👣 Feet positioned at y=0")
    print("   📐 Distance-invariant representation")
    print("\n🔧 Thread Architecture:")
    print("   🧵 Thread 1: Continuous RTSP capture (ALL frames)")
    print(f"   🧵 Thread 2: Frame selection at {PROCESSING_FPS} FPS + batching")
    print("   🧵 Thread 3: YOLO + SMPL processing with normalization")
    print("   🔄 Post-Processing: Handle any missed frames after capture")
    print(f"\n📂 Folder structure:")
    print(f"  📁 {RAW_FRAMES_FOLDER} - Selected frames at {PROCESSING_FPS} FPS")
    print(f"  📁 {PROCESSED_IMAGES_FOLDER}")
    print(f"     📁 {YOLO_ONLY_FOLDER} - YOLO keypoints only")
    print(f"     📁 {COMBINED_OVERLAY_FOLDER} - SMPL + YOLO combined")
    print(f"     📁 {SMPL_RENDERED_FOLDER} - SMPL mesh renderings")
    print(f"  📁 {OBJ_FILES_FOLDER} - Normalized OBJ files")
    print(f"  📁 {CSV_FILES_FOLDER} - Data and log CSV files")
    print(f"  📁 {VIDEO_OUTPUT_FOLDER} - Combined overlay video")
    print("\n💡 Key Features:")
    print("   ✅ 100% processing coverage with post-processing fallback")
    print("   ✅ Mesh normalization for consistent analysis")
    print("   ✅ Distance-invariant body representation")
    print("   ✅ Enhanced error handling and recovery")
    print("\n⚡ All threads run in parallel for real-time processing")
    print("🛑 Press Ctrl+C to stop recording gracefully\n")
    
    capture_thread = threading.Thread(target=rtsp_capture_thread, args=(rtsp_url,), daemon=True)
    selection_thread = threading.Thread(target=frame_selection_thread, daemon=True)
    processing_thread = threading.Thread(target=model_processing_thread, daemon=True)
    
    capture_thread.start()
    time.sleep(1)
    selection_thread.start()
    time.sleep(1)
    processing_thread.start()
    
    processed_frames = 0
    last_status_time = time.time()
    
    try:
        print("🎬 All threads started - Processing frames with normalization")
        print("📊 Live Status:")
        print("   Captured | Selected | Processed | YOLO | SMPL | Queues")
        print("   ---------|----------|-----------|------|------|-------")
        
        while capture_thread.is_alive() or selection_thread.is_alive() or processing_thread.is_alive() or not results_queue.empty():
            try:
                results = results_queue.get(timeout=0.5)
                
                yolo_count = sum(1 for r in results if r['yolo_detected'])
                smpl_count = sum(1 for r in results if r['smpl_detected'])
                processed_frames += len(results)
                
                raw_queue_size = raw_frame_queue.qsize()
                batch_queue_size = batch_queue.qsize()
                
                print(f"   {captured_frame_count:8d} | {selected_frame_count:8d} | {processed_frames:9d} | {yolo_count:4d} | {smpl_count:4d} | {raw_queue_size:2d}/{batch_queue_size:2d}")
                
                if processed_frames % (BATCH_SIZE * 5) == 0:
                    current_time = time.time()
                    time_elapsed = current_time - last_status_time
                    
                    print(f"\n📈 Summary after {processed_frames} processed frames:")
                    if captured_frame_count > 0:
                        selection_rate = selected_frame_count / captured_frame_count * 100
                        processing_rate = processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
                        print(f"   🎯 Selection rate: {selection_rate:.1f}% ({selected_frame_count}/{captured_frame_count})")
                        print(f"   🔄 Processing rate: {processing_rate:.1f}% ({processed_frames}/{selected_frame_count})")
                    
                    threads_status = f"Capture={capture_thread.is_alive()}, Selection={selection_thread.is_alive()}, Processing={processing_thread.is_alive()}"
                    print(f"   🧵 Thread status: {threads_status}")
                    print(f"   📦 Queue sizes: Raw={raw_queue_size}, Batch={batch_queue_size}\n")
                    
                    last_status_time = current_time
                        
            except queue.Empty:
                if time.time() - last_status_time > 10.0:
                    if capture_thread.is_alive() or selection_thread.is_alive() or processing_thread.is_alive():
                        threads_alive = sum([capture_thread.is_alive(), selection_thread.is_alive(), processing_thread.is_alive()])
                        print(f"⏳ Status: {threads_alive}/3 threads active | Queues: {raw_frame_queue.qsize()}/{batch_queue.qsize()}")
                        last_status_time = time.time()
                continue
                
    except KeyboardInterrupt:
        pass
    
    if not stop_threads.is_set():
        stop_threads.set()
    
    print("\n\n🛑 Initiating graceful shutdown of all threads...")
    
    print("⏳ Waiting for processing thread to finish...")
    if processing_thread.is_alive():
        processing_thread.join(timeout=60.0)
        if processing_thread.is_alive():
            print("⚠️  Processing thread didn't stop gracefully")
        else:
            print("✅ Processing thread stopped")
    
    print("⏳ Waiting for selection thread to finish...")
    if selection_thread.is_alive():
        selection_thread.join(timeout=10.0)
        if selection_thread.is_alive():
            print("⚠️  Selection thread didn't stop gracefully")
        else:
            print("✅ Selection thread stopped")
    
    print("⏳ Waiting for capture thread to finish...")
    if capture_thread.is_alive():
        capture_thread.join(timeout=10.0)
        if capture_thread.is_alive():
            print("⚠️  Capture thread didn't stop gracefully")
        else:
            print("✅ Capture thread stopped")
    
    print("📋 Collecting final results from live processing...")
    remaining_results = 0
    try:
        while True:
            results = results_queue.get_nowait()
            for result in results:
                remaining_results += 1
    except queue.Empty:
        pass
    
    if remaining_results > 0:
        print(f"📊 Processed {remaining_results} additional frames during shutdown")
    
    print(f"\n🔄 === POST-PROCESSING PHASE ===")
    print(f"📊 Live processing completed: {len(processed_frame_numbers)} frames processed")
    
    post_processed_count = post_process_remaining_frames()
    
    raw_frame_files = glob.glob(os.path.join(RAW_FRAMES_FOLDER, "frame_*.jpg"))
    total_raw_frames = len(raw_frame_files)
    total_processed_frames = len(all_frame_data)
    
    print(f"\n📊 Final Processing Verification:")
    print(f"   🎬 Total frames saved to disk: {total_raw_frames}")
    print(f"   🔄 Total frames processed (live): {processed_frames}")
    print(f"   🔄 Total frames processed (post): {post_processed_count}")
    print(f"   ✅ Total frames in final dataset: {total_processed_frames}")
    print(f"   📈 Processing coverage: {total_processed_frames}/{total_raw_frames} ({total_processed_frames/total_raw_frames*100 if total_raw_frames > 0 else 0:.1f}%)")
    
    if total_processed_frames == total_raw_frames:
        print("   🎉 100% processing coverage achieved!")
    elif total_processed_frames > total_raw_frames * 0.95:
        print("   ✅ Excellent processing coverage (>95%)")
    else:
        print("   ⚠️  Some frames may still be unprocessed")
    
    total_execution_time_sec = time.time() - pipeline_start_time
    print(f"\n⏱️  Total execution time: {total_execution_time_sec:.2f} seconds ({total_execution_time_sec/60.0:.2f} minutes)")
    
    saved_files = save_final_data(total_execution_time_sec=total_execution_time_sec)
    created_videos = create_videos_from_images()
    
    print(f"\n✅ All processing complete with mesh normalization!")
    print(f"📈 Final Statistics:")
    print(f"   🎬 Total frames captured: {captured_frame_count}")
    print(f"   📋 Total frames selected: {selected_frame_count}")
    print(f"   🔄 Total frames processed (live): {processed_frames}")
    print(f"   🔄 Total frames processed (post): {post_processed_count}")
    print(f"   ✅ Total frames in dataset: {total_processed_frames}")
    
    if captured_frame_count > 0:
        selection_rate = selected_frame_count / captured_frame_count * 100
        live_processing_rate = processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
        final_processing_rate = total_processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
        
        print(f"   📊 Selection efficiency: {selection_rate:.1f}%")
        print(f"   📊 Live processing efficiency: {live_processing_rate:.1f}%")
        print(f"   📊 Final processing efficiency: {final_processing_rate:.1f}%")
    
    print(f"\n💾 Files saved: {len(saved_files)}")
    for file_path in saved_files:
        print(f"   📄 {file_path}")
    
    print(f"\n🎬 Videos created: {len(created_videos)}")
    for video_path in created_videos:
        file_size = os.path.getsize(video_path) / (1024 * 1024) if os.path.exists(video_path) else 0
        print(f"   🎥 {video_path} ({file_size:.1f}MB)")
    
    print(f"\n📂 Final output summary:")
    
    try:
        raw_count = len([f for f in os.listdir(RAW_FRAMES_FOLDER) if f.startswith('frame_')]) if os.path.exists(RAW_FRAMES_FOLDER) else 0
        yolo_count = len(os.listdir(YOLO_ONLY_FOLDER)) if os.path.exists(YOLO_ONLY_FOLDER) else 0
        combined_count = len(os.listdir(COMBINED_OVERLAY_FOLDER)) if os.path.exists(COMBINED_OVERLAY_FOLDER) else 0
        smpl_count = len(os.listdir(SMPL_RENDERED_FOLDER)) if os.path.exists(SMPL_RENDERED_FOLDER) else 0
        obj_count = len([f for f in os.listdir(OBJ_FILES_FOLDER) if f.endswith('.obj')]) if os.path.exists(OBJ_FILES_FOLDER) else 0
        csv_count = len([f for f in os.listdir(CSV_FILES_FOLDER) if f.endswith('.csv')]) if os.path.exists(CSV_FILES_FOLDER) else 0
        video_count = len([f for f in os.listdir(VIDEO_OUTPUT_FOLDER) if f.endswith('.mp4')]) if os.path.exists(VIDEO_OUTPUT_FOLDER) else 0
        
        print(f"   📁 {RAW_FRAMES_FOLDER} - {raw_count} frames")
        print(f"   📁 {YOLO_ONLY_FOLDER} - {yolo_count} visualizations") 
        print(f"   📁 {COMBINED_OVERLAY_FOLDER} - {combined_count} overlays")
        print(f"   📁 {SMPL_RENDERED_FOLDER} - {smpl_count} renderings")
        print(f"   📁 {OBJ_FILES_FOLDER} - {obj_count} normalized OBJ files")
        print(f"   📁 {CSV_FILES_FOLDER} - {csv_count} CSV files")
        print(f"   📁 {VIDEO_OUTPUT_FOLDER} - {video_count} videos")
        
    except Exception as e:
        print(f"   ⚠️  Error counting output files: {e}")
    
    print(f"\n🎉 Processing complete with normalized meshes!")
    print("   ✅ All meshes normalized to 1.7m height")
    print("   ✅ Pelvis-centered, distance-invariant representation")
    print("   ✅ Ready for consistent analysis and comparison")
    print(f"   ⏱️  Total execution time: {total_execution_time_sec:.2f}s")
    
    return total_processed_frames

if __name__ == "__main__":
    main()







#####################################  RTSP with time for multiple persons #####################################################################33







# import os
# import numpy as np
# import cv2
# from PIL import Image
# import csv
# import threading
# import queue
# import time
# import glob
# import re
# from collections import deque
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator
# import signal
# import sys

# # -------------------------------
# # Configuration (same as before)
# # -------------------------------
# MAIN_OUTPUT_FOLDER = "./rtsp_output"
# RAW_FRAMES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "raw_frames")
# PROCESSED_IMAGES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "processed_images")
# OBJ_FILES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "obj_files")
# CSV_FILES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "csv_files")
# VIDEO_OUTPUT_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "videos")

# YOLO_ONLY_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "yolo_only")
# COMBINED_OVERLAY_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "combined_overlay")
# SMPL_RENDERED_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "smpl_rendered")

# folders_to_create = [
#     MAIN_OUTPUT_FOLDER, RAW_FRAMES_FOLDER, PROCESSED_IMAGES_FOLDER,
#     OBJ_FILES_FOLDER, CSV_FILES_FOLDER, YOLO_ONLY_FOLDER,
#     COMBINED_OVERLAY_FOLDER, SMPL_RENDERED_FOLDER, VIDEO_OUTPUT_FOLDER
# ]

# for folder in folders_to_create:
#     os.makedirs(folder, exist_ok=True)

# MERGED_OBJ_PATH = os.path.join(OBJ_FILES_FOLDER, "merged_smpl_mesh.obj")
# FRAME_DATA_CSV_PATH = os.path.join(CSV_FILES_FOLDER, "frame_data_complete.csv")
# PROCESSING_LOG_PATH = os.path.join(CSV_FILES_FOLDER, "processing_log.csv")
# POST_PROCESSING_LOG_PATH = os.path.join(CSV_FILES_FOLDER, "post_processing_log.csv")
# COMBINED_VIDEO_PATH = os.path.join(VIDEO_OUTPUT_FOLDER, "combined_overlay.mp4")

# BATCH_SIZE = 64
# FRAME_BUFFER_SIZE = 1000
# BATCH_BUFFER_SIZE = 20
# PROCESSING_FPS = 25
# FRAME_SKIP_INTERVAL = 1.0 / PROCESSING_FPS

# VIDEO_FPS = 25
# VIDEO_CODEC = 'mp4v'

# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# # Global variables
# raw_frame_queue = queue.Queue(maxsize=FRAME_BUFFER_SIZE)
# batch_queue = queue.Queue(maxsize=BATCH_BUFFER_SIZE)
# results_queue = queue.Queue()
# stop_threads = threading.Event()
# processing_complete = threading.Event()

# all_frame_data = []
# all_processing_log = []
# all_obj_vertices = []
# processed_frame_numbers = set()
# batch_timing_log = []

# captured_frame_count = 0
# selected_frame_count = 0
# processed_frame_count = 0
# pipeline_start_time = None

# estimator = None
# yolo_model = None

# # Color palette for different persons
# PERSON_COLORS = [
#     (255, 0, 0),    # Red
#     (0, 255, 0),    # Green
#     (0, 0, 255),    # Blue
#     (255, 255, 0),  # Yellow
#     (255, 0, 255),  # Magenta
#     (0, 255, 255),  # Cyan
#     (255, 128, 0),  # Orange
#     (128, 0, 255),  # Purple
# ]

# def signal_handler(signum, frame):
#     print(f"\n🛑 Received signal {signum} - Initiating graceful shutdown...")
#     stop_threads.set()

# signal.signal(signal.SIGINT, signal_handler)
# signal.signal(signal.SIGTERM, signal_handler)

# def init_models():
#     """Initialize models in processing thread"""
#     global estimator, yolo_model
    
#     try:
#         estimator = HumanMeshEstimator()
#         estimator.model.eval()
#         device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
#         estimator.model.to(device)
        
#         yolo_model = YOLO('yolov8n-pose.pt')
#         print("Models initialized successfully")
#         return True
#     except Exception as e:
#         print(f"Error initializing models: {e}")
#         return False

# # -------------------------------
# # MODIFIED: Multi-person utility functions
# # -------------------------------

# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     """Project 3D vertices into 2D using perspective projection."""
#     verts_cam = vertices + cam_trans.reshape(1, 3)
#     verts_2d = verts_cam @ cam_int.T
#     verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]
#     return verts_2d

# def extract_all_yolo_keypoints(yolo_results):
#     """Extract keypoints for ALL detected persons from YOLO results"""
#     try:
#         all_persons_keypoints = []
        
#         if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
#             # Iterate through all detected persons
#             for person_idx, person_keypoints in enumerate(yolo_results[0].keypoints.data):
#                 keypoints = []
#                 for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
#                     keypoints.extend([float(x), float(y), float(conf)])
#                 all_persons_keypoints.append(keypoints)
        
#         return all_persons_keypoints
#     except Exception as e:
#         print(f"Error extracting YOLO keypoints: {e}")
#         return []

# def get_person_bbox_from_keypoints(keypoints_flat):
#     """Get bounding box from keypoints for cropping"""
#     keypoints = np.array(keypoints_flat).reshape(17, 3)
#     valid_points = keypoints[keypoints[:, 2] > 0.5][:, :2]
    
#     if len(valid_points) == 0:
#         return None
    
#     x_min, y_min = valid_points.min(axis=0)
#     x_max, y_max = valid_points.max(axis=0)
    
#     # Add padding (20%)
#     padding_x = (x_max - x_min) * 0.2
#     padding_y = (y_max - y_min) * 0.2
    
#     x_min = max(0, x_min - padding_x)
#     y_min = max(0, y_min - padding_y)
#     x_max = x_max + padding_x
#     y_max = y_max + padding_y
    
#     return (int(x_min), int(y_min), int(x_max), int(y_max))

# def draw_keypoints_on_image(img, keypoints_flat, color=(255, 0, 0), person_id=None):
#     """Draw YOLO keypoints on image with optional person ID label"""
#     img_with_kpts = img.copy()
    
#     skeleton = [
#         [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
#         [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
#         [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
#         [2, 4], [3, 5], [4, 6], [5, 7]
#     ]
    
#     keypoints = np.array(keypoints_flat).reshape(17, 3)
    
#     # Draw keypoints
#     for kpt_idx, (x, y, conf) in enumerate(keypoints):
#         if conf > 0.5 and x > 0 and y > 0:
#             cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
#     # Draw skeleton
#     for connection in skeleton:
#         kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1
#         if (kpt1_idx < len(keypoints) and kpt2_idx < len(keypoints)):
#             x1, y1, conf1 = keypoints[kpt1_idx]
#             x2, y2, conf2 = keypoints[kpt2_idx]
            
#             if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
#                 cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
#     # Add person ID label if provided
#     if person_id is not None:
#         # Find nose position for label
#         nose_x, nose_y, nose_conf = keypoints[0]
#         if nose_conf > 0.5:
#             label_pos = (int(nose_x) - 20, int(nose_y) - 20)
#             cv2.putText(img_with_kpts, f"P{person_id}", label_pos, 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
#     return img_with_kpts

# def create_csv_header():
#     """Create CSV header with person_id, frame number, timestamp, YOLO keypoints, and SMPL vertices"""
#     header = ['frame_number', 'person_id', 'timestamp', 'label']
    
#     # Add YOLO keypoint headers
#     for kpt_name in KEYPOINT_NAMES:
#         header.extend([f'yolo_{kpt_name}_x', f'yolo_{kpt_name}_y', f'yolo_{kpt_name}_conf'])
    
#     # Add SMPL vertex headers
#     for vertex_idx in range(6890):
#         header.append(f'smpl_v{vertex_idx}')
    
#     return header

# def create_processing_log_header():
#     """Create header for processing log CSV with person count"""
#     return ['frame_number', 'timestamp', 'processing_time', 'num_persons_detected', 
#             'yolo_detected', 'smpl_detected', 'batch_id', 'processing_type', 'error_message']

# def create_batch_timing_header():
#     return ['batch_id', 'phase', 'start_time', 'end_time', 'duration_sec', 'num_frames', 'avg_sec_per_frame', 'effective_fps']

# def get_frame_number_from_filename(filename):
#     """Extract frame number from filename"""
#     match = re.search(r'frame_(\d+)', filename)
#     return int(match.group(1)) if match else None

# def get_timestamp_from_frame_number(frame_number):
#     """Generate timestamp for post-processing"""
#     return time.time() - (frame_number * FRAME_SKIP_INTERVAL)

# # -------------------------------
# # MODIFIED: Multi-person processing function
# # -------------------------------

# def process_single_frame(frame_path, frame_number, timestamp, batch_id, processing_type="live"):
#     """Process a single frame with multiple persons through YOLO and SMPL pipeline"""
#     global processed_frame_numbers, all_frame_data, all_processing_log, all_obj_vertices
    
#     processing_start_time = time.time()
#     error_message = ""
#     yolo_detected = False
#     smpl_detected = False
#     num_persons_detected = 0
    
#     try:
#         # Load the frame
#         frame = cv2.imread(frame_path)
#         if frame is None:
#             raise Exception(f"Could not load frame from {frame_path}")
        
#         # -------------------------------
#         # YOLO Keypoint Detection for ALL persons
#         # -------------------------------
#         yolo_results = yolo_model(frame_path)
#         all_persons_keypoints = extract_all_yolo_keypoints(yolo_results)
#         num_persons_detected = len(all_persons_keypoints)
        
#         yolo_detected = num_persons_detected > 0
        
#         # Initialize overlay image for combined visualization
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         combined_overlay_img = frame_rgb.copy()
#         yolo_only_img = frame_rgb.copy()
        
#         # -------------------------------
#         # Process each detected person
#         # -------------------------------
#         if num_persons_detected == 0:
#             # No persons detected - save empty row
#             frame_row = [frame_number, 0, timestamp, 0] + [0.0] * (17 * 3) + ["(0.000000,0.000000,0.000000)"] * 6890
#             all_frame_data.append(frame_row)
#         else:
#             for person_id, person_keypoints in enumerate(all_persons_keypoints):
#                 # Get color for this person
#                 person_color = PERSON_COLORS[person_id % len(PERSON_COLORS)]
                
#                 # Initialize row data for this person
#                 frame_row = [frame_number, person_id, timestamp, 0]  # frame_number, person_id, timestamp, label
#                 frame_row.extend(person_keypoints)
                
#                 # Draw YOLO keypoints for this person
#                 yolo_only_img = draw_keypoints_on_image(yolo_only_img, person_keypoints, 
#                                                        color=person_color, person_id=person_id)
#                 combined_overlay_img = draw_keypoints_on_image(combined_overlay_img, person_keypoints, 
#                                                                color=person_color, person_id=person_id)
                
#                 # -------------------------------
#                 # Human Mesh Estimation for this person
#                 # -------------------------------
#                 # Get bounding box for this person
#                 bbox = get_person_bbox_from_keypoints(person_keypoints)
                
#                 if bbox is not None:
#                     # Crop frame to person's bounding box
#                     x1, y1, x2, y2 = bbox
#                     cropped_frame = frame[y1:y2, x1:x2]
                    
#                     # Save cropped frame temporarily
#                     temp_crop_path = frame_path.replace('.jpg', f'_person_{person_id}_crop.jpg')
#                     cv2.imwrite(temp_crop_path, cropped_frame)
                    
#                     # Run SMPL estimation on cropped frame
#                     result = estimator.run_single_image(temp_crop_path)
                    
#                     # Clean up temporary file
#                     if os.path.exists(temp_crop_path):
#                         os.remove(temp_crop_path)
                    
#                     if result is None:
#                         smpl_vertices_tuples = ["(0.000000,0.000000,0.000000)"] * 6890
#                     else:
#                         smpl_detected = True
                        
#                         # Get SMPL mesh data
#                         full_mesh = result['vertices'][0].cpu().numpy()
#                         cam_trans = result['cam_trans'][0].cpu().numpy()
#                         cam_int = result['cam_int']
                        
#                         # Adjust mesh position to original frame coordinates
#                         # (mesh is in cropped frame coordinates, need to translate back)
#                         offset = np.array([x1, y1, 0])
                        
#                         # Flatten SMPL vertices as tuples
#                         smpl_vertices_tuples = []
#                         for vertex in full_mesh:
#                             smpl_vertices_tuples.append(f"({vertex[0]:.6f},{vertex[1]:.6f},{vertex[2]:.6f})")
                        
#                         # Save individual person OBJ
#                         obj_path = os.path.join(OBJ_FILES_FOLDER, 
#                                                f"frame_{frame_number:06d}_person_{person_id}_smpl_mesh.obj")
#                         with open(obj_path, "w") as f:
#                             f.write(f"# SMPL mesh for frame {frame_number}, person {person_id}\n")
#                             f.write(f"# Timestamp: {timestamp}\n")
#                             f.write(f"# Batch: {batch_id}\n")
#                             f.write(f"# Processing type: {processing_type}\n\n")
#                             for v in full_mesh:
#                                 f.write(f"v {v[0]} {v[1]} {v[2]}\n")
                        
#                         # Project SMPL vertices to 2D on combined overlay
#                         projected_2d = project_vertices_perspective(full_mesh, cam_trans, cam_int)
                        
#                         # Adjust projected points to original frame coordinates
#                         projected_2d[:, 0] += x1
#                         projected_2d[:, 1] += y1
                        
#                         img_h, img_w = combined_overlay_img.shape[:2]
#                         for pt in projected_2d.astype(int):
#                             x, y = pt
#                             if 0 <= x < img_w and 0 <= y < img_h:
#                                 cv2.circle(combined_overlay_img, (x, y), radius=1, 
#                                          color=person_color, thickness=-1)
                        
#                         # Collect for merged OBJ
#                         for i, v in enumerate(full_mesh):
#                             all_obj_vertices.append(
#                                 f"v {v[0]} {v[1]} {v[2]} # frame_{frame_number}_person_{person_id}_vertex_{i}_batch_{batch_id}_{processing_type}"
#                             )
#                 else:
#                     smpl_vertices_tuples = ["(0.000000,0.000000,0.000000)"] * 6890
                
#                 # Add SMPL vertices to frame row
#                 frame_row.extend(smpl_vertices_tuples)
                
#                 # Add this person's row to global data
#                 all_frame_data.append(frame_row)
        
#         # Save visualizations
#         if yolo_detected:
#             yolo_path = os.path.join(YOLO_ONLY_FOLDER, f"frame_{frame_number:06d}_yolo_only.png")
#             Image.fromarray(yolo_only_img).save(yolo_path)
        
#         overlay_path = os.path.join(COMBINED_OVERLAY_FOLDER, f"frame_{frame_number:06d}_combined_overlay.png")
#         Image.fromarray(combined_overlay_img).save(overlay_path)
        
#         processed_frame_numbers.add(frame_number)
#         processing_success = True
        
#     except Exception as e:
#         error_message = str(e)
#         print(f"❌ Error processing frame {frame_number}: {e}")
#         # Add empty row
#         frame_row = [frame_number, 0, timestamp, 0] + [0.0] * (17 * 3) + ["(0.000000,0.000000,0.000000)"] * 6890
#         all_frame_data.append(frame_row)
#         processed_frame_numbers.add(frame_number)
#         processing_success = False
    
#     # Calculate processing time
#     processing_time = time.time() - processing_start_time
    
#     # Add to processing log
#     log_row = [frame_number, timestamp, processing_time, num_persons_detected, 
#                yolo_detected, smpl_detected, batch_id, processing_type, error_message]
#     all_processing_log.append(log_row)
    
#     return {
#         'frame_number': frame_number,
#         'timestamp': timestamp,
#         'processing_time': processing_time,
#         'num_persons': num_persons_detected,
#         'yolo_detected': yolo_detected,
#         'smpl_detected': smpl_detected,
#         'processed': processing_success
#     }

# # ... (rest of the threading functions remain mostly the same, 
# # just update print statements to show num_persons instead of yolo/smpl separately)

# # The remaining functions (post_process_remaining_frames, create_videos_from_images, 
# # save_final_data, rtsp_capture_thread, frame_selection_thread, 
# # model_processing_thread, main) follow the same pattern but with updated logging
# def post_process_remaining_frames():
#     """Post-process any frames that weren't processed during live capture"""
#     print("\n🔄 Starting post-processing of remaining frames...")
    
#     if not os.path.exists(RAW_FRAMES_FOLDER):
#         print("⚠️  No raw frames folder found, skipping post-processing")
#         return 0
    
#     # Get all raw frame files
#     frame_files = glob.glob(os.path.join(RAW_FRAMES_FOLDER, "frame_*.jpg"))
#     if not frame_files:
#         print("⚠️  No raw frame files found, skipping post-processing")
#         return 0
    
#     # Sort frame files by frame number
#     frame_files.sort(key=lambda x: get_frame_number_from_filename(os.path.basename(x)) or 0)
    
#     # Find frames that haven't been processed
#     unprocessed_frames = []
#     for frame_file in frame_files:
#         frame_number = get_frame_number_from_filename(os.path.basename(frame_file))
#         if frame_number is not None and frame_number not in processed_frame_numbers:
#             unprocessed_frames.append((frame_file, frame_number))
    
#     if not unprocessed_frames:
#         print("✅ All frames have been processed during live capture")
#         return 0
    
#     print(f"📋 Found {len(unprocessed_frames)} unprocessed frames out of {len(frame_files)} total frames")
#     print(f"🔧 Processing coverage during live capture: {len(processed_frame_numbers)}/{len(frame_files)} ({len(processed_frame_numbers)/len(frame_files)*100:.1f}%)")
    
#     # Initialize models if not already done
#     global estimator, yolo_model, batch_timing_log
#     if estimator is None or yolo_model is None:
#         print("🤖 Initializing models for post-processing...")
#         if not init_models():
#             print("❌ Failed to initialize models for post-processing")
#             return 0
    
#     # Process remaining frames
#     processed_count = 0
#     batch_size = 32  # Smaller batch size for post-processing
    
#     print(f"🚀 Processing {len(unprocessed_frames)} remaining frames in batches of {batch_size}")
    
#     for i in range(0, len(unprocessed_frames), batch_size):
#         batch = unprocessed_frames[i:i+batch_size]
#         batch_id = f"post_{i//batch_size + 1}"
        
#         batch_start_time = time.time()
#         print(f"📦 Post-processing batch {batch_id}: frames {batch[0][1]} to {batch[-1][1]} ({len(batch)} frames)")
        
#         batch_results = []
#         for frame_file, frame_number in batch:
#             timestamp = get_timestamp_from_frame_number(frame_number)
#             result = process_single_frame(frame_file, frame_number, timestamp, batch_id, "post")
#             batch_results.append(result)
#             processed_count += 1
            
#             # Show progress every 10 frames
#             if processed_count % 10 == 0:
#                 progress = processed_count / len(unprocessed_frames) * 100
#                 print(f"   📊 Post-processing progress: {processed_count}/{len(unprocessed_frames)} ({progress:.1f}%)")
        
#         batch_time = time.time() - batch_start_time
#         avg_frame_time = batch_time / len(batch)
#         effective_fps = len(batch) / batch_time if batch_time > 0 else 0.0
#         print(f"✅ Batch {batch_id} complete: {batch_time:.1f}s total, {avg_frame_time:.2f}s/frame")
        
#         # NEW: log this post batch timing
#         batch_timing_log.append([
#             str(batch_id),
#             "post",
#             batch_start_time,
#             batch_start_time + batch_time,
#             batch_time,
#             len(batch),
#             avg_frame_time,
#             effective_fps
#         ])
    
#     print(f"🏁 Post-processing complete! Processed {processed_count} additional frames")
#     return processed_count

# def create_videos_from_images():
#     """Create video only from combined overlay images"""
#     print("🎬 Creating video from combined overlay images...")
    
#     video_config = {
#         'name': 'Combined Overlay',
#         'folder': COMBINED_OVERLAY_FOLDER,
#         'output': COMBINED_VIDEO_PATH,
#         'pattern': 'frame_*_combined_overlay.png',
#         'sort_key': lambda x: int(x.split('_')[1])
#     }
    
#     created_videos = []
    
#     try:
#         # Get all combined overlay image files
#         if not os.path.exists(video_config['folder']):
#             print(f"⚠️  Folder {video_config['folder']} does not exist, no video will be created")
#             return created_videos
            
#         image_files = []
#         for file in os.listdir(video_config['folder']):
#             if '_combined_overlay.png' in file:
#                 image_files.append(file)
        
#         if not image_files:
#             print(f"⚠️  No combined overlay images found, no video will be created")
#             return created_videos
        
#         # Sort files by frame number
#         image_files.sort(key=video_config['sort_key'])
        
#         print(f"📹 Creating combined overlay video with {len(image_files)} frames...")
        
#         # Read first image to get dimensions
#         first_img_path = os.path.join(video_config['folder'], image_files[0])
#         first_img = cv2.imread(first_img_path)
#         if first_img is None:
#             print(f"❌ Could not read first image {first_img_path}, no video created")
#             return created_videos
            
#         height, width, _ = first_img.shape
        
#         # Create video writer
#         fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
#         out = cv2.VideoWriter(video_config['output'], fourcc, VIDEO_FPS, (width, height))
        
#         if not out.isOpened():
#             print(f"❌ Could not create video writer for combined overlay video")
#             return created_videos
        
#         # Write frames to video
#         frames_written = 0
#         for img_file in image_files:
#             img_path = os.path.join(video_config['folder'], img_file)
#             img = cv2.imread(img_path)
            
#             if img is not None:
#                 # Resize if necessary
#                 if img.shape[:2] != (height, width):
#                     img = cv2.resize(img, (width, height))
#                 out.write(img)
#                 frames_written += 1
#             else:
#                 print(f"⚠️  Could not read image {img_path}")
        
#         out.release()
        
#         if frames_written > 0:
#             file_size = os.path.getsize(video_config['output']) / (1024 * 1024)  # MB
#             print(f"✅ Combined overlay video created: {video_config['output']}")
#             print(f"   📊 {frames_written} frames, {width}x{height}, {VIDEO_FPS}fps, {file_size:.1f}MB")
#             created_videos.append(video_config['output'])
#         else:
#             print(f"❌ No frames written for combined overlay video")
#             if os.path.exists(video_config['output']):
#                 os.remove(video_config['output'])
                
#     except Exception as e:
#         print(f"❌ Error creating combined overlay video: {e}")
    
#     return created_videos

# def save_final_data(total_execution_time_sec=None):
#     """Save all collected data to files"""
#     global all_frame_data, all_processing_log, all_obj_vertices, batch_timing_log
    
#     print("💾 Saving final data files...")
#     files_saved = []
    
#     try:
#         # Sort all data by frame number before saving
#         all_frame_data.sort(key=lambda x: x[0])  # Sort by frame_number (first column)
#         all_processing_log.sort(key=lambda x: x[0])  # Sort by frame_number (first column)
        
#         # Save main CSV if we have data
#         if all_frame_data:
#             csv_header = create_csv_header()
#             with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(csv_header)
#                 writer.writerows(all_frame_data)
#             print(f"✅ Frame data CSV saved: {FRAME_DATA_CSV_PATH} ({len(all_frame_data)} rows)")
#             files_saved.append(FRAME_DATA_CSV_PATH)
        
#         # Save processing log CSV if we have data
#         if all_processing_log:
#             log_header = create_processing_log_header()
#             with open(PROCESSING_LOG_PATH, 'w', newline='') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(log_header)
#                 writer.writerows(all_processing_log)
#             print(f"✅ Processing log CSV saved: {PROCESSING_LOG_PATH} ({len(all_processing_log)} rows)")
#             files_saved.append(PROCESSING_LOG_PATH)
        
#         # NEW: Save batch timing CSV (live + post batches)
#         if batch_timing_log:
#             batch_header = create_batch_timing_header()
#             with open(POST_PROCESSING_LOG_PATH, 'w', newline='') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(batch_header)
#                 writer.writerows(batch_timing_log)
#             print(f"✅ Batch timing CSV saved: {POST_PROCESSING_LOG_PATH} ({len(batch_timing_log)} batches)")
#             files_saved.append(POST_PROCESSING_LOG_PATH)
        
#         # Save merged OBJ if we have vertices
#         if all_obj_vertices:
#             with open(MERGED_OBJ_PATH, 'w') as f:
#                 f.write("# Merged SMPL mesh vertices from RTSP stream\n")
#                 f.write(f"# Total frames processed: {len(all_frame_data)}\n")
#                 f.write(f"# Processing completed: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
#                 for v_line in all_obj_vertices:
#                     f.write(v_line + "\n")
#             print(f"✅ Merged OBJ saved: {MERGED_OBJ_PATH} ({len(all_obj_vertices)} vertices)")
#             files_saved.append(MERGED_OBJ_PATH)
        
#         # Save processing summary with post-processing stats
#         summary_path = os.path.join(CSV_FILES_FOLDER, "processing_summary.txt")
#         with open(summary_path, 'w') as f:
#             f.write("RTSP Stream Processing Summary\n")
#             f.write("=" * 40 + "\n\n")
            
#             # Basic stats
#             f.write(f"Total frames captured: {captured_frame_count}\n")
#             f.write(f"Total frames selected for processing: {selected_frame_count}\n")
#             f.write(f"Total frames processed: {len(all_frame_data)}\n")
#             f.write(f"Processing rate target: {PROCESSING_FPS} FPS\n\n")
            
#             # NEW: total execution time
#             if total_execution_time_sec is not None:
#                 f.write(f"Total execution time (start→end): {total_execution_time_sec:.2f} seconds ({total_execution_time_sec/60.0:.2f} minutes)\n\n")
            
#             # Processing breakdown
#             if all_processing_log:
#                 live_processing = [row for row in all_processing_log if row[6] == "live"]
#                 post_processing = [row for row in all_processing_log if row[6] == "post"]
                
#                 f.write("Processing Breakdown:\n")
#                 f.write(f"  Live processing: {len(live_processing)} frames\n")
#                 f.write(f"  Post-processing: {len(post_processing)} frames\n")
                
#                 if len(live_processing) > 0:
#                     live_coverage = len(live_processing) / selected_frame_count * 100 if selected_frame_count > 0 else 0
#                     f.write(f"  Live processing coverage: {live_coverage:.1f}%\n")
                
#                 f.write("\n")
                
#                 # Detection stats
#                 yolo_detections = sum(1 for row in all_processing_log if row[3])
#                 smpl_detections = sum(1 for row in all_processing_log if row[4])
#                 total_processing_time = sum(row[2] for row in all_processing_log)
                
#                 f.write(f"Frames with YOLO detections: {yolo_detections} ({yolo_detections/len(all_processing_log)*100:.1f}%)\n")
#                 f.write(f"Frames with SMPL detections: {smpl_detections} ({smpl_detections/len(all_processing_log)*100:.1f}%)\n")
#                 f.write(f"Average processing time per frame: {total_processing_time/len(all_processing_log):.2f}s\n")
#                 f.write(f"Total processing time (sum of per-frame): {total_processing_time:.1f}s\n\n")
            
#             # NEW: Batch timing summary
#             if batch_timing_log:
#                 live_batches = [b for b in batch_timing_log if b[1] == "live"]
#                 post_batches = [b for b in batch_timing_log if b[1] == "post"]
#                 f.write("Batch Timing Summary:\n")
#                 f.write(f"  Live batches: {len(live_batches)}\n")
#                 f.write(f"  Post batches: {len(post_batches)}\n")
#                 avg_live = (sum(b[4] for b in live_batches) / len(live_batches)) if live_batches else 0.0
#                 avg_post = (sum(b[4] for b in post_batches) / len(post_batches)) if post_batches else 0.0
#                 f.write(f"  Avg live batch duration: {avg_live:.2f}s\n")
#                 f.write(f"  Avg post batch duration: {avg_post:.2f}s\n\n")
            
#             f.write("Folder Structure:\n")
#             f.write(f"- {RAW_FRAMES_FOLDER}: Original RTSP frames\n")
#             f.write(f"- {YOLO_ONLY_FOLDER}: YOLO keypoint visualizations\n")
#             f.write(f"- {COMBINED_OVERLAY_FOLDER}: SMPL + YOLO combined\n")
#             f.write(f"- {SMPL_RENDERED_FOLDER}: SMPL mesh renderings\n")
#             f.write(f"- {OBJ_FILES_FOLDER}: Individual and merged OBJ files\n")
#             f.write(f"- {CSV_FILES_FOLDER}: Data and log files\n")
#             f.write(f"- {VIDEO_OUTPUT_FOLDER}: Generated videos\n")
        
#         print(f"✅ Summary saved: {summary_path}")
#         files_saved.append(summary_path)
        
#     except Exception as e:
#         print(f"❌ Error saving final data: {e}")
    
#     return files_saved

# # -------------------------------
# # Thread 1: Continuous RTSP Frame Capture
# # -------------------------------
# def rtsp_capture_thread(rtsp_url):
#     """Thread 1: Continuously capture ALL frames from RTSP stream"""
#     global captured_frame_count
    
#     print(f"🎥 Thread 1: Starting continuous RTSP capture from: {rtsp_url}")
    
#     cap = cv2.VideoCapture(rtsp_url)
#     if not cap.isOpened():
#         print(f"❌ Error: Could not open RTSP stream: {rtsp_url}")
#         stop_threads.set()
#         return
    
#     # Set buffer size to reduce latency
#     cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
#     print("✅ Thread 1: RTSP capture started - capturing ALL frames continuously")
    
#     try:
#         while not stop_threads.is_set():
#             ret, frame = cap.read()
#             if not ret:
#                 print("⚠️  Thread 1: Failed to read frame from RTSP stream")
#                 time.sleep(0.1)
#                 continue
            
#             timestamp = time.time()
#             frame_info = {
#                 'frame_number': captured_frame_count,
#                 'frame': frame.copy(),
#                 'timestamp': timestamp
#             }
            
#             try:
#                 # Add frame to queue (non-blocking)
#                 raw_frame_queue.put(frame_info, timeout=0.01)
#                 captured_frame_count += 1
                
#                 # Print status every 1000 frames
#                 if captured_frame_count % 1000 == 0:
#                     print(f"🎬 Thread 1: Captured {captured_frame_count} total frames | Queue: {raw_frame_queue.qsize()}")
                    
#             except queue.Full:
#                 # If queue is full, drop the frame and continue
#                 # This ensures we never block the capture thread
#                 if captured_frame_count % 100 == 0:  # Print warning occasionally
#                     print(f"⚠️  Thread 1: Raw frame queue full, dropping frame {captured_frame_count}")
#                 captured_frame_count += 1
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 1: Error in capture thread: {e}")
#     finally:
#         cap.release()
#         print(f"🛑 Thread 1: RTSP capture stopped. Total frames captured: {captured_frame_count}")
        
#         # Signal end of capture
#         try:
#             raw_frame_queue.put(None, timeout=5.0)  # Sentinel value
#         except queue.Full:
#             print("⚠️  Thread 1: Could not send stop signal")

# # -------------------------------
# # Thread 2: Frame Selection and Batching (target FPS)
# # -------------------------------
# def frame_selection_thread():
#     """Thread 2: Select frames at PROCESSING_FPS and create batches of BATCH_SIZE frames"""
#     global selected_frame_count
    
#     print(f"📦 Thread 2: Starting frame selection and batching at {PROCESSING_FPS} FPS")
    
#     last_selection_time = 0
#     frame_buffer = []
#     batch_counter = 0
    
#     print("✅ Thread 2: Frame selection thread ready")
    
#     try:
#         while True:
#             try:
#                 # Get frame from raw capture queue
#                 frame_info = raw_frame_queue.get(timeout=2.0)
                
#                 # Check for sentinel value
#                 if frame_info is None:
#                     print("📝 Thread 2: Received stop signal from capture thread")
#                     break
                
#                 current_time = frame_info['timestamp']
                
#                 # Check if enough time has passed for target FPS
#                 if current_time - last_selection_time >= FRAME_SKIP_INTERVAL:
#                     # Save raw frame to disk
#                     raw_frame_path = os.path.join(RAW_FRAMES_FOLDER, f"frame_{frame_info['frame_number']:06d}.jpg")
#                     cv2.imwrite(raw_frame_path, frame_info['frame'])
                    
#                     # Add to batch buffer
#                     frame_buffer.append(frame_info)
#                     selected_frame_count += 1
#                     last_selection_time = current_time
                    
#                     # When we have BATCH_SIZE frames, send batch for processing
#                     if len(frame_buffer) == BATCH_SIZE:
#                         batch_counter += 1
#                         try:
#                             batch_queue.put(frame_buffer.copy(), timeout=0.1)
#                             print(f"📦 Thread 2: Sent batch {batch_counter} with frames {frame_buffer[0]['frame_number']}-{frame_buffer[-1]['frame_number']} | Selected: {selected_frame_count} | Queue: {batch_queue.qsize()}")
#                             frame_buffer.clear()
                            
#                         except queue.Full:
#                             print("⚠️  Thread 2: Batch queue full, dropping oldest batch")
#                             try:
#                                 batch_queue.get_nowait()  # Remove oldest
#                                 batch_queue.put(frame_buffer.copy(), timeout=0.1)  # Add newest
#                                 print("🔄 Thread 2: Replaced oldest batch with newest")
#                             except:
#                                 pass
#                             frame_buffer.clear()
                
#                 # Print selection status every 1000 captured frames
#                 if frame_info['frame_number'] % 1000 == 0:
#                     selection_rate = selected_frame_count / (frame_info['frame_number'] + 1) * 100
#                     print(f"📊 Thread 2: Selection rate: {selection_rate:.1f}% ({selected_frame_count}/{frame_info['frame_number'] + 1})")
                    
#             except queue.Empty:
#                 if stop_threads.is_set():
#                     print("🛑 Thread 2: Received stop signal")
#                     break
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 2: Critical error in selection thread: {e}")
#     finally:
#         # Send any remaining frames as final batch
#         if len(frame_buffer) > 0:
#             batch_counter += 1
#             try:
#                 batch_queue.put(frame_buffer.copy(), timeout=5.0)
#                 print(f"📦 Thread 2: Sent final batch {batch_counter} with {len(frame_buffer)} frames")
#             except queue.Full:
#                 print("⚠️  Thread 2: Could not send final batch")
        
#         # Signal end of batching
#         try:
#             batch_queue.put(None, timeout=5.0)  # Sentinel value
#         except queue.Full:
#             print("⚠️  Thread 2: Could not send stop signal to processing thread")
        
#         print(f"🛑 Thread 2: Frame selection stopped. Selected {selected_frame_count} frames in {batch_counter} batches")

# # -------------------------------
# # Thread 3: YOLO + SMPL Processing
# # -------------------------------
# def model_processing_thread():
#     """Thread 3: Process batches of frames with YOLO and SMPL models"""
#     global all_frame_data, all_processing_log, all_obj_vertices, processed_frame_count, batch_timing_log
    
#     print("🤖 Thread 3: Starting model processing thread...")
    
#     # Initialize models in this thread
#     if not init_models():
#         print("❌ Thread 3: Failed to initialize models")
#         processing_complete.set()
#         return
    
#     batch_counter = 0
    
#     print("✅ Thread 3: Model processing thread ready")
    
#     try:
#         while True:
#             try:
#                 # Get batch of frames
#                 batch_frames = batch_queue.get(timeout=5.0)
                
#                 # Check for sentinel value
#                 if batch_frames is None:
#                     print("📝 Thread 3: Received stop signal from selection thread")
#                     break
                
#                 batch_counter += 1
#                 batch_start_time = time.time()
#                 print(f"🔄 Thread 3: Processing batch {batch_counter} with {len(batch_frames)} frames...")
                
#                 batch_results = []
                
#                 for frame_info in batch_frames:
#                     frame_number = frame_info['frame_number']
#                     frame = frame_info['frame']
#                     timestamp = frame_info['timestamp']
                    
#                     # Save frame as temporary image for processing
#                     temp_img_path = os.path.join(RAW_FRAMES_FOLDER, f"temp_frame_{frame_number}.jpg")
#                     cv2.imwrite(temp_img_path, frame)
                    
#                     # Process the frame
#                     result = process_single_frame(temp_img_path, frame_number, timestamp, batch_counter, "live")
#                     batch_results.append(result)
#                     processed_frame_count += 1
                    
#                     # Clean up temporary file
#                     if os.path.exists(temp_img_path):
#                         os.remove(temp_img_path)
                
#                 # Send batch results
#                 results_queue.put(batch_results)
                
#                 batch_time = time.time() - batch_start_time
#                 avg_frame_time = batch_time / len(batch_frames)
#                 effective_fps = len(batch_frames) / batch_time if batch_time > 0 else 0.0
#                 print(f"✅ Thread 3: Batch {batch_counter} complete | {batch_time:.1f}s total | {avg_frame_time:.2f}s/frame | {effective_fps:.1f} FPS | Queue: {batch_queue.qsize()}")
                
#                 # NEW: record live batch timing
#                 batch_timing_log.append([
#                     str(batch_counter),
#                     "live",
#                     batch_start_time,
#                     batch_start_time + batch_time,
#                     batch_time,
#                     len(batch_frames),
#                     avg_frame_time,
#                     effective_fps
#                 ])
                
#                 # Check for stop signal periodically
#                 if stop_threads.is_set():
#                     print("🛑 Thread 3: Received stop signal during batch processing")
#                     break
                
#             except queue.Empty:
#                 if stop_threads.is_set():
#                     print("🛑 Thread 3: Received stop signal")
#                     break
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 3: Critical error in processing thread: {e}")
#     finally:
#         processing_complete.set()
#         print(f"🏁 Thread 3: Model processing thread stopped. Processed {processed_frame_count} frames in {batch_counter} batches")

# # -------------------------------
# # Main execution
# # -------------------------------
# def main():
#     global all_frame_data, all_processing_log, all_obj_vertices
#     global captured_frame_count, selected_frame_count, processed_frame_count
#     global pipeline_start_time
    
#     # --- START total execution timer ---
#     pipeline_start_time = time.time()
    
#     # RTSP credentials  
#     ip = "192.168.0.113"
#     username = "admin"
#     password = "admin@123"
    
#     # Construct RTSP URL
#     rtsp_url = f"rtsp://{username}:{password}@{ip}:554/cam/realmonitor?channel=1&subtype=0"
    
#     print("🚀 Starting Enhanced 3-Thread RTSP SMPL Processing System with Post-Processing")
#     print(f"📡 RTSP URL: {rtsp_url}")
#     print(f"⚙️  Processing rate: {PROCESSING_FPS} FPS (1 frame every {FRAME_SKIP_INTERVAL:.3f}s)")
#     print(f"📦 Batch size: {BATCH_SIZE} frames")
#     print(f"📁 Main output folder: {MAIN_OUTPUT_FOLDER}")
#     print(f"🎬 Video output: {VIDEO_FPS}fps, codec: {VIDEO_CODEC}")
#     print("\n🔧 Thread Architecture:")
#     print("   🧵 Thread 1: Continuous RTSP capture (ALL frames)")
#     print(f"   🧵 Thread 2: Frame selection at {PROCESSING_FPS} FPS + batching")
#     print("   🧵 Thread 3: YOLO + SMPL processing")
#     print("   🔄 Post-Processing: Handle any missed frames after capture")
#     print(f"\n📂 Folder structure:")
#     print(f"  📁 {RAW_FRAMES_FOLDER} - Selected frames at {PROCESSING_FPS} FPS")
#     print(f"  📁 {PROCESSED_IMAGES_FOLDER}")
#     print(f"     📁 {YOLO_ONLY_FOLDER} - YOLO keypoints only")
#     print(f"     📁 {COMBINED_OVERLAY_FOLDER} - SMPL + YOLO combined")
#     print(f"     📁 {SMPL_RENDERED_FOLDER} - SMPL mesh renderings")
#     print(f"  📁 {OBJ_FILES_FOLDER} - Individual and merged OBJ files")
#     print(f"  📁 {CSV_FILES_FOLDER} - Data and log CSV files")
#     print(f"  📁 {VIDEO_OUTPUT_FOLDER} - Combined overlay video")
#     print("\n💡 Key Improvements:")
#     print("   ✅ 100% processing coverage with post-processing fallback")
#     print("   ✅ Frame verification to ensure no missed frames") 
#     print("   ✅ Separate processing logs for live vs post-processing")
#     print("   ✅ Enhanced error handling and recovery")
#     print("\n⚡ All threads run in parallel for real-time processing")
#     print("🛑 Press Ctrl+C to stop recording gracefully\n")
    
#     # Create and start all three threads
#     capture_thread = threading.Thread(target=rtsp_capture_thread, args=(rtsp_url,), daemon=True)
#     selection_thread = threading.Thread(target=frame_selection_thread, daemon=True)
#     processing_thread = threading.Thread(target=model_processing_thread, daemon=True)
    
#     # Start threads in order
#     capture_thread.start()
#     time.sleep(1)  # Give capture thread time to start
#     selection_thread.start()
#     time.sleep(1)  # Give selection thread time to start
#     processing_thread.start()
    
#     processed_frames = 0
#     last_status_time = time.time()
    
#     try:
#         print("🎬 All threads started - Processing frames at 25 FPS")
#         print("📊 Live Status:")
#         print("   Captured | Selected | Processed | YOLO | SMPL | Queues")
#         print("   ---------|----------|-----------|------|------|-------")
        
#         # Monitor threads and handle results
#         while capture_thread.is_alive() or selection_thread.is_alive() or processing_thread.is_alive() or not results_queue.empty():
#             try:
#                 # Check for processing results
#                 results = results_queue.get(timeout=0.5)
                
#                 yolo_count = sum(1 for r in results if r['yolo_detected'])
#                 smpl_count = sum(1 for r in results if r['smpl_detected'])
#                 processed_frames += len(results)
                
#                 # Print status every batch
#                 raw_queue_size = raw_frame_queue.qsize()
#                 batch_queue_size = batch_queue.qsize()
                
#                 print(f"   {captured_frame_count:8d} | {selected_frame_count:8d} | {processed_frames:9d} | {yolo_count:4d} | {smpl_count:4d} | {raw_queue_size:2d}/{batch_queue_size:2d}")
                
#                 # Print detailed summary every 5 batches
#                 if processed_frames % (BATCH_SIZE * 5) == 0:
#                     current_time = time.time()
#                     time_elapsed = current_time - last_status_time
                    
#                     print(f"\n📈 Summary after {processed_frames} processed frames:")
#                     if captured_frame_count > 0:
#                         selection_rate = selected_frame_count / captured_frame_count * 100
#                         processing_rate = processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
#                         print(f"   🎯 Selection rate: {selection_rate:.1f}% ({selected_frame_count}/{captured_frame_count})")
#                         print(f"   🔄 Processing rate: {processing_rate:.1f}% ({processed_frames}/{selected_frame_count})")
                    
#                     threads_status = f"Capture={capture_thread.is_alive()}, Selection={selection_thread.is_alive()}, Processing={processing_thread.is_alive()}"
#                     print(f"   🧵 Thread status: {threads_status}")
#                     print(f"   📦 Queue sizes: Raw={raw_queue_size}, Batch={batch_queue_size}\n")
                    
#                     last_status_time = current_time
                        
#             except queue.Empty:
#                 # Show periodic status even when no new results
#                 if time.time() - last_status_time > 10.0:  # Every 10 seconds
#                     if capture_thread.is_alive() or selection_thread.is_alive() or processing_thread.is_alive():
#                         threads_alive = sum([capture_thread.is_alive(), selection_thread.is_alive(), processing_thread.is_alive()])
#                         print(f"⏳ Status: {threads_alive}/3 threads active | Queues: {raw_frame_queue.qsize()}/{batch_queue.qsize()}")
#                         last_status_time = time.time()
#                 continue
                
#     except KeyboardInterrupt:
#         pass  # Signal handler will take care of this
    
#     # Ensure graceful shutdown
#     if not stop_threads.is_set():
#         stop_threads.set()
    
#     print("\n\n🛑 Initiating graceful shutdown of all threads...")
    
#     # Wait for threads to finish in reverse order (processing -> selection -> capture)
#     print("⏳ Waiting for processing thread to finish...")
#     if processing_thread.is_alive():
#         processing_thread.join(timeout=60.0)
#         if processing_thread.is_alive():
#             print("⚠️  Processing thread didn't stop gracefully")
#         else:
#             print("✅ Processing thread stopped")
    
#     print("⏳ Waiting for selection thread to finish...")
#     if selection_thread.is_alive():
#         selection_thread.join(timeout=10.0)
#         if selection_thread.is_alive():
#             print("⚠️  Selection thread didn't stop gracefully")
#         else:
#             print("✅ Selection thread stopped")
    
#     print("⏳ Waiting for capture thread to finish...")
#     if capture_thread.is_alive():
#         capture_thread.join(timeout=10.0)
#         if capture_thread.is_alive():
#             print("⚠️  Capture thread didn't stop gracefully")
#         else:
#             print("✅ Capture thread stopped")
    
#     # Process any remaining results from live processing
#     print("📋 Collecting final results from live processing...")
#     remaining_results = 0
#     try:
#         while True:
#             results = results_queue.get_nowait()
#             for result in results:
#                 remaining_results += 1
#                 rtsp_url = "http://192.168.0.113/"
#     except queue.Empty:
#         pass
    
#     if remaining_results > 0:
#         print(f"📊 Processed {remaining_results} additional frames during shutdown")
    
#     # === POST-PROCESSING PHASE ===
#     print(f"\n🔄 === POST-PROCESSING PHASE ===")
#     print(f"📊 Live processing completed: {len(processed_frame_numbers)} frames processed")
    
#     # Run post-processing to handle any missed frames
#     post_processed_count = post_process_remaining_frames()
    
#     # Final verification
#     raw_frame_files = glob.glob(os.path.join(RAW_FRAMES_FOLDER, "frame_*.jpg"))
#     total_raw_frames = len(raw_frame_files)
#     total_processed_frames = len(all_frame_data)
    
#     print(f"\n📊 Final Processing Verification:")
#     print(f"   🎬 Total frames saved to disk: {total_raw_frames}")
#     print(f"   🔄 Total frames processed (live): {processed_frames}")
#     print(f"   🔄 Total frames processed (post): {post_processed_count}")
#     print(f"   ✅ Total frames in final dataset: {total_processed_frames}")
#     print(f"   📈 Processing coverage: {total_processed_frames}/{total_raw_frames} ({total_processed_frames/total_raw_frames*100 if total_raw_frames > 0 else 0:.1f}%)")
    
#     if total_processed_frames == total_raw_frames:
#         print("   🎉 100% processing coverage achieved!")
#     elif total_processed_frames > total_raw_frames * 0.95:
#         print("   ✅ Excellent processing coverage (>95%)")
#     else:
#         print("   ⚠️  Some frames may still be unprocessed")
    
#     # --- END total execution timer ---
#     total_execution_time_sec = time.time() - pipeline_start_time
#     print(f"\n⏱️  Total execution time (start→end): {total_execution_time_sec:.2f} seconds ({total_execution_time_sec/60.0:.2f} minutes)")
    
#     # Save all data to files (now passes total time for summary file)
#     saved_files = save_final_data(total_execution_time_sec=total_execution_time_sec)
    
#     # Create video from processed images
#     created_videos = create_videos_from_images()
    
#     # Final status
#     print(f"\n✅ All processing complete!")
#     print(f"📈 Final Statistics:")
#     print(f"   🎬 Total frames captured: {captured_frame_count}")
#     print(f"   📋 Total frames selected: {selected_frame_count}")
#     print(f"   🔄 Total frames processed (live): {processed_frames}")
#     print(f"   🔄 Total frames processed (post): {post_processed_count}")
#     print(f"   ✅ Total frames in dataset: {total_processed_frames}")
    
#     if captured_frame_count > 0:
#         selection_rate = selected_frame_count / captured_frame_count * 100
#         live_processing_rate = processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
#         final_processing_rate = total_processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
        
#         print(f"   📊 Selection efficiency: {selection_rate:.1f}%")
#         print(f"   📊 Live processing efficiency: {live_processing_rate:.1f}%")
#         print(f"   📊 Final processing efficiency: {final_processing_rate:.1f}%")
    
#     print(f"\n💾 Files saved: {len(saved_files)}")
#     for file_path in saved_files:
#         print(f"   📄 {file_path}")
    
#     print(f"\n🎬 Videos created: {len(created_videos)}")
#     for video_path in created_videos:
#         file_size = os.path.getsize(video_path) / (1024 * 1024) if os.path.exists(video_path) else 0
#         print(f"   🎥 {video_path} ({file_size:.1f}MB)")
    
#     print(f"\n📂 Final output summary:")
    
#     # Count files in each folder
#     try:
#         raw_count = len([f for f in os.listdir(RAW_FRAMES_FOLDER) if f.startswith('frame_')]) if os.path.exists(RAW_FRAMES_FOLDER) else 0
#         yolo_count = len(os.listdir(YOLO_ONLY_FOLDER)) if os.path.exists(YOLO_ONLY_FOLDER) else 0
#         combined_count = len(os.listdir(COMBINED_OVERLAY_FOLDER)) if os.path.exists(COMBINED_OVERLAY_FOLDER) else 0
#         smpl_count = len(os.listdir(SMPL_RENDERED_FOLDER)) if os.path.exists(SMPL_RENDERED_FOLDER) else 0
#         obj_count = len([f for f in os.listdir(OBJ_FILES_FOLDER) if f.endswith('.obj')]) if os.path.exists(OBJ_FILES_FOLDER) else 0
#         csv_count = len([f for f in os.listdir(CSV_FILES_FOLDER) if f.endswith('.csv')]) if os.path.exists(CSV_FILES_FOLDER) else 0
#         video_count = len([f for f in os.listdir(VIDEO_OUTPUT_FOLDER) if f.endswith('.mp4')]) if os.path.exists(VIDEO_OUTPUT_FOLDER) else 0
        
#         print(f"   📁 {RAW_FRAMES_FOLDER} - {raw_count} frames at {PROCESSING_FPS} FPS")
#         print(f"   📁 {YOLO_ONLY_FOLDER} - {yolo_count} YOLO visualizations") 
#         print(f"   📁 {COMBINED_OVERLAY_FOLDER} - {combined_count} combined overlays")
#         print(f"   📁 {SMPL_RENDERED_FOLDER} - {smpl_count} SMPL renderings")
#         print(f"   📁 {OBJ_FILES_FOLDER} - {obj_count} OBJ files")
#         print(f"   📁 {CSV_FILES_FOLDER} - {csv_count} CSV files")
#         print(f"   📁 {VIDEO_OUTPUT_FOLDER} - {video_count} video files")
        
#     except Exception as e:
#         print(f"   ⚠️  Error counting output files: {e}")
    
#     print(f"\n🎉 Enhanced processing complete with {final_processing_rate:.1f}% coverage!")
#     print("   ✅ Post-processing ensures no frames are missed")
#     print("   ✅ Comprehensive logging for both live and post-processing")
#     print("   ✅ Robust error handling and recovery")
#     print(f"   ⏱️  Total execution time: {total_execution_time_sec:.2f}s")
#     print(f"   📁 Check the folders above for your complete dataset and video.")
    
#     return total_processed_frames

# if __name__ == "__main__":
#     main()








################################################### Only 3D mesh and yolo keypoints ##########################################################

# import os
# import numpy as np
# import cv2
# from PIL import Image
# import csv
# import threading
# import queue
# import time
# import glob
# import re
# from collections import deque
# from ultralytics import YOLO
# from mesh_estimator import HumanMeshEstimator
# import signal
# import sys

# # -------------------------------
# # Configuration (same as before)
# # -------------------------------
# MAIN_OUTPUT_FOLDER = "./rtsp_output"
# RAW_FRAMES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "raw_frames")
# PROCESSED_IMAGES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "processed_images")
# OBJ_FILES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "obj_files")
# CSV_FILES_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "csv_files")
# VIDEO_OUTPUT_FOLDER = os.path.join(MAIN_OUTPUT_FOLDER, "videos")

# YOLO_ONLY_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "yolo_only")
# COMBINED_OVERLAY_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "combined_overlay")
# SMPL_RENDERED_FOLDER = os.path.join(PROCESSED_IMAGES_FOLDER, "smpl_rendered")

# folders_to_create = [
#     MAIN_OUTPUT_FOLDER, RAW_FRAMES_FOLDER, PROCESSED_IMAGES_FOLDER,
#     OBJ_FILES_FOLDER, CSV_FILES_FOLDER, YOLO_ONLY_FOLDER,
#     COMBINED_OVERLAY_FOLDER, SMPL_RENDERED_FOLDER, VIDEO_OUTPUT_FOLDER
# ]

# for folder in folders_to_create:
#     os.makedirs(folder, exist_ok=True)

# MERGED_OBJ_PATH = os.path.join(OBJ_FILES_FOLDER, "merged_smpl_mesh.obj")
# FRAME_DATA_CSV_PATH = os.path.join(CSV_FILES_FOLDER, "frame_data_complete.csv")
# PROCESSING_LOG_PATH = os.path.join(CSV_FILES_FOLDER, "processing_log.csv")
# POST_PROCESSING_LOG_PATH = os.path.join(CSV_FILES_FOLDER, "post_processing_log.csv")
# COMBINED_VIDEO_PATH = os.path.join(VIDEO_OUTPUT_FOLDER, "combined_overlay.mp4")

# BATCH_SIZE = 64
# FRAME_BUFFER_SIZE = 1000
# BATCH_BUFFER_SIZE = 20
# PROCESSING_FPS = 25
# FRAME_SKIP_INTERVAL = 1.0 / PROCESSING_FPS

# VIDEO_FPS = 25
# VIDEO_CODEC = 'mp4v'

# KEYPOINT_NAMES = [
#     'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
#     'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
#     'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
#     'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
# ]

# # -------------------------------
# # Mesh rendering config
# # -------------------------------
# # 'filled' for translucent surface, 'wire' for wireframe, 'points' for vertex dots (fallback)
# RENDER_MESH_MODE = 'filled'   # 'filled' | 'wire' | 'points'
# MESH_ALPHA = 0.40             # transparency when 'filled'
# MESH_THICKNESS = 1            # line thickness when 'wire'

# # Global variables
# raw_frame_queue = queue.Queue(maxsize=FRAME_BUFFER_SIZE)
# batch_queue = queue.Queue(maxsize=BATCH_BUFFER_SIZE)
# results_queue = queue.Queue()
# stop_threads = threading.Event()
# processing_complete = threading.Event()

# all_frame_data = []
# all_processing_log = []
# all_obj_vertices = []
# processed_frame_numbers = set()
# batch_timing_log = []

# captured_frame_count = 0
# selected_frame_count = 0
# processed_frame_count = 0
# pipeline_start_time = None

# estimator = None
# yolo_model = None
# SMPL_FACES = None  # populated at init_models()

# # Color palette for different persons (BGR for OpenCV)
# PERSON_COLORS = [
#     (255, 0, 0),    # Blue-ish? (Remember OpenCV is BGR)
#     (0, 255, 0),    # Green
#     (0, 0, 255),    # Red
#     (255, 255, 0),  # Cyan
#     (255, 0, 255),  # Magenta
#     (0, 255, 255),  # Yellow
#     (255, 128, 0),  # Orange (BGR)
#     (128, 0, 255),  # Purple (BGR)
# ]

# def signal_handler(signum, frame):
#     print(f"\n🛑 Received signal {signum} - Initiating graceful shutdown...")
#     stop_threads.set()

# signal.signal(signal.SIGINT, signal_handler)
# signal.signal(signal.SIGTERM, signal_handler)

# def _get_smpl_faces_from_estimator(est):
#     """
#     Try common attributes to get the SMPL topology (faces).
#     Returns np.ndarray [F,3] or None if not found.
#     """
#     import numpy as np
#     for attr_chain in [
#         ("faces",),
#         ("smpl", "faces"),
#         ("smpl_model", "faces"),
#         ("model", "smpl", "faces"),
#     ]:
#         obj = est
#         ok = True
#         for a in attr_chain:
#             if hasattr(obj, a):
#                 obj = getattr(obj, a)
#             else:
#                 ok = False
#                 break
#         if ok is True:
#             faces = np.array(obj)
#             if faces.ndim == 2 and faces.shape[1] == 3:
#                 return faces.astype(np.int32)
#     return None

# def init_models():
#     """Initialize models in processing thread"""
#     global estimator, yolo_model, SMPL_FACES
    
#     try:
#         estimator = HumanMeshEstimator()
#         estimator.model.eval()
#         device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
#         estimator.model.to(device)

#         # Get faces for mesh rendering (once)
#         SMPL_FACES = _get_smpl_faces_from_estimator(estimator)
#         if SMPL_FACES is None:
#             print("⚠️  Could not locate SMPL faces on estimator; mesh will render as points/wire fallback.")

#         yolo_model = YOLO('yolov8n-pose.pt')
#         print("Models initialized successfully")
#         return True
#     except Exception as e:
#         print(f"Error initializing models: {e}")
#         return False

# # -------------------------------
# # Multi-person utility functions
# # -------------------------------

# def project_vertices_perspective(vertices, cam_trans, cam_int):
#     """Project 3D vertices into 2D using perspective projection."""
#     verts_cam = vertices + cam_trans.reshape(1, 3)
#     verts_2d = verts_cam @ cam_int.T
#     verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]
#     return verts_2d

# def extract_all_yolo_keypoints(yolo_results):
#     """Extract keypoints for ALL detected persons from YOLO results"""
#     try:
#         all_persons_keypoints = []
#         if yolo_results and yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
#             for _, person_keypoints in enumerate(yolo_results[0].keypoints.data):
#                 keypoints = []
#                 for (x, y, conf) in person_keypoints:
#                     keypoints.extend([float(x), float(y), float(conf)])
#                 all_persons_keypoints.append(keypoints)
#         return all_persons_keypoints
#     except Exception as e:
#         print(f"Error extracting YOLO keypoints: {e}")
#         return []

# def get_person_bbox_from_keypoints(keypoints_flat):
#     """Get bounding box from keypoints for cropping"""
#     keypoints = np.array(keypoints_flat).reshape(17, 3)
#     valid_points = keypoints[keypoints[:, 2] > 0.5][:, :2]
#     if len(valid_points) == 0:
#         return None
#     x_min, y_min = valid_points.min(axis=0)
#     x_max, y_max = valid_points.max(axis=0)
#     # Add padding (20%)
#     padding_x = (x_max - x_min) * 0.2
#     padding_y = (y_max - y_min) * 0.2
#     x_min = max(0, x_min - padding_x)
#     y_min = max(0, y_min - padding_y)
#     x_max = x_max + padding_x
#     y_max = y_max + padding_y
#     return (int(x_min), int(y_min), int(x_max), int(y_max))

# def draw_skeleton_only(img_bgr, keypoints_flat, color=(255, 0, 0), person_id=None, line_thickness=2):
#     """Draw ONLY YOLO skeleton (no keypoint circles) with optional person ID label"""
#     img_with_skeleton = img_bgr.copy()

#     # COCO-17 skeleton edges
#     skeleton = [
#         [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
#         [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
#         [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
#         [2, 4], [3, 5], [4, 6], [5, 7]
#     ]
    
#     keypoints = np.array(keypoints_flat).reshape(17, 3)
#     for connection in skeleton:
#         kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1
#         if (kpt1_idx < len(keypoints) and kpt2_idx < len(keypoints)):
#             x1, y1, conf1 = keypoints[kpt1_idx]
#             x2, y2, conf2 = keypoints[kpt2_idx]
#             if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
#                 cv2.line(img_with_skeleton, (int(x1), int(y1)), (int(x2), int(y2)), color, line_thickness)
    
#     # Optional person ID label at the nose
#     if person_id is not None:
#         nose_x, nose_y, nose_conf = keypoints[0]
#         if nose_conf > 0.5:
#             label_pos = (int(nose_x) - 20, int(nose_y) - 30)
#             label_text = f"P{person_id}"
#             (text_width, text_height), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
#             cv2.rectangle(img_with_skeleton, 
#                           (label_pos[0] - 5, label_pos[1] - text_height - 5),
#                           (label_pos[0] + text_width + 5, label_pos[1] + 5),
#                           (0, 0, 0), -1)
#             cv2.putText(img_with_skeleton, label_text, label_pos, 
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
#     return img_with_skeleton

# def draw_smpl_mesh(img_bgr, projected_2d, faces, color=(255, 0, 0),
#                    mode='filled', alpha=0.40, thickness=1):
#     """
#     Render SMPL mesh on image.
#     - mode='filled': translucent triangles blended with alpha
#     - mode='wire'  : triangle wireframe
#     - mode='points': vertex dots (fallback)
#     """
#     import numpy as np

#     img_h, img_w = img_bgr.shape[:2]
#     pts = projected_2d.astype(np.int32)

#     # Clip (safety)
#     pts[:, 0] = np.clip(pts[:, 0], 0, img_w - 1)
#     pts[:, 1] = np.clip(pts[:, 1], 0, img_h - 1)

#     if mode == 'filled' and faces is not None:
#         overlay = img_bgr.copy()
#         for tri in faces:
#             tri_pts = pts[tri]
#             if tri_pts.shape == (3, 2):
#                 cv2.fillConvexPoly(overlay, tri_pts, color)
#         cv2.addWeighted(overlay, alpha, img_bgr, 1.0 - alpha, 0.0, img_bgr)
#         return img_bgr

#     if mode == 'wire' and faces is not None:
#         for tri in faces:
#             tri_pts = pts[tri]
#             if tri_pts.shape == (3, 2):
#                 cv2.polylines(img_bgr, [tri_pts], isClosed=True, color=color, thickness=thickness)
#         return img_bgr

#     # fallback: points mode
#     for x, y in pts:
#         cv2.circle(img_bgr, (int(x), int(y)), 1, color, -1)
#     return img_bgr

# def create_csv_header():
#     """Create CSV header with person_id, frame number, timestamp, YOLO keypoints, and SMPL vertices"""
#     header = ['frame_number', 'person_id', 'timestamp', 'label']
#     # Add YOLO keypoint headers
#     for kpt_name in KEYPOINT_NAMES:
#         header.extend([f'yolo_{kpt_name}_x', f'yolo_{kpt_name}_y', f'yolo_{kpt_name}_conf'])
#     # Add SMPL vertex headers
#     for vertex_idx in range(6890):
#         header.append(f'smpl_v{vertex_idx}')
#     return header

# def create_processing_log_header():
#     """Create header for processing log CSV with person count"""
#     return ['frame_number', 'timestamp', 'processing_time', 'num_persons_detected', 
#             'yolo_detected', 'smpl_detected', 'batch_id', 'processing_type', 'error_message']

# def create_batch_timing_header():
#     return ['batch_id', 'phase', 'start_time', 'end_time', 'duration_sec', 'num_frames', 'avg_sec_per_frame', 'effective_fps']

# def get_frame_number_from_filename(filename):
#     """Extract frame number from filename"""
#     match = re.search(r'frame_(\d+)', filename)
#     return int(match.group(1)) if match else None

# def get_timestamp_from_frame_number(frame_number):
#     """Generate timestamp for post-processing"""
#     return time.time() - (frame_number * FRAME_SKIP_INTERVAL)

# # -------------------------------
# # Multi-person processing function
# # -------------------------------

# def process_single_frame(frame_path, frame_number, timestamp, batch_id, processing_type="live"):
#     """Process a single frame with multiple persons through YOLO and SMPL pipeline"""
#     global processed_frame_numbers, all_frame_data, all_processing_log, all_obj_vertices
    
#     processing_start_time = time.time()
#     error_message = ""
#     yolo_detected = False
#     smpl_detected = False
#     num_persons_detected = 0
    
#     try:
#         # Load the frame (BGR)
#         frame_bgr = cv2.imread(frame_path)
#         if frame_bgr is None:
#             raise Exception(f"Could not load frame from {frame_path}")
        
#         # YOLO Keypoint Detection for ALL persons
#         yolo_results = yolo_model(frame_path)
#         all_persons_keypoints = extract_all_yolo_keypoints(yolo_results)
#         num_persons_detected = len(all_persons_keypoints)
#         yolo_detected = num_persons_detected > 0
        
#         # Initialize overlay images in BGR (draw in BGR, convert only at save)
#         combined_overlay_img = frame_bgr.copy()
#         yolo_only_img = frame_bgr.copy()
        
#         # Process each detected person
#         if num_persons_detected == 0:
#             # No persons detected - save empty row
#             frame_row = [frame_number, 0, timestamp, 0] + [0.0] * (17 * 3) + ["(0.000000,0.000000,0.000000)"] * 6890
#             all_frame_data.append(frame_row)
#         else:
#             for person_id, person_keypoints in enumerate(all_persons_keypoints):
#                 person_color = PERSON_COLORS[person_id % len(PERSON_COLORS)]
                
#                 # Initialize row data for this person
#                 frame_row = [frame_number, person_id, timestamp, 0]  # frame_number, person_id, timestamp, label
#                 frame_row.extend(person_keypoints)
                
#                 # Draw ONLY skeleton (no keypoint circles)
#                 yolo_only_img = draw_skeleton_only(yolo_only_img, person_keypoints, 
#                                                    color=person_color, person_id=person_id, line_thickness=2)
#                 combined_overlay_img = draw_skeleton_only(combined_overlay_img, person_keypoints, 
#                                                          color=person_color, person_id=person_id, line_thickness=2)
                
#                 # Human Mesh Estimation for this person
#                 bbox = get_person_bbox_from_keypoints(person_keypoints)
                
#                 if bbox is not None:
#                     # Crop frame to person's bounding box
#                     x1, y1, x2, y2 = bbox
#                     cropped_frame = frame_bgr[y1:y2, x1:x2]
                    
#                     # Save cropped frame temporarily
#                     temp_crop_path = frame_path.replace('.jpg', f'_person_{person_id}_crop.jpg')
#                     cv2.imwrite(temp_crop_path, cropped_frame)
                    
#                     # Run SMPL estimation on cropped frame
#                     result = estimator.run_single_image(temp_crop_path)
                    
#                     # Clean up temporary file
#                     if os.path.exists(temp_crop_path):
#                         os.remove(temp_crop_path)
                    
#                     if result is None:
#                         smpl_vertices_tuples = ["(0.000000,0.000000,0.000000)"] * 6890
#                     else:
#                         smpl_detected = True
                        
#                         # Get SMPL mesh data
#                         full_mesh = result['vertices'][0].cpu().numpy()   # [6890, 3]
#                         cam_trans = result['cam_trans'][0].cpu().numpy()  # [3]
#                         cam_int = result['cam_int']                        # [3,3]
                        
#                         # Flatten SMPL vertices as tuples for CSV
#                         smpl_vertices_tuples = []
#                         for vertex in full_mesh:
#                             smpl_vertices_tuples.append(f"({vertex[0]:.6f},{vertex[1]:.6f},{vertex[2]:.6f})")
                        
#                         # Save individual person OBJ
#                         obj_path = os.path.join(OBJ_FILES_FOLDER, 
#                                                f"frame_{frame_number:06d}_person_{person_id}_smpl_mesh.obj")
#                         with open(obj_path, "w") as f:
#                             f.write(f"# SMPL mesh for frame {frame_number}, person {person_id}\n")
#                             f.write(f"# Timestamp: {timestamp}\n")
#                             f.write(f"# Batch: {batch_id}\n")
#                             f.write(f"# Processing type: {processing_type}\n\n")
#                             for v in full_mesh:
#                                 f.write(f"v {v[0]} {v[1]} {v[2]}\n")
                        
#                         # Project SMPL vertices to 2D on combined overlay
#                         projected_2d = project_vertices_perspective(full_mesh, cam_trans, cam_int)
#                         # Shift to original frame coordinates
#                         projected_2d[:, 0] += x1
#                         projected_2d[:, 1] += y1
                        
#                         # Draw SMPL mesh overlay (filled/wire/points) on combined overlay image
#                         combined_overlay_img = draw_smpl_mesh(
#                             combined_overlay_img, projected_2d, SMPL_FACES,
#                             color=person_color, mode=RENDER_MESH_MODE, alpha=MESH_ALPHA, thickness=MESH_THICKNESS
#                         )
                        
#                         # Collect for merged OBJ
#                         for i, v in enumerate(full_mesh):
#                             all_obj_vertices.append(
#                                 f"v {v[0]} {v[1]} {v[2]} # frame_{frame_number}_person_{person_id}_vertex_{i}_batch_{batch_id}_{processing_type}"
#                             )
#                 else:
#                     smpl_vertices_tuples = ["(0.000000,0.000000,0.000000)"] * 6890
                
#                 # Add SMPL vertices to frame row
#                 frame_row.extend(smpl_vertices_tuples)
#                 all_frame_data.append(frame_row)
        
#         # Save visualizations (convert BGR->RGB for PIL)
#         if yolo_detected:
#             yolo_bgr = yolo_only_img
#             yolo_rgb = cv2.cvtColor(yolo_bgr, cv2.COLOR_BGR2RGB)
#             yolo_path = os.path.join(YOLO_ONLY_FOLDER, f"frame_{frame_number:06d}_yolo_only.png")
#             Image.fromarray(yolo_rgb).save(yolo_path)
        
#         overlay_bgr = combined_overlay_img
#         overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
#         overlay_path = os.path.join(COMBINED_OVERLAY_FOLDER, f"frame_{frame_number:06d}_combined_overlay.png")
#         Image.fromarray(overlay_rgb).save(overlay_path)
        
#         processed_frame_numbers.add(frame_number)
#         processing_success = True
        
#     except Exception as e:
#         error_message = str(e)
#         print(f"❌ Error processing frame {frame_number}: {e}")
#         # Add empty row
#         frame_row = [frame_number, 0, timestamp, 0] + [0.0] * (17 * 3) + ["(0.000000,0.000000,0.000000)"] * 6890
#         all_frame_data.append(frame_row)
#         processed_frame_numbers.add(frame_number)
#         processing_success = False
    
#     # Calculate processing time
#     processing_time = time.time() - processing_start_time
    
#     # Add to processing log
#     log_row = [frame_number, timestamp, processing_time, num_persons_detected, 
#                yolo_detected, smpl_detected, batch_id, processing_type, error_message]
#     all_processing_log.append(log_row)
    
#     return {
#         'frame_number': frame_number,
#         'timestamp': timestamp,
#         'processing_time': processing_time,
#         'num_persons': num_persons_detected,
#         'yolo_detected': yolo_detected,
#         'smpl_detected': smpl_detected,
#         'processed': processing_success
#     }

# def post_process_remaining_frames():
#     """Post-process any frames that weren't processed during live capture"""
#     print("\n🔄 Starting post-processing of remaining frames...")
    
#     if not os.path.exists(RAW_FRAMES_FOLDER):
#         print("⚠️  No raw frames folder found, skipping post-processing")
#         return 0
    
#     # Get all raw frame files
#     frame_files = glob.glob(os.path.join(RAW_FRAMES_FOLDER, "frame_*.jpg"))
#     if not frame_files:
#         print("⚠️  No raw frame files found, skipping post-processing")
#         return 0
    
#     # Sort frame files by frame number
#     frame_files.sort(key=lambda x: get_frame_number_from_filename(os.path.basename(x)) or 0)
    
#     # Find frames that haven't been processed
#     unprocessed_frames = []
#     for frame_file in frame_files:
#         frame_number = get_frame_number_from_filename(os.path.basename(frame_file))
#         if frame_number is not None and frame_number not in processed_frame_numbers:
#             unprocessed_frames.append((frame_file, frame_number))
    
#     if not unprocessed_frames:
#         print("✅ All frames have been processed during live capture")
#         return 0
    
#     print(f"📋 Found {len(unprocessed_frames)} unprocessed frames out of {len(frame_files)} total frames")
#     print(f"🔧 Processing coverage during live capture: {len(processed_frame_numbers)}/{len(frame_files)} ({len(processed_frame_numbers)/len(frame_files)*100:.1f}%)")
    
#     # Initialize models if not already done
#     global estimator, yolo_model, batch_timing_log
#     if estimator is None or yolo_model is None:
#         print("🤖 Initializing models for post-processing...")
#         if not init_models():
#             print("❌ Failed to initialize models for post-processing")
#             return 0
    
#     # Process remaining frames
#     processed_count = 0
#     batch_size = 32  # Smaller batch size for post-processing
    
#     print(f"🚀 Processing {len(unprocessed_frames)} remaining frames in batches of {batch_size}")
    
#     for i in range(0, len(unprocessed_frames), batch_size):
#         batch = unprocessed_frames[i:i+batch_size]
#         batch_id = f"post_{i//batch_size + 1}"
        
#         batch_start_time = time.time()
#         print(f"📦 Post-processing batch {batch_id}: frames {batch[0][1]} to {batch[-1][1]} ({len(batch)} frames)")
        
#         batch_results = []
#         for frame_file, frame_number in batch:
#             timestamp = get_timestamp_from_frame_number(frame_number)
#             result = process_single_frame(frame_file, frame_number, timestamp, batch_id, "post")
#             batch_results.append(result)
#             processed_count += 1
            
#             # Show progress every 10 frames
#             if processed_count % 10 == 0:
#                 progress = processed_count / len(unprocessed_frames) * 100
#                 print(f"   📊 Post-processing progress: {processed_count}/{len(unprocessed_frames)} ({progress:.1f}%)")
        
#         batch_time = time.time() - batch_start_time
#         avg_frame_time = batch_time / len(batch)
#         effective_fps = len(batch) / batch_time if batch_time > 0 else 0.0
#         print(f"✅ Batch {batch_id} complete: {batch_time:.1f}s total, {avg_frame_time:.2f}s/frame")
        
#         # Log this post batch timing
#         batch_timing_log.append([
#             str(batch_id),
#             "post",
#             batch_start_time,
#             batch_start_time + batch_time,
#             batch_time,
#             len(batch),
#             avg_frame_time,
#             effective_fps
#         ])
    
#     print(f"🏁 Post-processing complete! Processed {processed_count} additional frames")
#     return processed_count

# def create_videos_from_images():
#     """Create video only from combined overlay images"""
#     print("🎬 Creating video from combined overlay images...")
    
#     video_config = {
#         'name': 'Combined Overlay',
#         'folder': COMBINED_OVERLAY_FOLDER,
#         'output': COMBINED_VIDEO_PATH,
#         'pattern': 'frame_*_combined_overlay.png',
#         'sort_key': lambda x: int(x.split('_')[1])
#     }
    
#     created_videos = []
    
#     try:
#         # Get all combined overlay image files
#         if not os.path.exists(video_config['folder']):
#             print(f"⚠️  Folder {video_config['folder']} does not exist, no video will be created")
#             return created_videos
            
#         image_files = []
#         for file in os.listdir(video_config['folder']):
#             if '_combined_overlay.png' in file:
#                 image_files.append(file)
        
#         if not image_files:
#             print(f"⚠️  No combined overlay images found, no video will be created")
#             return created_videos
        
#         # Sort files by frame number
#         image_files.sort(key=video_config['sort_key'])
        
#         print(f"📹 Creating combined overlay video with {len(image_files)} frames...")
        
#         # Read first image to get dimensions
#         first_img_path = os.path.join(video_config['folder'], image_files[0])
#         first_img = cv2.imread(first_img_path)
#         if first_img is None:
#             print(f"❌ Could not read first image {first_img_path}, no video created")
#             return created_videos
            
#         height, width, _ = first_img.shape
        
#         # Create video writer
#         fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
#         out = cv2.VideoWriter(video_config['output'], fourcc, VIDEO_FPS, (width, height))
        
#         if not out.isOpened():
#             print(f"❌ Could not create video writer for combined overlay video")
#             return created_videos
        
#         # Write frames to video
#         frames_written = 0
#         for img_file in image_files:
#             img_path = os.path.join(video_config['folder'], img_file)
#             img = cv2.imread(img_path)
            
#             if img is not None:
#                 # Resize if necessary
#                 if img.shape[:2] != (height, width):
#                     img = cv2.resize(img, (width, height))
#                 out.write(img)
#                 frames_written += 1
#             else:
#                 print(f"⚠️  Could not read image {img_path}")
        
#         out.release()
        
#         if frames_written > 0:
#             file_size = os.path.getsize(video_config['output']) / (1024 * 1024)  # MB
#             print(f"✅ Combined overlay video created: {video_config['output']}")
#             print(f"   📊 {frames_written} frames, {width}x{height}, {VIDEO_FPS}fps, {file_size:.1f}MB")
#             created_videos.append(video_config['output'])
#         else:
#             print(f"❌ No frames written for combined overlay video")
#             if os.path.exists(video_config['output']):
#                 os.remove(video_config['output'])
                
#     except Exception as e:
#         print(f"❌ Error creating combined overlay video: {e}")
    
#     return created_videos

# def save_final_data(total_execution_time_sec=None):
#     """Save all collected data to files"""
#     global all_frame_data, all_processing_log, all_obj_vertices, batch_timing_log
    
#     print("💾 Saving final data files...")
#     files_saved = []
    
#     try:
#         # Sort all data by frame number before saving
#         all_frame_data.sort(key=lambda x: x[0])  # Sort by frame_number (first column)
#         all_processing_log.sort(key=lambda x: x[0])  # Sort by frame_number (first column)
        
#         # Save main CSV if we have data
#         if all_frame_data:
#             csv_header = create_csv_header()
#             with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(csv_header)
#                 writer.writerows(all_frame_data)
#             print(f"✅ Frame data CSV saved: {FRAME_DATA_CSV_PATH} ({len(all_frame_data)} rows)")
#             files_saved.append(FRAME_DATA_CSV_PATH)
        
#         # Save processing log CSV if we have data
#         if all_processing_log:
#             log_header = create_processing_log_header()
#             with open(PROCESSING_LOG_PATH, 'w', newline='') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(log_header)
#                 writer.writerows(all_processing_log)
#             print(f"✅ Processing log CSV saved: {PROCESSING_LOG_PATH} ({len(all_processing_log)} rows)")
#             files_saved.append(PROCESSING_LOG_PATH)
        
#         # Save batch timing CSV (live + post batches)
#         if batch_timing_log:
#             batch_header = create_batch_timing_header()
#             with open(POST_PROCESSING_LOG_PATH, 'w', newline='') as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(batch_header)
#                 writer.writerows(batch_timing_log)
#             print(f"✅ Batch timing CSV saved: {POST_PROCESSING_LOG_PATH} ({len(batch_timing_log)} batches)")
#             files_saved.append(POST_PROCESSING_LOG_PATH)
        
#         # Save merged OBJ if we have vertices
#         if all_obj_vertices:
#             with open(MERGED_OBJ_PATH, 'w') as f:
#                 f.write("# Merged SMPL mesh vertices from RTSP stream\n")
#                 f.write(f"# Total frames processed: {len(all_frame_data)}\n")
#                 f.write(f"# Processing completed: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
#                 for v_line in all_obj_vertices:
#                     f.write(v_line + "\n")
#             print(f"✅ Merged OBJ saved: {MERGED_OBJ_PATH} ({len(all_obj_vertices)} vertices)")
#             files_saved.append(MERGED_OBJ_PATH)
        
#         # Save processing summary with post-processing stats
#         summary_path = os.path.join(CSV_FILES_FOLDER, "processing_summary.txt")
#         with open(summary_path, 'w') as f:
#             f.write("RTSP Stream Processing Summary\n")
#             f.write("=" * 40 + "\n\n")
            
#             # Basic stats
#             f.write(f"Total frames captured: {captured_frame_count}\n")
#             f.write(f"Total frames selected for processing: {selected_frame_count}\n")
#             f.write(f"Total frames processed: {len(all_frame_data)}\n")
#             f.write(f"Processing rate target: {PROCESSING_FPS} FPS\n\n")
            
#             # Total execution time
#             if total_execution_time_sec is not None:
#                 f.write(f"Total execution time (start→end): {total_execution_time_sec:.2f} seconds ({total_execution_time_sec/60.0:.2f} minutes)\n\n")
            
#             # Processing breakdown
#             if all_processing_log:
#                 live_processing = [row for row in all_processing_log if row[7] == "live"]
#                 post_processing = [row for row in all_processing_log if row[7] == "post"]
                
#                 f.write("Processing Breakdown:\n")
#                 f.write(f"  Live processing: {len(live_processing)} frames\n")
#                 f.write(f"  Post-processing: {len(post_processing)} frames\n")
                
#                 if len(live_processing) > 0:
#                     live_coverage = len(live_processing) / selected_frame_count * 100 if selected_frame_count > 0 else 0
#                     f.write(f"  Live processing coverage: {live_coverage:.1f}%\n")
                
#                 f.write("\n")
                
#                 # Detection stats
#                 yolo_detections = sum(1 for row in all_processing_log if row[4])
#                 smpl_detections = sum(1 for row in all_processing_log if row[5])
#                 total_processing_time = sum(row[2] for row in all_processing_log)
                
#                 f.write(f"Frames with YOLO detections: {yolo_detections} ({yolo_detections/len(all_processing_log)*100:.1f}%)\n")
#                 f.write(f"Frames with SMPL detections: {smpl_detections} ({smpl_detections/len(all_processing_log)*100:.1f}%)\n")
#                 f.write(f"Average processing time per frame: {total_processing_time/len(all_processing_log):.2f}s\n")
#                 f.write(f"Total processing time (sum of per-frame): {total_processing_time:.1f}s\n\n")
            
#             # Batch timing summary
#             if batch_timing_log:
#                 live_batches = [b for b in batch_timing_log if b[1] == "live"]
#                 post_batches = [b for b in batch_timing_log if b[1] == "post"]
#                 f.write("Batch Timing Summary:\n")
#                 f.write(f"  Live batches: {len(live_batches)}\n")
#                 f.write(f"  Post batches: {len(post_batches)}\n")
#                 avg_live = (sum(b[4] for b in live_batches) / len(live_batches)) if live_batches else 0.0
#                 avg_post = (sum(b[4] for b in post_batches) / len(post_batches)) if post_batches else 0.0
#                 f.write(f"  Avg live batch duration: {avg_live:.2f}s\n")
#                 f.write(f"  Avg post batch duration: {avg_post:.2f}s\n\n")
            
#             f.write("Folder Structure:\n")
#             f.write(f"- {RAW_FRAMES_FOLDER}: Original RTSP frames\n")
#             f.write(f"- {YOLO_ONLY_FOLDER}: YOLO skeleton visualizations\n")
#             f.write(f"- {COMBINED_OVERLAY_FOLDER}: SMPL mesh + YOLO skeleton combined\n")
#             f.write(f"- {SMPL_RENDERED_FOLDER}: SMPL mesh renderings\n")
#             f.write(f"- {OBJ_FILES_FOLDER}: Individual and merged OBJ files\n")
#             f.write(f"- {CSV_FILES_FOLDER}: Data and log files\n")
#             f.write(f"- {VIDEO_OUTPUT_FOLDER}: Generated videos\n")
        
#         print(f"✅ Summary saved: {summary_path}")
#         files_saved.append(summary_path)
        
#     except Exception as e:
#         print(f"❌ Error saving final data: {e}")
    
#     return files_saved

# # -------------------------------
# # Thread 1: Continuous RTSP Frame Capture
# # -------------------------------
# def rtsp_capture_thread(rtsp_url):
#     """Thread 1: Continuously capture ALL frames from RTSP stream"""
#     global captured_frame_count
    
#     print(f"🎥 Thread 1: Starting continuous RTSP capture from: {rtsp_url}")
    
#     cap = cv2.VideoCapture(rtsp_url)
#     if not cap.isOpened():
#         print(f"❌ Error: Could not open RTSP stream: {rtsp_url}")
#         stop_threads.set()
#         return
    
#     # Set buffer size to reduce latency
#     cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
#     print("✅ Thread 1: RTSP capture started - capturing ALL frames continuously")
    
#     try:
#         while not stop_threads.is_set():
#             ret, frame = cap.read()
#             if not ret:
#                 print("⚠️  Thread 1: Failed to read frame from RTSP stream")
#                 time.sleep(0.1)
#                 continue
            
#             timestamp = time.time()
#             frame_info = {
#                 'frame_number': captured_frame_count,
#                 'frame': frame.copy(),  # BGR
#                 'timestamp': timestamp
#             }
            
#             try:
#                 # Add frame to queue (non-blocking)
#                 raw_frame_queue.put(frame_info, timeout=0.01)
#                 captured_frame_count += 1
                
#                 # Print status every 1000 frames
#                 if captured_frame_count % 1000 == 0:
#                     print(f"🎬 Thread 1: Captured {captured_frame_count} total frames | Queue: {raw_frame_queue.qsize()}")
                    
#             except queue.Full:
#                 # If queue is full, drop the frame and continue
#                 if captured_frame_count % 100 == 0:
#                     print(f"⚠️  Thread 1: Raw frame queue full, dropping frame {captured_frame_count}")
#                 captured_frame_count += 1
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 1: Error in capture thread: {e}")
#     finally:
#         cap.release()
#         print(f"🛑 Thread 1: RTSP capture stopped. Total frames captured: {captured_frame_count}")
        
#         # Signal end of capture
#         try:
#             raw_frame_queue.put(None, timeout=5.0)
#         except queue.Full:
#             print("⚠️  Thread 1: Could not send stop signal")

# # -------------------------------
# # Thread 2: Frame Selection and Batching (target FPS)
# # -------------------------------
# def frame_selection_thread():
#     """Thread 2: Select frames at PROCESSING_FPS and create batches of BATCH_SIZE frames"""
#     global selected_frame_count
    
#     print(f"📦 Thread 2: Starting frame selection and batching at {PROCESSING_FPS} FPS")
    
#     last_selection_time = 0
#     frame_buffer = []
#     batch_counter = 0
    
#     print("✅ Thread 2: Frame selection thread ready")
    
#     try:
#         while True:
#             try:
#                 # Get frame from raw capture queue
#                 frame_info = raw_frame_queue.get(timeout=2.0)
                
#                 # Check for sentinel value
#                 if frame_info is None:
#                     print("📝 Thread 2: Received stop signal from capture thread")
#                     break
                
#                 current_time = frame_info['timestamp']
                
#                 # Check if enough time has passed for target FPS
#                 if current_time - last_selection_time >= FRAME_SKIP_INTERVAL:
#                     # Save raw frame to disk
#                     raw_frame_path = os.path.join(RAW_FRAMES_FOLDER, f"frame_{frame_info['frame_number']:06d}.jpg")
#                     cv2.imwrite(raw_frame_path, frame_info['frame'])
                    
#                     # Add to batch buffer
#                     frame_buffer.append(frame_info)
#                     selected_frame_count += 1
#                     last_selection_time = current_time
                    
#                     # When we have BATCH_SIZE frames, send batch for processing
#                     if len(frame_buffer) == BATCH_SIZE:
#                         batch_counter += 1
#                         try:
#                             batch_queue.put(frame_buffer.copy(), timeout=0.1)
#                             print(f"📦 Thread 2: Sent batch {batch_counter} with frames {frame_buffer[0]['frame_number']}-{frame_buffer[-1]['frame_number']} | Selected: {selected_frame_count} | Queue: {batch_queue.qsize()}")
#                             frame_buffer.clear()
                            
#                         except queue.Full:
#                             print("⚠️  Thread 2: Batch queue full, dropping oldest batch")
#                             try:
#                                 batch_queue.get_nowait()
#                                 batch_queue.put(frame_buffer.copy(), timeout=0.1)
#                                 print("🔄 Thread 2: Replaced oldest batch with newest")
#                             except:
#                                 pass
#                             frame_buffer.clear()
                
#                 # Print selection status every 1000 captured frames
#                 if frame_info['frame_number'] % 1000 == 0:
#                     selection_rate = selected_frame_count / (frame_info['frame_number'] + 1) * 100
#                     print(f"📊 Thread 2: Selection rate: {selection_rate:.1f}% ({selected_frame_count}/{frame_info['frame_number'] + 1})")
                    
#             except queue.Empty:
#                 if stop_threads.is_set():
#                     print("🛑 Thread 2: Received stop signal")
#                     break
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 2: Critical error in selection thread: {e}")
#     finally:
#         # Send any remaining frames as final batch
#         if len(frame_buffer) > 0:
#             batch_counter += 1
#             try:
#                 batch_queue.put(frame_buffer.copy(), timeout=5.0)
#                 print(f"📦 Thread 2: Sent final batch {batch_counter} with {len(frame_buffer)} frames")
#             except queue.Full:
#                 print("⚠️  Thread 2: Could not send final batch")
        
#         # Signal end of batching
#         try:
#             batch_queue.put(None, timeout=5.0)
#         except queue.Full:
#             print("⚠️  Thread 2: Could not send stop signal to processing thread")
        
#         print(f"🛑 Thread 2: Frame selection stopped. Selected {selected_frame_count} frames in {batch_counter} batches")

# # -------------------------------
# # Thread 3: YOLO + SMPL Processing
# # -------------------------------
# def model_processing_thread():
#     """Thread 3: Process batches of frames with YOLO and SMPL models"""
#     global all_frame_data, all_processing_log, all_obj_vertices, processed_frame_count, batch_timing_log
    
#     print("🤖 Thread 3: Starting model processing thread...")
    
#     # Initialize models in this thread
#     if not init_models():
#         print("❌ Thread 3: Failed to initialize models")
#         processing_complete.set()
#         return
    
#     batch_counter = 0
    
#     print("✅ Thread 3: Model processing thread ready")
    
#     try:
#         while True:
#             try:
#                 # Get batch of frames
#                 batch_frames = batch_queue.get(timeout=5.0)
                
#                 # Check for sentinel value
#                 if batch_frames is None:
#                     print("📝 Thread 3: Received stop signal from selection thread")
#                     break
                
#                 batch_counter += 1
#                 batch_start_time = time.time()
#                 print(f"🔄 Thread 3: Processing batch {batch_counter} with {len(batch_frames)} frames...")
                
#                 batch_results = []
                
#                 for frame_info in batch_frames:
#                     frame_number = frame_info['frame_number']
#                     frame = frame_info['frame']  # BGR
#                     timestamp = frame_info['timestamp']
                    
#                     # Save frame as temporary image for processing
#                     temp_img_path = os.path.join(RAW_FRAMES_FOLDER, f"temp_frame_{frame_number}.jpg")
#                     cv2.imwrite(temp_img_path, frame)
                    
#                     # Process the frame
#                     result = process_single_frame(temp_img_path, frame_number, timestamp, batch_counter, "live")
#                     batch_results.append(result)
#                     processed_frame_count += 1
                    
#                     # Clean up temporary file
#                     if os.path.exists(temp_img_path):
#                         os.remove(temp_img_path)
                
#                 # Send batch results
#                 results_queue.put(batch_results)
                
#                 batch_time = time.time() - batch_start_time
#                 avg_frame_time = batch_time / len(batch_frames)
#                 effective_fps = len(batch_frames) / batch_time if batch_time > 0 else 0.0
#                 print(f"✅ Thread 3: Batch {batch_counter} complete | {batch_time:.1f}s total | {avg_frame_time:.2f}s/frame | {effective_fps:.1f} FPS | Queue: {batch_queue.qsize()}")
                
#                 # Record live batch timing
#                 batch_timing_log.append([
#                     str(batch_counter),
#                     "live",
#                     batch_start_time,
#                     batch_start_time + batch_time,
#                     batch_time,
#                     len(batch_frames),
#                     avg_frame_time,
#                     effective_fps
#                 ])
                
#                 # Check for stop signal periodically
#                 if stop_threads.is_set():
#                     print("🛑 Thread 3: Received stop signal during batch processing")
#                     break
                
#             except queue.Empty:
#                 if stop_threads.is_set():
#                     print("🛑 Thread 3: Received stop signal")
#                     break
#                 continue
                
#     except Exception as e:
#         print(f"❌ Thread 3: Critical error in processing thread: {e}")
#     finally:
#         processing_complete.set()
#         print(f"🏁 Thread 3: Model processing thread stopped. Processed {processed_frame_count} frames in {batch_counter} batches")

# # -------------------------------
# # Main execution
# # -------------------------------
# def main():
#     global all_frame_data, all_processing_log, all_obj_vertices
#     global captured_frame_count, selected_frame_count, processed_frame_count
#     global pipeline_start_time
    
#     # Start total execution timer
#     pipeline_start_time = time.time()
    
#     # RTSP credentials  
#     ip = "192.168.0.113"
#     username = "admin"
#     password = "admin@123"
    
#     # Construct RTSP URL
#     rtsp_url = f"rtsp://{username}:{password}@{ip}:554/cam/realmonitor?channel=1&subtype=0"
    
#     print("🚀 Starting Enhanced 3-Thread RTSP SMPL Processing System")
#     print("   ✨ Visualization: YOLO Skeleton + SMPL Mesh (No Keypoint Circles)")
#     print(f"📡 RTSP URL: {rtsp_url}")
#     print(f"⚙️  Processing rate: {PROCESSING_FPS} FPS (1 frame every {FRAME_SKIP_INTERVAL:.3f}s)")
#     print(f"📦 Batch size: {BATCH_SIZE} frames")
#     print(f"📁 Main output folder: {MAIN_OUTPUT_FOLDER}")
#     print(f"🎬 Video output: {VIDEO_FPS}fps, codec: {VIDEO_CODEC}")
#     print("\n🔧 Thread Architecture:")
#     print("   🧵 Thread 1: Continuous RTSP capture (ALL frames)")
#     print(f"   🧵 Thread 2: Frame selection at {PROCESSING_FPS} FPS + batching")
#     print("   🧵 Thread 3: YOLO + SMPL processing")
#     print("   🔄 Post-Processing: Handle any missed frames after capture")
#     print(f"\n📂 Folder structure:")
#     print(f"  📁 {RAW_FRAMES_FOLDER} - Selected frames at {PROCESSING_FPS} FPS")
#     print(f"  📁 {PROCESSED_IMAGES_FOLDER}")
#     print(f"     📁 {YOLO_ONLY_FOLDER} - YOLO skeleton only")
#     print(f"     📁 {COMBINED_OVERLAY_FOLDER} - SMPL mesh + YOLO skeleton")
#     print(f"     📁 {SMPL_RENDERED_FOLDER} - SMPL mesh renderings")
#     print(f"  📁 {OBJ_FILES_FOLDER} - Individual and merged OBJ files")
#     print(f"  📁 {CSV_FILES_FOLDER} - Data and log CSV files")
#     print(f"  📁 {VIDEO_OUTPUT_FOLDER} - Combined overlay video")
#     print("\n💡 Key Features:")
#     print("   ✅ Clean visualization: Skeleton lines + mesh (filled/wire)")
#     print("   ✅ No keypoint circles for cleaner appearance")
#     print("   ✅ Multi-person support with color coding")
#     print("   ✅ 100% processing coverage with post-processing")
#     print("\n⚡ All threads run in parallel for real-time processing")
#     print("🛑 Press Ctrl+C to stop recording gracefully\n")
    
#     # Create and start all three threads
#     capture_thread = threading.Thread(target=rtsp_capture_thread, args=(rtsp_url,), daemon=True)
#     selection_thread = threading.Thread(target=frame_selection_thread, daemon=True)
#     processing_thread = threading.Thread(target=model_processing_thread, daemon=True)
    
#     # Start threads in order
#     capture_thread.start()
#     time.sleep(1)
#     selection_thread.start()
#     time.sleep(1)
#     processing_thread.start()
    
#     processed_frames = 0
#     last_status_time = time.time()
    
#     try:
#         print("🎬 All threads started - Processing frames at 25 FPS")
#         print("📊 Live Status:")
#         print("   Captured | Selected | Processed | Persons | Queues")
#         print("   ---------|----------|-----------|---------|-------")
        
#         # Monitor threads and handle results
#         while capture_thread.is_alive() or selection_thread.is_alive() or processing_thread.is_alive() or not results_queue.empty():
#             try:
#                 # Check for processing results
#                 results = results_queue.get(timeout=0.5)
                
#                 num_persons = sum(r['num_persons'] for r in results)
#                 processed_frames += len(results)
                
#                 # Print status every batch
#                 raw_queue_size = raw_frame_queue.qsize()
#                 batch_queue_size = batch_queue.qsize()
                
#                 print(f"   {captured_frame_count:8d} | {selected_frame_count:8d} | {processed_frames:9d} | {num_persons:7d} | {raw_queue_size:2d}/{batch_queue_size:2d}")
                
#                 # Print detailed summary every 5 batches
#                 if processed_frames % (BATCH_SIZE * 5) == 0:
#                     current_time = time.time()
#                     time_elapsed = current_time - last_status_time
                    
#                     print(f"\n📈 Summary after {processed_frames} processed frames:")
#                     if captured_frame_count > 0:
#                         selection_rate = selected_frame_count / captured_frame_count * 100
#                         processing_rate = processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
#                         print(f"   🎯 Selection rate: {selection_rate:.1f}% ({selected_frame_count}/{captured_frame_count})")
#                         print(f"   🔄 Processing rate: {processing_rate:.1f}% ({processed_frames}/{selected_frame_count})")
                    
#                     threads_status = f"Capture={capture_thread.is_alive()}, Selection={selection_thread.is_alive()}, Processing={processing_thread.is_alive()}"
#                     print(f"   🧵 Thread status: {threads_status}")
#                     print(f"   📦 Queue sizes: Raw={raw_queue_size}, Batch={batch_queue_size}\n")
                    
#                     last_status_time = current_time
                        
#             except queue.Empty:
#                 # Show periodic status even when no new results
#                 if time.time() - last_status_time > 10.0:
#                     if capture_thread.is_alive() or selection_thread.is_alive() or processing_thread.is_alive():
#                         threads_alive = sum([capture_thread.is_alive(), selection_thread.is_alive(), processing_thread.is_alive()])
#                         print(f"⏳ Status: {threads_alive}/3 threads active | Queues: {raw_frame_queue.qsize()}/{batch_queue.qsize()}")
#                         last_status_time = time.time()
#                 continue
                
#     except KeyboardInterrupt:
#         pass
    
#     # Ensure graceful shutdown
#     if not stop_threads.is_set():
#         stop_threads.set()
    
#     print("\n\n🛑 Initiating graceful shutdown of all threads...")
    
#     # Wait for threads to finish
#     print("⏳ Waiting for processing thread to finish...")
#     if processing_thread.is_alive():
#         processing_thread.join(timeout=60.0)
#         print("✅ Processing thread stopped" if not processing_thread.is_alive() else "⚠️  Processing thread didn't stop gracefully")
    
#     print("⏳ Waiting for selection thread to finish...")
#     if selection_thread.is_alive():
#         selection_thread.join(timeout=10.0)
#         print("✅ Selection thread stopped" if not selection_thread.is_alive() else "⚠️  Selection thread didn't stop gracefully")
    
#     print("⏳ Waiting for capture thread to finish...")
#     if capture_thread.is_alive():
#         capture_thread.join(timeout=10.0)
#         print("✅ Capture thread stopped" if not capture_thread.is_alive() else "⚠️  Capture thread didn't stop gracefully")
    
#     # Process remaining results
#     print("📋 Collecting final results from live processing...")
#     remaining_results = 0
#     try:
#         while True:
#             results = results_queue.get_nowait()
#             remaining_results += len(results)
#     except queue.Empty:
#         pass
    
#     if remaining_results > 0:
#         print(f"📊 Processed {remaining_results} additional frames during shutdown")
    
#     # POST-PROCESSING PHASE
#     print(f"\n🔄 === POST-PROCESSING PHASE ===")
#     print(f"📊 Live processing completed: {len(processed_frame_numbers)} frames processed")
    
#     post_processed_count = post_process_remaining_frames()
    
#     # Final verification
#     raw_frame_files = glob.glob(os.path.join(RAW_FRAMES_FOLDER, "frame_*.jpg"))
#     total_raw_frames = len(raw_frame_files)
#     total_processed_frames = len(all_frame_data)
    
#     print(f"\n📊 Final Processing Verification:")
#     print(f"   🎬 Total frames saved to disk: {total_raw_frames}")
#     print(f"   🔄 Total frames processed (live): {processed_frames}")
#     print(f"   🔄 Total frames processed (post): {post_processed_count}")
#     print(f"   ✅ Total frames in final dataset: {total_processed_frames}")
#     print(f"   📈 Processing coverage: {total_processed_frames}/{total_raw_frames} ({total_processed_frames/total_raw_frames*100 if total_raw_frames > 0 else 0:.1f}%)")
    
#     if total_processed_frames == total_raw_frames:
#         print("   🎉 100% processing coverage achieved!")
#     elif total_processed_frames > total_raw_frames * 0.95:
#         print("   ✅ Excellent processing coverage (>95%)")
#     else:
#         print("   ⚠️  Some frames may still be unprocessed")
    
#     # End total execution timer
#     total_execution_time_sec = time.time() - pipeline_start_time
#     print(f"\n⏱️  Total execution time: {total_execution_time_sec:.2f} seconds ({total_execution_time_sec/60.0:.2f} minutes)")
    
#     # Save all data
#     saved_files = save_final_data(total_execution_time_sec=total_execution_time_sec)
    
#     # Create video
#     created_videos = create_videos_from_images()
    
#     # Final status
#     print(f"\n✅ All processing complete!")
#     print(f"📈 Final Statistics:")
#     print(f"   🎬 Total frames captured: {captured_frame_count}")
#     print(f"   📋 Total frames selected: {selected_frame_count}")
#     print(f"   🔄 Total frames processed (live): {processed_frames}")
#     print(f"   🔄 Total frames processed (post): {post_processed_count}")
#     print(f"   ✅ Total frames in dataset: {total_processed_frames}")
    
#     if captured_frame_count > 0:
#         selection_rate = selected_frame_count / captured_frame_count * 100
#         live_processing_rate = processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
#         final_processing_rate = total_processed_frames / selected_frame_count * 100 if selected_frame_count > 0 else 0
        
#         print(f"   📊 Selection efficiency: {selection_rate:.1f}%")
#         print(f"   📊 Live processing efficiency: {live_processing_rate:.1f}%")
#         print(f"   📊 Final processing efficiency: {final_processing_rate:.1f}%")
    
#     print(f"\n💾 Files saved: {len(saved_files)}")
#     for file_path in saved_files:
#         print(f"   📄 {file_path}")
    
#     print(f"\n🎬 Videos created: {len(created_videos)}")
#     for video_path in created_videos:
#         file_size = os.path.getsize(video_path) / (1024 * 1024) if os.path.exists(video_path) else 0
#         print(f"   🎥 {video_path} ({file_size:.1f}MB)")
    
#     print(f"\n📂 Final output summary:")
    
#     try:
#         raw_count = len([f for f in os.listdir(RAW_FRAMES_FOLDER) if f.startswith('frame_')]) if os.path.exists(RAW_FRAMES_FOLDER) else 0
#         yolo_count = len(os.listdir(YOLO_ONLY_FOLDER)) if os.path.exists(YOLO_ONLY_FOLDER) else 0
#         combined_count = len(os.listdir(COMBINED_OVERLAY_FOLDER)) if os.path.exists(COMBINED_OVERLAY_FOLDER) else 0
#         obj_count = len([f for f in os.listdir(OBJ_FILES_FOLDER) if f.endswith('.obj')]) if os.path.exists(OBJ_FILES_FOLDER) else 0
#         csv_count = len([f for f in os.listdir(CSV_FILES_FOLDER) if f.endswith('.csv')]) if os.path.exists(CSV_FILES_FOLDER) else 0
#         video_count = len([f for f in os.listdir(VIDEO_OUTPUT_FOLDER) if f.endswith('.mp4')]) if os.path.exists(VIDEO_OUTPUT_FOLDER) else 0
        
#         print(f"   📁 {RAW_FRAMES_FOLDER} - {raw_count} frames")
#         print(f"   📁 {YOLO_ONLY_FOLDER} - {yolo_count} skeleton visualizations") 
#         print(f"   📁 {COMBINED_OVERLAY_FOLDER} - {combined_count} mesh + skeleton overlays")
#         print(f"   📁 {OBJ_FILES_FOLDER} - {obj_count} OBJ files")
#         print(f"   📁 {CSV_FILES_FOLDER} - {csv_count} CSV files")
#         print(f"   📁 {VIDEO_OUTPUT_FOLDER} - {video_count} video files")
        
#     except Exception as e:
#         print(f"   ⚠️  Error counting output files: {e}")
    
#     print(f"\n🎉 Processing complete with clean skeleton + mesh visualization!")
#     print("   ✨ No keypoint circles - only skeleton lines and mesh surface/wire")
#     print(f"   ⏱️  Total execution time: {total_execution_time_sec:.2f}s")
#     print(f"   📁 Check the folders above for your complete dataset and video.")
    
#     return total_processed_frames

# if __name__ == "__main__":
#     main()










