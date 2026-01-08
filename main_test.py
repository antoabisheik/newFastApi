



import os
import numpy as np
import cv2
from PIL import Image
import csv
from ultralytics import YOLO
from mesh_estimator import HumanMeshEstimator
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.backends.backend_agg import FigureCanvasAgg

# -------------------------------
# Configuration
# -------------------------------
BASE_FOLDER = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/shahid"
OUTPUT_FOLDER = "./output_test_3"
MERGED_OBJ_PATH = os.path.join(OUTPUT_FOLDER, "merged_smpl_mesh_normalized.obj")
FRAME_DATA_CSV_PATH = os.path.join(OUTPUT_FOLDER, "frame_data_complete.csv")
NORMALIZED_VIDEO_PATH = os.path.join(OUTPUT_FOLDER, "normalized_mesh_video.mp4")
ROTATING_VIDEO_PATH = os.path.join(OUTPUT_FOLDER, "normalized_mesh_rotating_3d.mp4")
MULTI_VIEW_VIDEO_PATH = os.path.join(OUTPUT_FOLDER, "normalized_mesh_multi_view.mp4")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Video configuration
VIDEO_FPS = 30  # Output video frame rate
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080

# Camera configuration for normalized rendering
FIXED_CAMERA_DISTANCE = 3.5  # meters from origin
FIXED_CAMERA_ELEVATION = 0  # degrees (0 = eye level)
FIXED_CAMERA_AZIMUTH = 0  # degrees (0 = front view)

# 3D rotation configuration
ENABLE_ROTATION = True  # Create rotating 3D view
ROTATION_SPEED = 2  # degrees per frame
ENABLE_MULTI_VIEW = True  # Create multi-view (front, side, top, perspective)

# YOLO Keypoint names (17 COCO keypoints)
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

# -------------------------------
# Initialize estimators
# -------------------------------
# Initialize SMPL mesh estimator
estimator = HumanMeshEstimator()
estimator.model.eval()
device = 'cuda' if estimator.model.device.type == 'cuda' else 'cpu'
estimator.model.to(device)

# Initialize YOLO pose model
yolo_model = YOLO('yolov8n-pose.pt')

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
# Projection functions
# -------------------------------
def project_vertices_perspective(vertices, cam_trans, cam_int):
    """
    Project 3D vertices into 2D using perspective projection.
    - vertices: (6890, 3)
    - cam_trans: (3,)
    - cam_int: (3, 3) intrinsic matrix
    """
    # Apply translation
    verts_cam = vertices + cam_trans.reshape(1, 3)

    # Perspective projection
    verts_2d = verts_cam @ cam_int.T
    verts_2d = verts_2d[:, :2] / verts_2d[:, 2:3]  # divide by Z

    return verts_2d

def extract_yolo_keypoints(yolo_results):
    """
    Extract keypoints from YOLO results
    Returns: list of tuples [(x, y, confidence), ...] for the first detected person
    """
    if yolo_results[0].keypoints is not None and len(yolo_results[0].keypoints.data) > 0:
        # Take the first person detected (most confident detection)
        person_keypoints = yolo_results[0].keypoints.data[0]  # Shape: (17, 3)
        
        keypoints = []
        for kpt_idx, (x, y, conf) in enumerate(person_keypoints):
            keypoints.append((float(x), float(y), float(conf)))
        
        return keypoints
    else:
        # Return zeros if no person detected
        return [(0.0, 0.0, 0.0)] * 17  # 17 keypoints as tuples

def draw_keypoints_on_image(img, keypoints_tuples, color=(255, 0, 0)):
    """
    Draw YOLO keypoints on image from tuple format keypoints
    """
    img_with_kpts = img.copy()
    
    # COCO skeleton connections
    skeleton = [
        [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # legs
        [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],         # torso and arms
        [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],         # arms and face
        [2, 4], [3, 5], [4, 6], [5, 7]                     # face to shoulders
    ]
    
    # Draw keypoints
    for kpt_idx, (x, y, conf) in enumerate(keypoints_tuples):
        if conf > 0.5 and x > 0 and y > 0:
            cv2.circle(img_with_kpts, (int(x), int(y)), radius=3, color=color, thickness=-1)
    
    # Draw skeleton
    for connection in skeleton:
        kpt1_idx, kpt2_idx = connection[0] - 1, connection[1] - 1  # Convert to 0-based indexing
        if (kpt1_idx < len(keypoints_tuples) and kpt2_idx < len(keypoints_tuples)):
            x1, y1, conf1 = keypoints_tuples[kpt1_idx]
            x2, y2, conf2 = keypoints_tuples[kpt2_idx]
            
            if (conf1 > 0.5 and conf2 > 0.5 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0):
                cv2.line(img_with_kpts, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    
    return img_with_kpts

def create_csv_header():
    """
    Create CSV header with frame number, label, YOLO keypoints as tuples, and SMPL vertices as tuples
    """
    header = ['frame_number', 'label']
    
    # Add YOLO keypoint headers (17 keypoints as tuples)
    for kpt_name in KEYPOINT_NAMES:
        header.append(f'yolo_{kpt_name}')
    
    # Add SMPL vertex headers (6890 vertices as tuples)
    for vertex_idx in range(6890):
        header.append(f'smpl_v{vertex_idx}')
    
    return header

def get_image_files():
    """
    Get all image files from the demo_images folder
    Returns: list of (img_path, label, img_file)
    """
    image_data = []
    
    if os.path.exists(BASE_FOLDER):
        image_files = sorted([f for f in os.listdir(BASE_FOLDER) 
                             if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        for img_file in image_files:
            img_path = os.path.join(BASE_FOLDER, img_file)
            # Set label to 0 by default (you can modify this based on your needs)
            label = 0  
            image_data.append((img_path, label, img_file))
        print(f"Found {len(image_files)} images in demo_images folder")
    else:
        print(f"Error: Demo images folder not found: {BASE_FOLDER}")
        return []
    
    return image_data

def render_normalized_mesh_3d(vertices, frame_number=0, title="Normalized Mesh", 
                              elevation=None, azimuth=None):
    """
    Render normalized mesh from a fixed camera position using matplotlib 3D
    Returns: RGB image array
    """
    if elevation is None:
        elevation = FIXED_CAMERA_ELEVATION
    if azimuth is None:
        azimuth = FIXED_CAMERA_AZIMUTH
    
    # Create figure with specific size for video
    dpi = 100
    fig = plt.figure(figsize=(VIDEO_WIDTH/dpi, VIDEO_HEIGHT/dpi), dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot vertices as scatter points
    ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
               c=vertices[:, 1], cmap='viridis', s=1, alpha=0.6)
    
    # Set camera view
    ax.view_init(elev=elevation, azim=azimuth)
    
    # Set equal aspect ratio and limits
    max_range = 1.0  # Since body is normalized to 1.7m height
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([0, 1.8])  # Y from 0 (feet) to 1.8m (slightly above head)
    ax.set_zlim([-max_range, max_range])
    
    # Labels and title
    ax.set_xlabel('X (m)', fontsize=10)
    ax.set_ylabel('Y (m)', fontsize=10)
    ax.set_zlabel('Z (m)', fontsize=10)
    ax.set_title(f'{title} - Frame {frame_number}', fontsize=14, pad=20)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Add reference plane at y=0 (ground)
    xx, zz = np.meshgrid(np.linspace(-max_range, max_range, 10),
                         np.linspace(-max_range, max_range, 10))
    yy = np.zeros_like(xx)
    ax.plot_surface(xx, yy, zz, alpha=0.1, color='gray')
    
    # Add text with normalization info and camera angle
    info_text = f"Height: 1.7m | Pelvis: Origin | Feet: Y=0 | View: elev={elevation:.0f}° azim={azimuth:.0f}°"
    fig.text(0.5, 0.02, info_text, ha='center', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Convert plot to image
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = canvas.buffer_rgba()
    img = np.asarray(buf)
    
    plt.close(fig)
    
    # Convert RGBA to RGB
    img_rgb = img[:, :, :3]
    
    return img_rgb

def render_multi_view_mesh(vertices, frame_number=0):
    """
    Render mesh from 4 different viewpoints in a 2x2 grid
    Returns: RGB image array
    """
    dpi = 100
    fig = plt.figure(figsize=(VIDEO_WIDTH/dpi, VIDEO_HEIGHT/dpi), dpi=dpi)
    
    views = [
        (0, 0, "Front View"),      # Front
        (0, 90, "Side View"),      # Side
        (90, 0, "Top View"),       # Top
        (30, 45, "Perspective")    # Angled
    ]
    
    for idx, (elev, azim, view_name) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, idx, projection='3d')
        
        # Plot vertices
        ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
                   c=vertices[:, 1], cmap='viridis', s=0.5, alpha=0.6)
        
        # Set camera view
        ax.view_init(elev=elev, azim=azim)
        
        # Set limits
        max_range = 1.0
        ax.set_xlim([-max_range, max_range])
        ax.set_ylim([0, 1.8])
        ax.set_zlim([-max_range, max_range])
        
        # Labels
        ax.set_xlabel('X', fontsize=8)
        ax.set_ylabel('Y', fontsize=8)
        ax.set_zlabel('Z', fontsize=8)
        ax.set_title(view_name, fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Ground plane
        if elev != 90:  # Don't show ground in top view
            xx, zz = np.meshgrid(np.linspace(-max_range, max_range, 5),
                                 np.linspace(-max_range, max_range, 5))
            yy = np.zeros_like(xx)
            ax.plot_surface(xx, yy, zz, alpha=0.1, color='gray')
    
    # Main title
    fig.suptitle(f'Multi-View Normalized Mesh - Frame {frame_number}', 
                 fontsize=16, y=0.98)
    
    # Info text
    info_text = "Height: 1.7m | Pelvis: Origin | Feet: Y=0"
    fig.text(0.5, 0.02, info_text, ha='center', fontsize=11, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    # Convert to image
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = canvas.buffer_rgba()
    img = np.asarray(buf)
    
    plt.close(fig)
    
    return img[:, :, :3]

def create_normalized_video(normalized_meshes, frame_numbers, output_path):
    """
    Create video from normalized meshes rendered at fixed camera position
    """
    if not normalized_meshes:
        print("⚠️  No normalized meshes to create video")
        return False
    
    print(f"\n🎬 Creating normalized mesh video (fixed view)...")
    print(f"   Frames: {len(normalized_meshes)}")
    print(f"   Resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}")
    print(f"   FPS: {VIDEO_FPS}")
    print(f"   Camera: distance={FIXED_CAMERA_DISTANCE}m, elev={FIXED_CAMERA_ELEVATION}°, azim={FIXED_CAMERA_AZIMUTH}°")
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
    if not out.isOpened():
        print("❌ Failed to create video writer")
        return False
    
    # Render each mesh and write to video
    for idx, (mesh, frame_num) in enumerate(zip(normalized_meshes, frame_numbers)):
        print(f"   Rendering frame {idx+1}/{len(normalized_meshes)}...", end='\r')
        
        # Render mesh from fixed camera position
        img_rgb = render_normalized_mesh_3d(mesh, frame_num, "Normalized SMPL Mesh")
        
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        # Ensure correct size
        if img_bgr.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
            img_bgr = cv2.resize(img_bgr, (VIDEO_WIDTH, VIDEO_HEIGHT))
        
        # Write frame to video
        out.write(img_bgr)
    
    out.release()
    
    print(f"\n   ✅ Video created successfully!")
    
    # Get file size
    file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
    print(f"   📊 File size: {file_size:.1f} MB")
    
    return True

def create_rotating_3d_video(normalized_meshes, frame_numbers, output_path):
    """
    Create video showing each mesh rotating 360° for full 3D view
    """
    if not normalized_meshes:
        print("⚠️  No normalized meshes to create rotating video")
        return False
    
    print(f"\n🎬 Creating rotating 3D mesh video...")
    print(f"   Frames: {len(normalized_meshes)}")
    print(f"   Resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}")
    print(f"   FPS: {VIDEO_FPS}")
    print(f"   Rotation: 360° at {ROTATION_SPEED}°/frame")
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
    if not out.isOpened():
        print("❌ Failed to create video writer")
        return False
    
    # Calculate rotation angles for 360° view
    num_rotation_frames = int(360 / ROTATION_SPEED)
    
    # Render each mesh with rotation
    total_frames = 0
    for mesh_idx, (mesh, frame_num) in enumerate(zip(normalized_meshes, frame_numbers)):
        print(f"   Processing mesh {mesh_idx+1}/{len(normalized_meshes)} (rotating 360°)...", end='\r')
        
        # Create rotation sequence for this mesh
        for rot_frame in range(num_rotation_frames):
            azimuth = (rot_frame * ROTATION_SPEED) % 360
            elevation = 15  # Slight elevation for better 3D view
            
            # Render mesh at current rotation angle
            img_rgb = render_normalized_mesh_3d(
                mesh, frame_num, 
                f"Normalized Mesh (Rotating) - Pose {frame_num}",
                elevation=elevation, azimuth=azimuth
            )
            
            # Convert RGB to BGR for OpenCV
            img_bgr = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
            
            # Ensure correct size
            if img_bgr.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
                img_bgr = cv2.resize(img_bgr, (VIDEO_WIDTH, VIDEO_HEIGHT))
            
            # Write frame to video
            out.write(img_bgr)
            total_frames += 1
    
    out.release()
    
    print(f"\n   ✅ Rotating video created successfully!")
    print(f"   📊 Total frames: {total_frames} ({len(normalized_meshes)} poses × {num_rotation_frames} rotations)")
    
    # Get file size
    file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
    print(f"   📊 File size: {file_size:.1f} MB")
    
    return True

def create_multi_view_video(normalized_meshes, frame_numbers, output_path):
    """
    Create video showing 4 simultaneous views (front, side, top, perspective)
    """
    if not normalized_meshes:
        print("⚠️  No normalized meshes to create multi-view video")
        return False
    
    print(f"\n🎬 Creating multi-view mesh video (4 angles simultaneously)...")
    print(f"   Frames: {len(normalized_meshes)}")
    print(f"   Resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}")
    print(f"   FPS: {VIDEO_FPS}")
    print(f"   Views: Front, Side, Top, Perspective")
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
    if not out.isOpened():
        print("❌ Failed to create video writer")
        return False
    
    # Render each mesh in multi-view
    for idx, (mesh, frame_num) in enumerate(zip(normalized_meshes, frame_numbers)):
        print(f"   Rendering frame {idx+1}/{len(normalized_meshes)}...", end='\r')
        
        # Render multi-view
        img_rgb = render_multi_view_mesh(mesh, frame_num)
        
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        # Ensure correct size
        if img_bgr.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
            img_bgr = cv2.resize(img_bgr, (VIDEO_WIDTH, VIDEO_HEIGHT))
        
        # Write frame to video
        out.write(img_bgr)
    
    out.release()
    
    print(f"\n   ✅ Multi-view video created successfully!")
    
    # Get file size
    file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
    print(f"   📊 File size: {file_size:.1f} MB")
    
    return True

# -------------------------------
# Process images and create frame-by-frame data
# -------------------------------
image_data = get_image_files()

if not image_data:
    print("No images found. Please check the BASE_FOLDER path.")
    exit(1)

all_obj_vertices = []
frame_data_rows = []
normalized_meshes = []  # Store normalized meshes for video creation
processed_frame_numbers = []  # Store frame numbers for video

print(f"\n🚀 Starting Video Mesh Extraction with Normalization")
print(f"📁 Input folder: {BASE_FOLDER}")
print(f"📁 Output folder: {OUTPUT_FOLDER}")
print(f"\n✨ Mesh Normalization Features:")
print(f"   📏 Fixed body height: 1.7 meters")
print(f"   🎯 Pelvis centered at origin (0,0,0)")
print(f"   👣 Feet positioned at y=0")
print(f"   📐 Distance-invariant representation")
print(f"\nProcessing {len(image_data)} total frames...")
print("Creating CSV header...")
csv_header = create_csv_header()
print(f"CSV will have {len(csv_header)} columns per row")

for idx, (img_path, label, img_file) in enumerate(image_data):
    print(f"\n{'='*60}")
    print(f"Processing frame {idx+1}/{len(image_data)}: {img_file} (label={label})")
    print(f"{'='*60}")

    # Read original image for YOLO
    original_img = cv2.imread(img_path)
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    # Initialize row data for this frame
    frame_row = [idx, label]  # Start with frame number and label

    # -------------------------------
    # YOLO Keypoint Detection
    # -------------------------------
    print("🔍 Running YOLO pose detection...")
    yolo_results = yolo_model(img_path)
    yolo_keypoints_tuples = extract_yolo_keypoints(yolo_results)
    
    # Convert tuples to string format for CSV storage
    yolo_keypoints_str = [str(tuple_kpt) for tuple_kpt in yolo_keypoints_tuples]
    frame_row.extend(yolo_keypoints_str)  # Add 17 YOLO tuples
    
    yolo_detected = any(conf > 0.5 for _, _, conf in yolo_keypoints_tuples)
    print(f"   {'✅' if yolo_detected else '❌'} YOLO detection: {'Person detected' if yolo_detected else 'No person detected'}")

    # -------------------------------
    # Human Mesh Estimation
    # -------------------------------
    print("🤖 Running SMPL mesh estimation...")
    result = estimator.run_single_image(img_path)
    
    if result is None:
        print(f"   ❌ No human detected by mesh estimator. Using zero vertices.")
        # Add zeros for all SMPL vertices as tuples
        smpl_vertices_tuples = [(0.0, 0.0, 0.0)] * 6890
        smpl_detected = False
    else:
        smpl_detected = True
        # Get full SMPL mesh vertices and camera parameters
        full_mesh = result['vertices'][0].cpu().numpy()  # shape (6890, 3)
        cam_trans = result['cam_trans'][0].cpu().numpy()  # shape (3,)
        cam_int = result['cam_int']  # shape (3,3)

        print(f"   ✅ SMPL mesh detected: {len(full_mesh)} vertices")
        
        # ✅ NEW: Apply mesh normalization
        print("   🔄 Normalizing mesh to canonical pose...")
        normalized_mesh = normalize_mesh_fixed_position(full_mesh, target_height=1.7)
        
        # Compute normalization statistics
        original_height = full_mesh[:, 1].max() - full_mesh[:, 1].min()
        normalized_height = normalized_mesh[:, 1].max() - normalized_mesh[:, 1].min()
        scale_factor = normalized_height / original_height if original_height > 0 else 1.0
        
        print(f"      Original height: {original_height:.3f}m")
        print(f"      Normalized height: {normalized_height:.3f}m")
        print(f"      Scale factor: {scale_factor:.3f}x")
        print(f"      Pelvis center: ({normalized_mesh[3020][0]:.3f}, {normalized_mesh[3020][1]:.3f}, {normalized_mesh[3020][2]:.3f})")
        print(f"      Feet min Y: {normalized_mesh[:, 1].min():.3f}")

        # Convert normalized SMPL vertices to tuples
        smpl_vertices_tuples = [(float(v[0]), float(v[1]), float(v[2])) for v in normalized_mesh]
        
        # Save individual frame OBJ (normalized mesh)
        obj_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_smpl_mesh_normalized.obj")
        with open(obj_path, "w") as f:
            f.write(f"# Normalized SMPL mesh for frame {idx}\n")
            f.write(f"# Source: {img_file}\n")
            f.write(f"# Target height: 1.7m\n")
            f.write(f"# Original height: {original_height:.3f}m\n")
            f.write(f"# Scale factor: {scale_factor:.3f}x\n\n")
            for v in normalized_mesh:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        print(f"   💾 Saved normalized OBJ: {obj_path}")

        # Create visualizations (using original mesh for rendering)
        rendered_img = result['rendered_img']
        img_to_save = np.array(rendered_img)
        if img_to_save.ndim == 4:
            img_to_save = img_to_save.squeeze(0)
        img_to_save = np.clip(img_to_save, 0, 255).astype(np.uint8)
        img_h, img_w = img_to_save.shape[:2]

        # Project SMPL vertices to 2D (using original mesh for visualization)
        projected_2d = project_vertices_perspective(full_mesh, cam_trans, cam_int)

        # Create overlay image with SMPL vertices
        overlay_img = img_to_save.copy()
        valid_points = 0
        for pt in projected_2d.astype(int):
            x, y = pt
            if 0 <= x < img_w and 0 <= y < img_h:
                cv2.circle(overlay_img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)
                valid_points += 1
        print(f"   📍 Overlayed {valid_points} SMPL vertices")

        # Add YOLO keypoints to overlay (scale to rendered image)
        if yolo_detected:
            orig_h, orig_w = original_img.shape[:2]
            scale_x, scale_y = img_w / orig_w, img_h / orig_h
            
            # Scale YOLO keypoints
            scaled_yolo_tuples = []
            for x, y, conf in yolo_keypoints_tuples:
                scaled_yolo_tuples.append((x * scale_x, y * scale_y, conf))
            
            overlay_img = draw_keypoints_on_image(overlay_img, scaled_yolo_tuples, color=(255, 0, 0))

        overlay_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_combined_overlay.png")
        Image.fromarray(overlay_img).save(overlay_path)
        print(f"   💾 Saved combined overlay: {overlay_path}")

        # Collect normalized vertices for merged OBJ
        for i, v in enumerate(normalized_mesh):
            all_obj_vertices.append(f"v {v[0]} {v[1]} {v[2]} # frame_{idx}_vertex_{i}")
        
        # Store normalized mesh for video creation
        normalized_meshes.append(normalized_mesh.copy())
        processed_frame_numbers.append(idx)

    # Add SMPL vertices to frame row as string tuples
    smpl_vertices_str = [str(tuple_vert) for tuple_vert in smpl_vertices_tuples]
    frame_row.extend(smpl_vertices_str)  # Add 6890 SMPL tuples
    print(f"   📊 Row complete: {len(frame_row)} values")

    # Create YOLO-only visualization
    if yolo_detected:
        yolo_img = draw_keypoints_on_image(original_img_rgb, yolo_keypoints_tuples, color=(255, 0, 0))
        yolo_path = os.path.join(OUTPUT_FOLDER, f"{idx:04d}_yolo_only.png")
        Image.fromarray(yolo_img).save(yolo_path)
        print(f"   💾 Saved YOLO-only image: {yolo_path}")

    # Add completed frame row to data
    frame_data_rows.append(frame_row)
    print(f"✅ Frame {idx} complete")

# -------------------------------
# Save frame-by-frame CSV
# -------------------------------
print(f"\n{'='*60}")
print(f"💾 Saving Results")
print(f"{'='*60}")
print(f"Saving frame-by-frame CSV with {len(frame_data_rows)} rows...")
with open(FRAME_DATA_CSV_PATH, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(csv_header)
    writer.writerows(frame_data_rows)
print(f"✅ Frame data CSV saved: {FRAME_DATA_CSV_PATH}")

# Print statistics
total_frames = len(frame_data_rows)
yolo_detections = sum(1 for row in frame_data_rows if any('0.5' in str(row[i]) for i in range(2, 19)))
smpl_detections = sum(1 for row in frame_data_rows if row[19] != "(0.0, 0.0, 0.0)")

print(f"\n📊 Detection Statistics:")
print(f"   Total frames: {total_frames}")
print(f"   YOLO detections: {yolo_detections} ({yolo_detections/total_frames*100:.1f}%)")
print(f"   SMPL detections: {smpl_detections} ({smpl_detections/total_frames*100:.1f}%)")

# -------------------------------
# Save merged OBJ file
# -------------------------------
if all_obj_vertices:
    print(f"\nSaving merged normalized OBJ with {len(all_obj_vertices)} vertices...")
    with open(MERGED_OBJ_PATH, 'w') as f:
        f.write("# Merged normalized SMPL mesh vertices from all frames\n")
        f.write(f"# Total frames processed: {len(image_data)}\n")
        f.write(f"# Normalization: height=1.7m, pelvis-centered, feet at y=0\n")
        f.write(f"# All frames labeled as: 0\n\n")
        for v_line in all_obj_vertices:
            f.write(v_line + "\n")
    print(f"✅ Merged normalized OBJ saved: {MERGED_OBJ_PATH}")

# -------------------------------
# Create normalized mesh video
# -------------------------------
if normalized_meshes:
    print(f"\n{'='*60}")
    print(f"🎥 Creating Normalized Mesh Videos")
    print(f"{'='*60}")
    
    # 1. Fixed view video
    video_success = create_normalized_video(normalized_meshes, processed_frame_numbers, NORMALIZED_VIDEO_PATH)
    if video_success:
        print(f"✅ Fixed-view video saved: {NORMALIZED_VIDEO_PATH}")
    
    # 2. Rotating 3D view video
    if ENABLE_ROTATION:
        rotating_success = create_rotating_3d_video(normalized_meshes, processed_frame_numbers, ROTATING_VIDEO_PATH)
        if rotating_success:
            print(f"✅ Rotating 3D video saved: {ROTATING_VIDEO_PATH}")
    
    # 3. Multi-view video (4 angles simultaneously)
    if ENABLE_MULTI_VIEW:
        multi_view_success = create_multi_view_video(normalized_meshes, processed_frame_numbers, MULTI_VIEW_VIDEO_PATH)
        if multi_view_success:
            print(f"✅ Multi-view video saved: {MULTI_VIEW_VIDEO_PATH}")
else:
    print("\n⚠️  No normalized meshes available for video creation")

# -------------------------------
# Save summary information
# -------------------------------
summary_path = os.path.join(OUTPUT_FOLDER, "processing_summary.txt")
with open(summary_path, 'w') as f:
    f.write("Video Mesh Extraction with Normalization - Processing Summary\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("✨ Mesh Normalization Applied:\n")
    f.write("  - Target height: 1.7 meters\n")
    f.write("  - Pelvis centered at origin (0,0,0)\n")
    f.write("  - Feet positioned at y=0\n")
    f.write("  - Distance-invariant representation\n\n")
    
    f.write(f"Total frames processed: {len(image_data)}\n")
    f.write(f"YOLO detections: {yolo_detections} ({yolo_detections/total_frames*100:.1f}%)\n")
    f.write(f"SMPL detections: {smpl_detections} ({smpl_detections/total_frames*100:.1f}%)\n")
    f.write(f"All frames labeled as: 0 (modify code to change labeling logic)\n")
    f.write(f"CSV rows created: {len(frame_data_rows)}\n")
    f.write(f"CSV columns per row: {len(csv_header)}\n\n")
    
    f.write("CSV Structure (Tuple Format with Normalized Meshes):\n")
    f.write("- Column 1: frame_number\n")
    f.write("- Column 2: label (currently all set to 0)\n")
    f.write("- Columns 3-19: YOLO keypoints (17 columns as tuples)\n")
    f.write("  Format: yolo_keypoint_name = '(x, y, confidence)'\n")
    f.write("- Columns 20-6909: SMPL vertices (6890 columns as tuples - NORMALIZED)\n")
    f.write("  Format: smpl_v{index} = '(x, y, z)'\n")
    f.write("  Note: All SMPL vertices are normalized to 1.7m height\n\n")
    
    f.write("Normalization Benefits:\n")
    f.write("- Consistent scale across all frames\n")
    f.write("- Distance-invariant (removes camera distance bias)\n")
    f.write("- Pelvis-centered for easy comparison\n")
    f.write("- Feet at ground level (y=0) for spatial context\n")
    f.write("- Better for ML training and analysis\n\n")
    
    f.write("Tuple Format Examples:\n")
    f.write("- YOLO keypoint: '(125.4, 230.7, 0.95)'\n")
    f.write("- SMPL vertex (normalized): '(0.123, 0.850, 0.045)'\n")
    f.write("- Missing detection: '(0.0, 0.0, 0.0)'\n\n")
    
    f.write("Input folder:\n")
    f.write(f"- Demo images folder: {BASE_FOLDER}\n\n")
    
    f.write("Files generated per frame:\n")
    f.write("- XXXX_smpl_mesh_normalized.obj: Individual frame SMPL mesh (normalized)\n")
    f.write("- XXXX_combined_overlay.png: SMPL vertices (GREEN) + YOLO keypoints (RED)\n")
    f.write("- XXXX_yolo_only.png: YOLO keypoints on original image\n\n")
    
    f.write("Output files:\n")
    f.write(f"- {os.path.basename(FRAME_DATA_CSV_PATH)}: Complete frame data (normalized meshes)\n")
    f.write(f"- {os.path.basename(MERGED_OBJ_PATH)}: All normalized SMPL meshes combined\n")
    f.write(f"- {os.path.basename(NORMALIZED_VIDEO_PATH)}: Fixed-view video of normalized meshes\n")
    if ENABLE_ROTATION:
        f.write(f"- {os.path.basename(ROTATING_VIDEO_PATH)}: Rotating 360° 3D view video\n")
    if ENABLE_MULTI_VIEW:
        f.write(f"- {os.path.basename(MULTI_VIEW_VIDEO_PATH)}: Multi-view (4 angles) video\n")
    f.write("\n")
    
    f.write("Video Details:\n")
    f.write(f"- Resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}\n")
    f.write(f"- Frame rate: {VIDEO_FPS} FPS\n\n")
    
    f.write("Fixed-View Video:\n")
    f.write(f"- Camera distance: {FIXED_CAMERA_DISTANCE}m from origin\n")
    f.write(f"- Camera elevation: {FIXED_CAMERA_ELEVATION}° (eye level)\n")
    f.write(f"- Camera azimuth: {FIXED_CAMERA_AZIMUTH}° (front view)\n")
    f.write("- Single consistent viewpoint\n\n")
    
    if ENABLE_ROTATION:
        f.write("Rotating 3D Video:\n")
        f.write(f"- Rotation speed: {ROTATION_SPEED}° per frame\n")
        f.write(f"- Full 360° rotation for each pose\n")
        f.write(f"- Elevation: 15° for optimal 3D viewing\n")
        f.write("- Perfect for seeing all angles of each pose\n\n")
    
    if ENABLE_MULTI_VIEW:
        f.write("Multi-View Video:\n")
        f.write("- 4 simultaneous views: Front, Side, Top, Perspective\n")
        f.write("- Compare angles side-by-side in real-time\n")
        f.write("- Ideal for pose analysis and comparison\n\n")
    
    f.write("Data Format:\n")
    f.write("- Each row = complete data for one frame\n")
    f.write("- Labels: currently all set to 0\n")
    f.write("- YOLO coordinates: image pixel coordinates as tuples\n")
    f.write("- SMPL coordinates: 3D normalized world coordinates as tuples\n")
    f.write("- Missing detections filled with (0.0, 0.0, 0.0) tuples\n\n")
    
    f.write("Reading Tuple Data:\n")
    f.write("- In Python: use ast.literal_eval() to convert string back to tuple\n")
    f.write("  Example: import ast; coords = ast.literal_eval('(1.23, 4.56, 7.89)')\n")
    f.write("- In pandas: df['column'].apply(ast.literal_eval)\n\n")
    
    f.write("Label Assignment Options:\n")
    f.write("- Modify get_image_files() function to assign labels based on:\n")
    f.write("  • Filename patterns (e.g., files containing 'correct' or 'good')\n")
    f.write("  • File prefixes or suffixes\n")
    f.write("  • Manual label file/mapping\n")
    f.write("  • Interactive labeling during processing\n\n")
    
    f.write("Normalization Technical Details:\n")
    f.write("- Hip vertex indices used for pelvis: 3020 (left), 689 (right)\n")
    f.write("- Height measured along Y-axis (vertical)\n")
    f.write("- Scale applied uniformly to all dimensions\n")
    f.write("- Translation applied after scaling\n")

print(f"✅ Summary saved: {summary_path}")

print(f"\n{'='*60}")
print(f"🎉 Processing Complete!")
print(f"{'='*60}")
print(f"\n📊 Main Output (Normalized Meshes):")
print(f"   - frame_data_complete.csv: {len(frame_data_rows)} rows × {len(csv_header)} columns")
print(f"     • Column 1: Frame number")
print(f"     • Column 2: Label (currently all set to 0)")
print(f"     • Columns 3-19: YOLO keypoints (17 keypoints as tuples)")
print(f"     • Columns 20-6909: SMPL vertices (6890 vertices as NORMALIZED tuples)")
print(f"\n📈 Detection Statistics:")
print(f"   - Total frames: {total_frames}")
print(f"   - YOLO detections: {yolo_detections} ({yolo_detections/total_frames*100:.1f}%)")
print(f"   - SMPL detections: {smpl_detections} ({smpl_detections/total_frames*100:.1f}%)")
print(f"\n📁 Per frame files:")
print(f"   - XXXX_smpl_mesh_normalized.obj: Individual normalized meshes")
print(f"   - XXXX_combined_overlay.png: Combined visualization")
print(f"   - XXXX_yolo_only.png: YOLO keypoints only")
print(f"\n📁 Additional files:")
print(f"   - merged_smpl_mesh_normalized.obj: All normalized meshes combined")
print(f"   - processing_summary.txt: Detailed information")
print(f"\n🎥 Video Outputs:")
print(f"   1. Fixed-View Video ({os.path.basename(NORMALIZED_VIDEO_PATH)}):")
print(f"      📹 Single consistent front view")
print(f"      📷 Camera: {FIXED_CAMERA_DISTANCE}m distance, {FIXED_CAMERA_ELEVATION}° elevation")
print(f"      🎯 Best for comparing poses frame-by-frame")
if ENABLE_ROTATION:
    print(f"\n   2. Rotating 3D Video ({os.path.basename(ROTATING_VIDEO_PATH)}):")
    print(f"      🔄 Full 360° rotation of each pose")
    print(f"      ⚡ Rotation speed: {ROTATION_SPEED}°/frame")
    print(f"      👁️  See every angle of the body")
    print(f"      🎯 Best for understanding 3D structure")
if ENABLE_MULTI_VIEW:
    print(f"\n   3. Multi-View Video ({os.path.basename(MULTI_VIEW_VIDEO_PATH)}):")
    print(f"      📺 4 simultaneous views (Front, Side, Top, Perspective)")
    print(f"      🔍 Compare all angles at once")
    print(f"      🎯 Best for detailed pose analysis")
print(f"\n✨ Normalization Benefits:")
print(f"   📏 All bodies normalized to 1.7m height")
print(f"   🎯 Pelvis-centered at origin (0,0,0)")
print(f"   👣 Feet at ground level (y=0)")
print(f"   📐 Distance-invariant representation")
print(f"   🤖 Ready for ML training and analysis")
print(f"\n💡 To read tuple data in Python:")
print(f"   import ast")
print(f"   coords = ast.literal_eval(csv_value)")
print(f"\n💡 To assign different labels, modify the get_image_files() function")
print(f"\n📁 All outputs saved to: {OUTPUT_FOLDER}")


