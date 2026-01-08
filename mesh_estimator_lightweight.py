"""
Lightweight Mesh Estimator
Loads only model weights (~2.5GB) instead of full checkpoint (~9GB)
Reduces memory footprint by ~6.5GB
"""

import cv2
import os
import torch
import smplx
import trimesh
import numpy as np
from glob import glob
from torchvision.transforms import Normalize

# Optional detectron2 imports (not needed for basic SMPL estimation)
try:
    from detectron2.config import LazyConfig
    from core.utils.utils_detectron2 import DefaultPredictor_Lazy
    DETECTRON2_AVAILABLE = True
except ImportError:
    DETECTRON2_AVAILABLE = False
    LazyConfig = None
    DefaultPredictor_Lazy = None

from core.camerahmr_model import CameraHMR
from core.constants import CAM_MODEL_CKPT, SMPL_MODEL_PATH, DETECTRON_CKPT, DETECTRON_CFG
from core.datasets.dataset import Dataset
from core.utils.renderer_pyrd import Renderer
from core.utils import recursive_to
from core.utils.geometry import batch_rot2aa
from core.cam_model.fl_net import FLNet
from core.constants import IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD, NUM_BETAS

# Path to weights-only checkpoint (run extract_weights.py first to create this)
WEIGHTS_ONLY_PATH = '/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/scripts/data/pretrained-models/camerahmr_weights_only.pth'


def resize_image(img, target_size):
    height, width = img.shape[:2]
    aspect_ratio = width / height

    if aspect_ratio > 1:
        new_width = target_size
        new_height = int(target_size / aspect_ratio)
    else:
        new_width = int(target_size * aspect_ratio)
        new_height = target_size

    resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
    final_img = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
    start_x = (target_size - new_width) // 2
    start_y = (target_size - new_height) // 2
    final_img[start_y:start_y + new_height, start_x:start_x + new_width] = resized_img

    return aspect_ratio, final_img


class HumanMeshEstimatorLightweight:
    """
    Lightweight version of HumanMeshEstimator
    Uses weights-only checkpoint instead of full checkpoint
    """
    def __init__(self, smpl_model_path=SMPL_MODEL_PATH, threshold=0.25):
        print("🚀 Initializing Lightweight Mesh Estimator...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   📱 Device: {self.device}")

        # Initialize models
        self.model = self.init_model_from_weights()
        self.detector = self.init_detector(threshold)
        self.cam_model = self.init_cam_model()
        self.smpl_model = smplx.SMPLLayer(model_path=smpl_model_path, num_betas=NUM_BETAS).to(self.device)
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
        print("✅ Lightweight Mesh Estimator initialized successfully!")

    def init_cam_model(self):
        """Initialize focal length estimation model"""
        print("   🎥 Loading camera model...")
        import torch
        import yacs.config

        # Allowlist the type used in FLNet checkpoint
        torch.serialization.add_safe_globals([yacs.config.CfgNode])

        model = FLNet()
        checkpoint = torch.load(CAM_MODEL_CKPT, weights_only=False)['state_dict']
        model.load_state_dict(checkpoint)
        model.eval()
        print("   ✅ Camera model loaded")
        return model

    def init_model_from_weights(self):
        """
        Initialize CameraHMR model from weights-only checkpoint
        This is much more memory efficient than loading the full checkpoint
        """
        print("   🔄 Loading CameraHMR model from weights-only checkpoint...")

        # Check if weights file exists
        if not os.path.exists(WEIGHTS_ONLY_PATH):
            raise FileNotFoundError(
                f"\n❌ Weights file not found: {WEIGHTS_ONLY_PATH}\n"
                f"   Please run 'python extract_weights.py' first to extract weights!\n"
            )

        # Get file size
        weights_size = os.path.getsize(WEIGHTS_ONLY_PATH) / (1024**3)  # GB
        print(f"   📂 Weights file size: {weights_size:.2f} GB")

        # Create model instance (without loading checkpoint)
        print("   🏗️  Creating model architecture...")
        model = CameraHMR()

        # Load only the weights
        print("   📥 Loading weights...")
        state_dict = torch.load(WEIGHTS_ONLY_PATH, map_location=self.device)

        # Load state dict into model
        model.load_state_dict(state_dict, strict=False)
        model = model.to(self.device)
        model.eval()

        print("   ✅ CameraHMR model loaded successfully (weights-only mode)")
        return model

    def init_detector(self, threshold):
        """Initialize Detectron2 detector (optional - returns None if not available)"""
        if not DETECTRON2_AVAILABLE or LazyConfig is None:
            print("   ⚠️  Detectron2 detector not initialized (not available)")
            return None

        try:
            print("   🔍 Loading Detectron2 detector...")
            detectron2_cfg = LazyConfig.load(str(DETECTRON_CFG))
            detectron2_cfg.train.init_checkpoint = DETECTRON_CKPT
            for i in range(3):
                detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = threshold
            detector = DefaultPredictor_Lazy(detectron2_cfg)
            print("   ✅ Detectron2 detector loaded")
            return detector
        except Exception as e:
            print(f"   ⚠️  Detectron2 detector initialization failed: {e}")
            return None

    def convert_to_full_img_cam(self, pare_cam, bbox_height, bbox_center, img_w, img_h, focal_length):
        s, tx, ty = pare_cam[:, 0], pare_cam[:, 1], pare_cam[:, 2]
        tz = 2.0 * focal_length / (bbox_height * s)
        cx = 2.0 * (bbox_center[:, 0] - (img_w / 2.0)) / (s * bbox_height)
        cy = 2.0 * (bbox_center[:, 1] - (img_h / 2.0)) / (s * bbox_height)
        cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
        return cam_t

    def get_output_mesh(self, params, pred_cam, batch):
        smpl_output = self.smpl_model(**{k: v.float() for k, v in params.items()})
        pred_keypoints_3d = smpl_output.joints
        pred_vertices = smpl_output.vertices
        img_h, img_w = batch['img_size'][0]
        cam_trans = self.convert_to_full_img_cam(
            pare_cam=pred_cam,
            bbox_height=batch['box_size'],
            bbox_center=batch['box_center'],
            img_w=img_w,
            img_h=img_h,
            focal_length=batch['cam_int'][:, 0, 0]
        )
        return pred_vertices, pred_keypoints_3d, cam_trans

    def get_cam_intrinsics(self, img):
        img_h, img_w, c = img.shape
        _, img_full_resized = resize_image(img, IMAGE_SIZE)
        img_full_resized = np.transpose(img_full_resized.astype('float32'), (2, 0, 1)) / 255.0
        img_full_resized = self.normalize_img(torch.from_numpy(img_full_resized).float())
        estimated_fov, _ = self.cam_model(img_full_resized.unsqueeze(0))
        vfov = estimated_fov[0, 1]
        fl_h = (img_h / (2 * torch.tan(vfov / 2))).item()
        cam_int = np.array([[fl_h, 0, img_w / 2], [0, fl_h, img_h / 2], [0, 0, 1]], dtype=np.float32)
        return cam_int

    def remove_pelvis_rotation(self, smpl):
        smpl.body_pose[0][0][:] = np.zeros(3)

    def process_image(self, img_path, output_img_folder, i):
        img_cv2 = cv2.imread(str(img_path))
        fname, img_ext = os.path.splitext(os.path.basename(img_path))
        overlay_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}{img_ext}')
        smpl_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}.smpl')
        mesh_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}.obj')

        det_out = self.detector(img_cv2)
        det_instances = det_out['instances']
        valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
        boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
        bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
        bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

        cam_int = self.get_cam_intrinsics(img_cv2)
        dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, img_path)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=10)

        for batch in dataloader:
            batch = recursive_to(batch, self.device)
            img_h, img_w = batch['img_size'][0]
            with torch.no_grad():
                out_smpl_params, out_cam, focal_length_ = self.model(batch)

            output_vertices, output_joints, output_cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)
            mesh = trimesh.Trimesh(output_vertices[0].cpu().numpy(), self.smpl_model.faces, process=False)
            mesh.export(mesh_fname)

            focal_length = (focal_length_[0], focal_length_[0])
            pred_vertices_array = (output_vertices + output_cam_trans.unsqueeze(1)).detach().cpu().numpy()
            renderer = Renderer(
                focal_length=focal_length[0],
                img_w=img_w,
                img_h=img_h,
                faces=self.smpl_model.faces,
                same_mesh_color=True
            )
            front_view = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_cv2.copy())
            cv2.imwrite(overlay_fname, front_view)
            renderer.delete()

    def run_on_images(self, image_folder, out_folder):
        if not os.path.exists(out_folder):
            os.makedirs(out_folder)
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp', '*.tiff', '*.webp']
        images_list = [image for ext in image_extensions for image in glob(os.path.join(image_folder, ext))]
        for ind, img_path in enumerate(images_list):
            self.process_image(img_path, out_folder, ind)

    def run_single_image(self, img_input):
        """
        Process a single image and return:
        - Rendered mesh image
        - SMPL vertices
        - 3D keypoints (joints)
        - Camera translation
        - Camera intrinsics

        NOW ACCEPTS:
        - img_input: str  (path to image file)
        - img_input: np.ndarray  (BGR image / frame from cv2)
        """

        # Support both path and numpy frame
        if isinstance(img_input, np.ndarray):
            img_cv2 = img_input.copy()
            img_path = None
        else:
            img_path = str(img_input)
            img_cv2 = cv2.imread(img_path)
            if img_cv2 is None:
                raise ValueError(f"[ERROR] Cannot read image file: {img_path}")

        img_h, img_w, _ = img_cv2.shape
        cam_int = self.get_cam_intrinsics(img_cv2)

        # Run detector
        det_out = self.detector(img_cv2)
        det_instances = det_out['instances']
        valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
        boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
        if len(boxes) == 0:
            msg_target = img_path if img_path is not None else "<ndarray frame>"
            print(f"No humans detected in {msg_target}")
            return None

        bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
        bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

        dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, img_path)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        results = []
        for batch in dataloader:
            batch = recursive_to(batch, self.device)
            with torch.no_grad():
                out_smpl_params, out_cam, focal_length_ = self.model(batch)
            vertices, joints_3d, cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)

            # Render front view (optional)
            renderer = Renderer(
                focal_length=focal_length_[0],
                img_w=img_w,
                img_h=img_h,
                faces=self.smpl_model.faces,
                same_mesh_color=True
            )
            pred_vertices_array = (vertices + cam_trans.unsqueeze(1)).detach().cpu().numpy()
            rendered_img = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_cv2.copy())
            renderer.delete()

            results.append({
                'rendered_img': rendered_img,
                'vertices': vertices.detach().cpu(),
                'joints_3d': joints_3d.detach().cpu(),
                'cam_trans': cam_trans.detach().cpu(),
                'cam_int': cam_int
            })

        return results[0]  # return first human instance

    def run_single_frame(self, frame_bgr):
        """
        FULL SMPL extraction for a single BGR frame.

        Returns a dictionary with:
            - vertices  (6890, 3)
            - joints3d  (J, 3)
            - pose      (24, 3) axis-angle (currently None placeholder)
            - betas     (NUM_BETAS,)
            - transl    (3,)
            - cam_int   (3, 3)
        """
        img_cv2 = frame_bgr
        img_h, img_w, _ = img_cv2.shape
        cam_int = self.get_cam_intrinsics(img_cv2)

        det_out = self.detector(img_cv2)
        det_instances = det_out['instances']
        valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
        boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()

        if len(boxes) == 0:
            return None

        bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
        bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

        dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, None)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        for batch in dataloader:
            batch = recursive_to(batch, self.device)

            with torch.no_grad():
                out_smpl_params, out_cam, focal_length_ = self.model(batch)

            vertices, joints_3d, cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)

            vertices_np = vertices[0].detach().cpu().numpy()
            joints_np = joints_3d[0].detach().cpu().numpy()
            transl_np = cam_trans[0].detach().cpu().numpy()
            betas_np = out_smpl_params["betas"][0].detach().cpu().numpy()

            # Pose is actually in rotation matrices in your model; left as None placeholder
            pose_aa = None

            return {
                "vertices": vertices_np,
                "joints3d": joints_np,
                "pose": pose_aa,
                "betas": betas_np,
                "transl": transl_np,
                "cam_int": cam_int,
            }

        return None

    def estimate_video_vertices(self, video_path, frame_stride=1, max_frames=None):
        """
        Process a video and return per-frame SMPL predictions.

        Args:
            video_path (str): Path to the input video.
            frame_stride (int): Use every Nth frame (for speed).
            max_frames (int or None): Optional cap on number of processed frames.

        Returns:
            list[dict] or None:
                [
                    {
                        "vertices": (6890,3),
                        "joints3d": (J,3),
                        "pose": ...,
                        "betas": ...,
                        "transl": ...,
                        "cam_int": (3,3),
                    },
                    ...
                ]
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Could not open video: {video_path}")
            return None

        results = []
        frame_idx = 0
        processed = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % frame_stride != 0:
                continue

            pred = self.run_single_frame(frame)
            if pred is not None:
                results.append(pred)
                processed += 1

            if max_frames is not None and processed >= max_frames:
                break

        cap.release()

        if len(results) == 0:
            print(f"⚠️ No vertices extracted from video {video_path}")
            return None

        return results
