

# import cv2
# import os
# import torch
# import smplx
# import trimesh
# import numpy as np
# from glob import glob
# from torchvision.transforms import Normalize
# from detectron2.config import LazyConfig
# from core.utils.utils_detectron2 import DefaultPredictor_Lazy

# from core.camerahmr_model import CameraHMR
# from core.constants import CHECKPOINT_PATH, CAM_MODEL_CKPT, SMPL_MODEL_PATH, DETECTRON_CKPT, DETECTRON_CFG
# from core.datasets.dataset import Dataset
# from core.utils.renderer_pyrd import Renderer
# from core.utils import recursive_to
# from core.utils.geometry import batch_rot2aa
# from core.cam_model.fl_net import FLNet
# from core.constants import IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD, NUM_BETAS


# def resize_image(img, target_size):
#     height, width = img.shape[:2]
#     aspect_ratio = width / height

#     if aspect_ratio > 1:
#         new_width = target_size
#         new_height = int(target_size / aspect_ratio)
#     else:
#         new_width = int(target_size * aspect_ratio)
#         new_height = target_size

#     resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
#     final_img = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
#     start_x = (target_size - new_width) // 2
#     start_y = (target_size - new_height) // 2
#     final_img[start_y:start_y + new_height, start_x:start_x + new_width] = resized_img

#     return aspect_ratio, final_img


# class HumanMeshEstimator:
#     def __init__(self, smpl_model_path=SMPL_MODEL_PATH, threshold=0.25):
#         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         self.model = self.init_model()
#         self.detector = self.init_detector(threshold)
#         self.cam_model = self.init_cam_model()
#         self.smpl_model = smplx.SMPLLayer(model_path=smpl_model_path, num_betas=NUM_BETAS).to(self.device)
#         self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)

#     def init_cam_model(self):
#         import torch
#         import yacs.config

#         # Allowlist the type used in FLNet checkpoint
#         torch.serialization.add_safe_globals([yacs.config.CfgNode])

#         model = FLNet()
#         checkpoint = torch.load(CAM_MODEL_CKPT, weights_only=False)['state_dict']
#         model.load_state_dict(checkpoint)
#         model.eval()
#         return model

#     def init_model(self):
#         import torch
#         import typing
#         import collections
#         from omegaconf import DictConfig, ListConfig, OmegaConf
#         from omegaconf.base import ContainerMetadata, Metadata
#         from omegaconf.nodes import AnyNode

#         # Allowlist all globals used in CameraHMR checkpoints
#         torch.serialization.add_safe_globals([
#             DictConfig,
#             ListConfig,
#             ContainerMetadata,
#             Metadata,
#             AnyNode,
#             OmegaConf,
#             typing.Any,
#             dict,
#             list,
#             tuple,
#             set,
#             int,
#             float,
#             bool,
#             str,
#             collections.defaultdict,
#             type(None)
#         ])

#         # Load CameraHMR checkpoint safely
#         model = CameraHMR.load_from_checkpoint(
#             CHECKPOINT_PATH, strict=False, weights_only=False
#         )
#         model = model.to(self.device)
#         model.eval()
#         return model

#     def init_detector(self, threshold):
#         detectron2_cfg = LazyConfig.load(str(DETECTRON_CFG))
#         detectron2_cfg.train.init_checkpoint = DETECTRON_CKPT
#         for i in range(3):
#             detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = threshold
#         detector = DefaultPredictor_Lazy(detectron2_cfg)
#         return detector

#     def convert_to_full_img_cam(self, pare_cam, bbox_height, bbox_center, img_w, img_h, focal_length):
#         s, tx, ty = pare_cam[:, 0], pare_cam[:, 1], pare_cam[:, 2]
#         tz = 2.0 * focal_length / (bbox_height * s)
#         cx = 2.0 * (bbox_center[:, 0] - (img_w / 2.0)) / (s * bbox_height)
#         cy = 2.0 * (bbox_center[:, 1] - (img_h / 2.0)) / (s * bbox_height)
#         cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
#         return cam_t

#     def get_output_mesh(self, params, pred_cam, batch):
#         smpl_output = self.smpl_model(**{k: v.float() for k, v in params.items()})
#         pred_keypoints_3d = smpl_output.joints
#         pred_vertices = smpl_output.vertices
#         img_h, img_w = batch['img_size'][0]
#         cam_trans = self.convert_to_full_img_cam(
#             pare_cam=pred_cam,
#             bbox_height=batch['box_size'],
#             bbox_center=batch['box_center'],
#             img_w=img_w,
#             img_h=img_h,
#             focal_length=batch['cam_int'][:, 0, 0]
#         )
#         return pred_vertices, pred_keypoints_3d, cam_trans

#     def get_cam_intrinsics(self, img):
#         img_h, img_w, c = img.shape
#         _, img_full_resized = resize_image(img, IMAGE_SIZE)
#         img_full_resized = np.transpose(img_full_resized.astype('float32'), (2, 0, 1)) / 255.0
#         img_full_resized = self.normalize_img(torch.from_numpy(img_full_resized).float())
#         estimated_fov, _ = self.cam_model(img_full_resized.unsqueeze(0))
#         vfov = estimated_fov[0, 1]
#         fl_h = (img_h / (2 * torch.tan(vfov / 2))).item()
#         cam_int = np.array([[fl_h, 0, img_w / 2], [0, fl_h, img_h / 2], [0, 0, 1]], dtype=np.float32)
#         return cam_int

#     def remove_pelvis_rotation(self, smpl):
#         smpl.body_pose[0][0][:] = np.zeros(3)

#     def process_image(self, img_path, output_img_folder, i):
#         img_cv2 = cv2.imread(str(img_path))
#         fname, img_ext = os.path.splitext(os.path.basename(img_path))
#         overlay_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}{img_ext}')
#         smpl_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}.smpl')
#         mesh_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}.obj')

#         det_out = self.detector(img_cv2)
#         det_instances = det_out['instances']
#         valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
#         boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
#         bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
#         bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

#         cam_int = self.get_cam_intrinsics(img_cv2)
#         dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, img_path)
#         dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=10)

#         for batch in dataloader:
#             batch = recursive_to(batch, self.device)
#             img_h, img_w = batch['img_size'][0]
#             with torch.no_grad():
#                 out_smpl_params, out_cam, focal_length_ = self.model(batch)

#             output_vertices, output_joints, output_cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)
#             mesh = trimesh.Trimesh(output_vertices[0].cpu().numpy(), self.smpl_model.faces, process=False)
#             mesh.export(mesh_fname)

#             focal_length = (focal_length_[0], focal_length_[0])
#             pred_vertices_array = (output_vertices + output_cam_trans.unsqueeze(1)).detach().cpu().numpy()
#             renderer = Renderer(
#                 focal_length=focal_length[0],
#                 img_w=img_w,
#                 img_h=img_h,
#                 faces=self.smpl_model.faces,
#                 same_mesh_color=True
#             )
#             front_view = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_cv2.copy())
#             cv2.imwrite(overlay_fname, front_view)
#             renderer.delete()

#     def run_on_images(self, image_folder, out_folder):
#         if not os.path.exists(out_folder):
#             os.makedirs(out_folder)
#         image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp', '*.tiff', '*.webp']
#         images_list = [image for ext in image_extensions for image in glob(os.path.join(image_folder, ext))]
#         for ind, img_path in enumerate(images_list):
#             self.process_image(img_path, out_folder, ind)

#     def run_single_image(self, img_input):
#         """
#         Process a single image and return:
#         - Rendered mesh image
#         - SMPL vertices
#         - 3D keypoints (joints)
#         - Camera translation
#         - Camera intrinsics

#         NOW ACCEPTS:
#         - img_input: str  (path to image file)
#         - img_input: np.ndarray  (BGR image / frame from cv2)
#         """

#         # ----- NEW: support both path and numpy frame -----
#         if isinstance(img_input, np.ndarray):
#             # Direct frame from cv2 (BGR)
#             img_cv2 = img_input.copy()
#             img_path = None  # optional, only for messages / Dataset
#         else:
#             # Assume string-like path
#             img_path = str(img_input)
#             img_cv2 = cv2.imread(img_path)
#             if img_cv2 is None:
#                 raise ValueError(f"[ERROR] Cannot read image file: {img_path}")
#         # --------------------------------------------------

#         img_h, img_w, _ = img_cv2.shape
#         cam_int = self.get_cam_intrinsics(img_cv2)

#         # Run detector
#         det_out = self.detector(img_cv2)
#         det_instances = det_out['instances']
#         valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
#         boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
#         if len(boxes) == 0:
#             msg_target = img_path if img_path is not None else "<ndarray frame>"
#             print(f"No humans detected in {msg_target}")
#             return None

#         bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
#         bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

#         dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, img_path)
#         dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

#         results = []
#         for batch in dataloader:
#             batch = recursive_to(batch, self.device)
#             with torch.no_grad():
#                 out_smpl_params, out_cam, focal_length_ = self.model(batch)
#             vertices, joints_3d, cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)

#             # Render front view (optional)
#             renderer = Renderer(
#                 focal_length=focal_length_[0],
#                 img_w=img_w,
#                 img_h=img_h,
#                 faces=self.smpl_model.faces,
#                 same_mesh_color=True
#             )
#             pred_vertices_array = (vertices + cam_trans.unsqueeze(1)).detach().cpu().numpy()
#             rendered_img = renderer.render_front_view(pred_vertices_array, bg_img_rgb=img_cv2.copy())
#             renderer.delete()

#             results.append({
#                 'rendered_img': rendered_img,
#                 'vertices': vertices.detach().cpu(),
#                 'joints_3d': joints_3d.detach().cpu(),
#                 'cam_trans': cam_trans.detach().cpu(),
#                 'cam_int': cam_int
#             })

#         return results[0]  # return first human instance

#     # =====================================================================
#     # NEW: frame-level and video-level SMPL extraction for your pipeline
#     # =====================================================================

#     def run_single_frame(self, frame_bgr):
#         """
#         FULL SMPL extraction for a single BGR frame.

#         Returns a dictionary with:
#             - vertices  (6890, 3)
#             - joints3d  (J, 3)
#             - pose      (24, 3) axis-angle (currently None placeholder)
#             - betas     (NUM_BETAS,)
#             - transl    (3,)
#             - cam_int   (3, 3)
#         """
#         img_cv2 = frame_bgr
#         img_h, img_w, _ = img_cv2.shape
#         cam_int = self.get_cam_intrinsics(img_cv2)

#         det_out = self.detector(img_cv2)
#         det_instances = det_out['instances']
#         valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
#         boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()

#         if len(boxes) == 0:
#             return None

#         bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
#         bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

#         dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, None)
#         dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

#         for batch in dataloader:
#             batch = recursive_to(batch, self.device)

#             with torch.no_grad():
#                 out_smpl_params, out_cam, focal_length_ = self.model(batch)

#             vertices, joints_3d, cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)

#             vertices_np = vertices[0].detach().cpu().numpy()
#             joints_np = joints_3d[0].detach().cpu().numpy()
#             transl_np = cam_trans[0].detach().cpu().numpy()
#             betas_np = out_smpl_params["betas"][0].detach().cpu().numpy()

#             # Pose is actually in rotation matrices in your model; left as None placeholder
#             pose_aa = None

#             return {
#                 "vertices": vertices_np,
#                 "joints3d": joints_np,
#                 "pose": pose_aa,
#                 "betas": betas_np,
#                 "transl": transl_np,
#                 "cam_int": cam_int,
#             }

#         return None

#     def estimate_video_vertices(self, video_path, frame_stride=1, max_frames=None):
#         """
#         Process a video and return per-frame SMPL predictions.

#         Args:
#             video_path (str): Path to the input video.
#             frame_stride (int): Use every Nth frame (for speed).
#             max_frames (int or None): Optional cap on number of processed frames.

#         Returns:
#             list[dict] or None:
#                 [
#                     {
#                         "vertices": (6890,3),
#                         "joints3d": (J,3),
#                         "pose": ...,
#                         "betas": ...,
#                         "transl": ...,
#                         "cam_int": (3,3),
#                     },
#                     ...
#                 ]
#         """
#         cap = cv2.VideoCapture(video_path)
#         if not cap.isOpened():
#             print(f"❌ Could not open video: {video_path}")
#             return None

#         results = []
#         frame_idx = 0
#         processed = 0

#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break

#             frame_idx += 1
#             if frame_idx % frame_stride != 0:
#                 continue

#             pred = self.run_single_frame(frame)
#             if pred is not None:
#                 results.append(pred)
#                 processed += 1

#             if max_frames is not None and processed >= max_frames:
#                 break

#         cap.release()

#         if len(results) == 0:
#             print(f"⚠️ No vertices extracted from video {video_path}")
#             return None

#         return results





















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
from core.constants import CHECKPOINT_PATH, CAM_MODEL_CKPT, SMPL_MODEL_PATH, DETECTRON_CKPT, DETECTRON_CFG
from core.datasets.dataset import Dataset
from core.utils.renderer_pyrd import Renderer
from core.utils import recursive_to
from core.utils.geometry import batch_rot2aa
from core.cam_model.fl_net import FLNet
from core.constants import IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD, NUM_BETAS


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


class HumanMeshEstimator:
    def __init__(self, smpl_model_path=SMPL_MODEL_PATH, threshold=0.25):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.init_model()
        self.detector = self.init_detector(threshold)
        self.cam_model = self.init_cam_model()
        self.smpl_model = smplx.SMPLLayer(model_path=smpl_model_path, num_betas=NUM_BETAS).to(self.device)
        self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)

    def init_cam_model(self):
        import torch
        import yacs.config

        # Allowlist the type used in FLNet checkpoint
        torch.serialization.add_safe_globals([yacs.config.CfgNode])

        model = FLNet()
        checkpoint = torch.load(CAM_MODEL_CKPT, weights_only=False)['state_dict']
        model.load_state_dict(checkpoint)
        model.eval()
        return model

    def init_model(self):
        import torch
        import typing
        import collections
        from omegaconf import DictConfig, ListConfig, OmegaConf
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import AnyNode

        # Allowlist all globals used in CameraHMR checkpoints
        torch.serialization.add_safe_globals([
            DictConfig,
            ListConfig,
            ContainerMetadata,
            Metadata,
            AnyNode,
            OmegaConf,
            typing.Any,
            dict,
            list,
            tuple,
            set,
            int,
            float,
            bool,
            str,
            collections.defaultdict,
            type(None)
        ])

        # Load CameraHMR checkpoint safely
        model = CameraHMR.load_from_checkpoint(
            CHECKPOINT_PATH, strict=False, weights_only=False
        )
        model = model.to(self.device)
        model.eval()
        return model

    def init_detector(self, threshold):
        """Initialize Detectron2 detector (optional - returns None if not available)"""
        if not DETECTRON2_AVAILABLE or LazyConfig is None:
            print("   ⚠️  Detectron2 detector not initialized (not available)")
            return None

        try:
            detectron2_cfg = LazyConfig.load(str(DETECTRON_CFG))
            detectron2_cfg.train.init_checkpoint = DETECTRON_CKPT
            for i in range(3):
                detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = threshold
            detector = DefaultPredictor_Lazy(detectron2_cfg)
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

        # ----- NEW: support both path and numpy frame -----
        if isinstance(img_input, np.ndarray):
            # Direct frame from cv2 (BGR)
            img_cv2 = img_input.copy()
            img_path = None  # optional, only for messages / Dataset
        else:
            # Assume string-like path
            img_path = str(img_input)
            img_cv2 = cv2.imread(img_path)
            if img_cv2 is None:
                raise ValueError(f"[ERROR] Cannot read image file: {img_path}")
        # --------------------------------------------------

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

    # =====================================================================
    # NEW: frame-level and video-level SMPL extraction with timing
    # =====================================================================

    def run_single_frame_with_timing(self, frame_bgr):
        """
        FULL SMPL extraction for a single BGR frame WITH TIMING for each stage.

        Returns a dictionary with:
            - vertices  (6890, 3)
            - joints3d  (J, 3)
            - pose      (24, 3) axis-angle (currently None placeholder)
            - betas     (NUM_BETAS,)
            - transl    (3,)
            - cam_int   (3, 3)
            - timings   (dict with timing for each stage)
        """
        import time
        
        timings = {}
        
        # Camera intrinsics estimation
        t_start = time.time()
        img_cv2 = frame_bgr
        img_h, img_w, _ = img_cv2.shape
        cam_int = self.get_cam_intrinsics(img_cv2)
        timings['cam_intrinsics'] = time.time() - t_start

        # Detectron2 person detection
        t_start = time.time()
        det_out = self.detector(img_cv2)
        det_instances = det_out['instances']
        valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
        boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
        timings['detectron2_detection'] = time.time() - t_start

        if len(boxes) == 0:
            return None

        # Bounding box processing
        t_start = time.time()
        bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
        bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0
        timings['bbox_processing'] = time.time() - t_start

        # Dataset creation and dataloader
        t_start = time.time()
        dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, None)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        timings['dataset_creation'] = time.time() - t_start

        for batch in dataloader:
            # Batch preparation
            t_start = time.time()
            batch = recursive_to(batch, self.device)
            timings['batch_preparation'] = time.time() - t_start

            # CameraHMR forward pass (SMPL parameter regression)
            t_start = time.time()
            with torch.no_grad():
                out_smpl_params, out_cam, focal_length_ = self.model(batch)
            timings['camerahmr_forward'] = time.time() - t_start

            # SMPL mesh generation
            t_start = time.time()
            vertices, joints_3d, cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)
            timings['smpl_mesh_generation'] = time.time() - t_start

            # Extract numpy arrays
            t_start = time.time()
            vertices_np = vertices[0].detach().cpu().numpy()
            joints_np = joints_3d[0].detach().cpu().numpy()
            transl_np = cam_trans[0].detach().cpu().numpy()
            betas_np = out_smpl_params["betas"][0].detach().cpu().numpy()
            timings['numpy_conversion'] = time.time() - t_start

            # Pose is actually in rotation matrices in your model; left as None placeholder
            pose_aa = None

            return {
                "vertices": vertices_np,
                "joints3d": joints_np,
                "pose": pose_aa,
                "betas": betas_np,
                "transl": transl_np,
                "cam_int": cam_int,
                "timings": timings
            }

        return None

    def run_single_frame(self, frame_bgr):
        """
        FULL SMPL extraction for a single BGR frame (without timing).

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























# import cv2
# import os
# import torch
# import smplx
# import trimesh
# import numpy as np
# from glob import glob
# from torchvision.transforms import Normalize
# from ultralytics import YOLO

# from core.camerahmr_model import CameraHMR
# from core.constants import CHECKPOINT_PATH, CAM_MODEL_CKPT, SMPL_MODEL_PATH
# from core.datasets.dataset import Dataset
# from core.utils.renderer_pyrd import Renderer
# from core.utils import recursive_to
# from core.cam_model.fl_net import FLNet
# from core.constants import IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD, NUM_BETAS

# def resize_image(img, target_size):
#     height, width = img.shape[:2]
#     aspect_ratio = width / height

#     if aspect_ratio > 1:
#         new_width = target_size
#         new_height = int(target_size / aspect_ratio)
#     else:
#         new_width = int(target_size * aspect_ratio)
#         new_height = target_size

#     resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
#     final_img = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
#     start_x = (target_size - new_width) // 2
#     start_y = (target_size - new_height) // 2
#     final_img[start_y:start_y + new_height, start_x:start_x + new_width] = resized_img

#     return aspect_ratio, final_img

# class HumanMeshEstimator:
#     def __init__(self, smpl_model_path=SMPL_MODEL_PATH, threshold=0.25, yolo_model='yolov8n.pt'):
#         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         self.model = self.init_model()
#         self.detector = self.init_yolo_detector(yolo_model, threshold)
#         self.cam_model = self.init_cam_model()
#         self.smpl_model = smplx.SMPLLayer(model_path=smpl_model_path, num_betas=NUM_BETAS).to(self.device)
#         self.normalize_img = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
#         self.threshold = threshold

#     def init_yolo_detector(self, model_name, threshold):
#         """
#         Initialize YOLO detector
#         model_name options: 'yolov8n.pt' (fastest), 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'
#         """
#         model = YOLO(model_name)
#         model.to(self.device)
#         return model

#     def detect_persons_batch(self, images, conf_threshold=None):
#         """
#         Batch process images with YOLO
#         Args:
#             images: List of cv2 images or single image
#             conf_threshold: confidence threshold (uses self.threshold if None)
#         Returns:
#             List of bounding boxes for each image
#         """
#         if conf_threshold is None:
#             conf_threshold = self.threshold
        
#         # Ensure images is a list
#         if not isinstance(images, list):
#             images = [images]
        
#         # Run batched inference
#         results = self.detector.predict(
#             images,
#             conf=conf_threshold,
#             classes=[0],  # Only detect persons (class 0 in COCO)
#             verbose=False,
#             device=self.device,
#             batch=len(images)  # Batch size
#         )
        
#         all_boxes = []
#         for result in results:
#             boxes = result.boxes
#             if len(boxes) > 0:
#                 # Get boxes in xyxy format
#                 xyxy_boxes = boxes.xyxy.cpu().numpy()
#                 all_boxes.append(xyxy_boxes)
#             else:
#                 all_boxes.append(np.array([]))
        
#         return all_boxes

#     def init_cam_model(self):
#         import torch
#         import yacs.config

#         # Allowlist the type used in FLNet checkpoint
#         torch.serialization.add_safe_globals([yacs.config.CfgNode])

#         model = FLNet()
#         checkpoint = torch.load(CAM_MODEL_CKPT, weights_only=False)['state_dict']
#         model.load_state_dict(checkpoint)
#         model.eval()
#         return model

#     def init_model(self):
#         import torch
#         import typing
#         import collections
#         from omegaconf import DictConfig, ListConfig, OmegaConf
#         from omegaconf.base import ContainerMetadata, Metadata
#         from omegaconf.nodes import AnyNode

#         # Allowlist all globals used in CameraHMR checkpoints
#         torch.serialization.add_safe_globals([
#             DictConfig,
#             ListConfig,
#             ContainerMetadata,
#             Metadata,
#             AnyNode,
#             OmegaConf,
#             typing.Any,
#             dict,
#             list,
#             tuple,
#             set,
#             int,
#             float,
#             bool,
#             str,
#             collections.defaultdict,
#             type(None)
#         ])

#         # Load CameraHMR checkpoint safely
#         model = CameraHMR.load_from_checkpoint(
#             CHECKPOINT_PATH, strict=False, weights_only=False
#         )
#         model = model.to(self.device)
#         model.eval()
#         return model

#     def convert_to_full_img_cam(self, pare_cam, bbox_height, bbox_center, img_w, img_h, focal_length):
#         s, tx, ty = pare_cam[:, 0], pare_cam[:, 1], pare_cam[:, 2]
#         tz = 2.0 * focal_length / (bbox_height * s)
#         cx = 2.0 * (bbox_center[:, 0] - (img_w / 2.0)) / (s * bbox_height)
#         cy = 2.0 * (bbox_center[:, 1] - (img_h / 2.0)) / (s * bbox_height)
#         cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
#         return cam_t

#     def get_output_mesh(self, params, pred_cam, batch):
#         smpl_output = self.smpl_model(**{k: v.float() for k, v in params.items()})
#         pred_keypoints_3d = smpl_output.joints
#         pred_vertices = smpl_output.vertices
#         img_h, img_w = batch['img_size'][0]
#         cam_trans = self.convert_to_full_img_cam(
#             pare_cam=pred_cam,
#             bbox_height=batch['box_size'],
#             bbox_center=batch['box_center'],
#             img_w=img_w,
#             img_h=img_h,
#             focal_length=batch['cam_int'][:, 0, 0]
#         )
#         return pred_vertices, pred_keypoints_3d, cam_trans

#     def get_cam_intrinsics(self, img):
#         img_h, img_w, c = img.shape
#         _, img_full_resized = resize_image(img, IMAGE_SIZE)
#         img_full_resized = np.transpose(img_full_resized.astype('float32'), (2, 0, 1)) / 255.0
#         img_full_resized = self.normalize_img(torch.from_numpy(img_full_resized).float())
#         estimated_fov, _ = self.cam_model(img_full_resized.unsqueeze(0))
#         vfov = estimated_fov[0, 1]
#         fl_h = (img_h / (2 * torch.tan(vfov / 2))).item()
#         cam_int = np.array([[fl_h, 0, img_w / 2], [0, fl_h, img_h / 2], [0, 0, 1]], dtype=np.float32)
#         return cam_int

#     def remove_pelvis_rotation(self, smpl):
#         smpl.body_pose[0][0][:] = np.zeros(3)

#     def process_image(self, img_path, output_img_folder, i):
#         img_cv2 = cv2.imread(str(img_path))
#         fname, img_ext = os.path.splitext(os.path.basename(img_path))
#         overlay_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}{img_ext}')
#         smpl_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}.smpl')
#         mesh_fname = os.path.join(output_img_folder, f'{fname}_{i:06d}.obj')

#         # Use YOLO for detection
#         boxes_list = self.detect_persons_batch([img_cv2], conf_threshold=0.5)
#         boxes = boxes_list[0]
        
#         if len(boxes) == 0:
#             print(f"No persons detected in {img_path}")
#             return

#         bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
#         bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

#         cam_int = self.get_cam_intrinsics(img_cv2)
#         dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, img_path)
#         dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=10)

#         for batch in dataloader:
#             batch = recursive_to(batch, self.device)
#             img_h, img_w = batch['img_size'][0]
#             with torch.no_grad():
#                 out_smpl_params, out_cam, focal_length_ = self.model(batch)

#             output_vertices, output_joints, output_cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)
#             mesh = trimesh.Trimesh(output_vertices[0].cpu().numpy(), self.smpl_model.faces, process=False)
#             mesh.export(mesh_fname)

#     def run_on_images(self, image_folder, out_folder):
#         if not os.path.exists(out_folder):
#             os.makedirs(out_folder)
#         image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp', '*.tiff', '*.webp']
#         images_list = [image for ext in image_extensions for image in glob(os.path.join(image_folder, ext))]
#         for ind, img_path in enumerate(images_list):
#             self.process_image(img_path, out_folder, ind)

#     def run_single_image(self, img_path):
#         """
#         Process a single image and return:
#         - SMPL vertices
#         - 3D keypoints (joints)
#         - Camera translation
#         """
#         img_cv2 = cv2.imread(str(img_path))
#         img_h, img_w, _ = img_cv2.shape
#         cam_int = self.get_cam_intrinsics(img_cv2)

#         # Use YOLO for detection
#         boxes_list = self.detect_persons_batch([img_cv2], conf_threshold=0.5)
#         boxes = boxes_list[0]
        
#         if len(boxes) == 0:
#             print(f"No humans detected in {img_path}")
#             return None

#         bbox_scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
#         bbox_center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

#         dataset = Dataset(img_cv2, bbox_center, bbox_scale, cam_int, False, img_path)
#         dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

#         results = []
#         for batch in dataloader:
#             batch = recursive_to(batch, self.device)
#             with torch.no_grad():
#                 out_smpl_params, out_cam, focal_length_ = self.model(batch)
#             vertices, joints_3d, cam_trans = self.get_output_mesh(out_smpl_params, out_cam, batch)

#             results.append({
#                 'vertices': vertices.detach().cpu(),
#                 'joints_3d': joints_3d.detach().cpu(),
#                 'cam_trans': cam_trans.detach().cpu(),
#                 'cam_int': cam_int
#             })

#         return results[0]  # return first human instance
