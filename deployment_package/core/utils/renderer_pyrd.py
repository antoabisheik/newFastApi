import os
import trimesh
import pyrender
import numpy as np
import colorsys
import cv2

# Important for headless / server environments
os.environ["PYOPENGL_PLATFORM"] = "egl"


class Renderer(object):
    def __init__(
        self,
        focal_length=600,
        img_w=512,
        img_h=512,
        faces=None,
        same_mesh_color=False,
    ):
        self.renderer = pyrender.OffscreenRenderer(
            viewport_width=img_w,
            viewport_height=img_h,
            point_size=1.0,
        )
        self.camera_center = [img_w // 2, img_h // 2]
        self.focal_length = focal_length
        self.faces = faces
        self.same_mesh_color = same_mesh_color

    def render_front_view(
        self,
        verts,
        bg_img_rgb=None,
        bg_color=(1.0, 1.0, 1.0, 1.0),
    ):
        """
        Render front view of SMPL mesh(es)

        Args:
            verts: array of shape (N, V, 3)
            bg_img_rgb: background image (H, W, 3)
        """

        # Create scene
        scene = pyrender.Scene(
            bg_color=bg_color,
            ambient_light=np.ones(3) * 0.0,
        )

        # Camera (at origin)
        camera = pyrender.camera.IntrinsicsCamera(
            fx=self.focal_length,
            fy=self.focal_length,
            cx=self.camera_center[0],
            cy=self.camera_center[1],
        )
        scene.add(camera, pose=np.eye(4))

        # Lighting
        light = pyrender.DirectionalLight(
            color=[1.0, 1.0, 1.0],
            intensity=3.0,
        )

        light_pose = trimesh.transformations.rotation_matrix(
            np.radians(-45), [1, 0, 0]
        )
        scene.add(light, pose=light_pose)

        light_pose = trimesh.transformations.rotation_matrix(
            np.radians(45), [0, 1, 0]
        )
        scene.add(light, pose=light_pose)

        # Flip X axis (SMPL → camera)
        rot = trimesh.transformations.rotation_matrix(
            np.radians(180), [1, 0, 0]
        )

        num_people = len(verts)

        for n in range(num_people):
            mesh = trimesh.Trimesh(verts[n], self.faces)
            mesh.apply_transform(rot)

            if self.same_mesh_color:
                mesh_color = colorsys.hsv_to_rgb(1.0, 0.6, 1.0)
            else:
                mesh_color = colorsys.hsv_to_rgb(
                    float(n) / max(num_people, 1), 0.6, 1.0
                )

            material = pyrender.MetallicRoughnessMaterial(
                metallicFactor=0.2,
                alphaMode="OPAQUE",
                baseColorFactor=mesh_color,
            )

            mesh = pyrender.Mesh.from_trimesh(
                mesh,
                material=material,
                wireframe=False,
            )

            scene.add(mesh, name=f"mesh_{n}")

        # Render scene
        color_rgba, depth_map = self.renderer.render(
            scene,
            flags=pyrender.RenderFlags.RGBA,
        )

        color_rgb = color_rgba[:, :, :3]

        if bg_img_rgb is None:
            return color_rgb

        # ---------- NumPy-safe blending (FIXED) ----------
        valid_mask = (depth_map > 0).astype(np.float32)[:, :, None]
        visible_weight = 0.9

        output_img = (
            color_rgb * valid_mask * visible_weight
            + bg_img_rgb * (1.0 - valid_mask)
            + bg_img_rgb * valid_mask * (1.0 - visible_weight)
        )

        return output_img

    def render_side_view(self, verts):
        """
        Render side view (rotated by 270 degrees around Y-axis)
        """
        centroid = verts.mean(axis=(0, 1))
        centroid[:2] = 0

        around_y = cv2.Rodrigues(
            np.array([0.0, np.radians(270.0), 0.0])
        )[0][np.newaxis, ...]

        verts_side = np.matmul((verts - centroid), around_y) + centroid
        verts_side[:, :, 2] += 1.0

        return self.render_front_view(verts_side)

    def delete(self):
        """
        Must be called before destroying / recreating renderer
        """
        self.renderer.delete()
