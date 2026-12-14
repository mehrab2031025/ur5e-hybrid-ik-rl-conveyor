"""
dataset_generator.py
────────────────────
Auto-generates a YOLOv8n-OBB training dataset from MuJoCo simulation.

For each frame it:
  1. Randomizes object positions/rotations on the belt
  2. Renders the ROI crop from the depth camera
  3. Projects each object's 3D bounding box into 2D image coords
  4. Writes YOLO OBB label files  (class cx cy w h angle)

Output structure:
  dataset/
    images/train/   *.jpg
    images/val/     *.jpg
    labels/train/   *.txt
    labels/val/     *.txt
    dataset.yaml

Class IDs:
  0 = red_cube
  1 = blue_cube
  2 = red_cylinder
  3 = blue_cylinder
"""

import mujoco
import numpy as np
import cv2
import os
import random
import shutil
import yaml

# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
XML_PATH       = os.path.join(os.path.dirname(__file__), "lab_env.xml")
OUTPUT_DIR     = os.path.join(os.path.dirname(__file__), "dataset")

TOTAL_IMAGES   = 600        # total frames to generate
VAL_SPLIT      = 0.2        # 20% validation
CAM_WIDTH      = 640
CAM_HEIGHT     = 480

# Your calibrated ROI
ROI_X1, ROI_Y1 = 130,   170
ROI_X2, ROI_Y2 = 522, 390
ROI_W = ROI_X2 - ROI_X1    # 628
ROI_H = ROI_Y2 - ROI_Y1    # 125

# Belt bounds for random placement (world coords)
BELT_Y         = -0.65      # fixed Y centre of belt
BELT_X_MIN     = -0.70      # spawn from right side
BELT_X_MAX     = 0.15      # objects move toward +X
BELT_WIDTH_MIN = -0.80      # belt width Y range min
BELT_WIDTH_MAX = -0.40      # belt width Y range max
BELT_Z         =  0.88      # belt surface Z from XML
# Object half-sizes (MuJoCo geom sizes)
OBJ_HALF       = 0.03       # cubes and cylinders both 0.03

# Class definitions
CLASSES = {
    "red_cube":      0,
    "blue_cube":     1,
    "red_cylinder":  2,
    "blue_cylinder": 3,
}

# Which objects are boxes vs cylinders (affects OBB shape)
IS_CYLINDER = {"red_cube": False, "blue_cube": False,
               "red_cylinder": True, "blue_cylinder": True}

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def setup_dirs():
    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)


def write_yaml():
    cfg = {
        "path":  os.path.abspath(OUTPUT_DIR),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(CLASSES),
        "names": {v: k for k, v in CLASSES.items()},
    }
    with open(os.path.join(OUTPUT_DIR, "dataset.yaml"), "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    print(f"Wrote dataset.yaml")


def world_to_pixel(xyz_world, model, data, cam_id):
    """
    Project a 3D world point to pixel coordinates using MuJoCo camera.
    MuJoCo cam_xmat is stored as [right|up|-forward] as ROW vectors (world->cam).
    The correct transform is: p_cam = cam_xmat.T @ p_world  (cam_xmat transposed).
    Camera looks along -Z of its own frame, so depth = -p_cam[2].
    """
    cam_pos = data.cam_xpos[cam_id].copy()
    # Transpose: cam_xmat rows are camera axes in world frame
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).T

    p_world = np.array(xyz_world) - cam_pos
    p_cam   = cam_mat @ p_world

    depth = -p_cam[2]   # camera looks along -Z
    if depth <= 0:
        return None

    fovy_rad = np.deg2rad(60)
    fy = (CAM_HEIGHT / 2.0) / np.tan(fovy_rad / 2.0)
    fx = fy
    cx = CAM_WIDTH  / 2.0
    cy = CAM_HEIGHT / 2.0

    u = fx * (p_cam[0] / depth) + cx
    v = cy - fy * (p_cam[1] / depth)
    return (u, v)

def get_obb_corners_world(body_id, model, data, is_cylinder):
    """
    Get the 4 bottom-face corners of the object's OBB in world coords.
    For cylinders we use the bounding square of the circle.
    """
    pos  = data.xpos[body_id].copy()       # world position
    mat  = data.xmat[body_id].reshape(3,3) # world rotation matrix
    h    = OBJ_HALF

    if is_cylinder:
        # Cylinder: treat as square bounding box (radius=h in x,y)
        local_corners = np.array([
            [ h,  h, 0],
            [-h,  h, 0],
            [-h, -h, 0],
            [ h, -h, 0],
        ])
    else:
        # Box
        local_corners = np.array([
            [ h,  h, 0],
            [-h,  h, 0],
            [-h, -h, 0],
            [ h, -h, 0],
        ])

    # Rotate to world frame
    world_corners = [(mat @ c) + pos for c in local_corners]
    return world_corners


def corners_to_roi_pixels(corners_world, model, data, cam_id):
    """Project world corners to ROI pixel coords."""
    roi_corners = []
    for c in corners_world:
        px = world_to_pixel(c, model, data, cam_id)
        if px is None:
            return None
        # Shift to ROI coords
        u = px[0] - ROI_X1
        v = px[1] - ROI_Y1
        roi_corners.append((u, v))
    return roi_corners


def corners_to_yolo_obb(corners_roi):
    """
    Convert 4 corner pixel coords to YOLOv8-OBB format:
    8 normalized corner coordinates: x1 y1 x2 y2 x3 y3 x4 y4
    All values normalized to [0,1] relative to ROI size.
    Order: top-left, top-right, bottom-right, bottom-left (clockwise).
    """
    pts = np.array(corners_roi, dtype=np.float32)

    # Get rotated rect and its 4 ordered corners
    rect    = cv2.minAreaRect(pts)
    corners = cv2.boxPoints(rect)  # shape (4,2), ordered clockwise

    # Normalize to ROI dimensions
    corners[:, 0] /= ROI_W
    corners[:, 1] /= ROI_H

    # Flatten: x1 y1 x2 y2 x3 y3 x4 y4
    return corners.flatten()


def is_visible_in_roi(corners_roi):
    """Check if at least 2 corners are inside the ROI."""
    inside = 0
    for (u, v) in corners_roi:
        if 0 <= u <= ROI_W and 0 <= v <= ROI_H:
            inside += 1
    return inside >= 2


def randomize_objects(model, data):
    """
    Randomly place objects on the belt with random yaw rotations.
    Ensures no two objects overlap (checked in 2D, x AND y together).
    """
    obj_names = list(CLASSES.keys())

    # Minimum center-to-center distance to avoid meshing.
    # Diagonal half-reach of a square (h*sqrt(2)) for each object, doubled,
    # plus a safety margin so OBBs never touch/overlap.
    MIN_DIST = OBJ_HALF * 2 * np.sqrt(2) * 1.3   # ~0.11 with OBJ_HALF=0.03

    placed_xy = []  # reset every frame (this was the bug: it was module-level)

    for name in obj_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        jnt_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
        qadr    = model.jnt_qposadr[jnt_id]

        # Random yaw rotation (quaternion)
        yaw  = random.uniform(0, 2 * np.pi)
        quat = np.array([np.cos(yaw/2), 0, 0, np.sin(yaw/2)])  # rotation around Z

        # Random (x, y) position on belt, rejection-sampled against every
        # object already placed THIS frame (both axes checked together).
        for attempt in range(200):
            x = random.uniform(BELT_X_MIN, BELT_X_MAX)
            y = random.uniform(BELT_WIDTH_MIN, BELT_WIDTH_MAX)
            if all(np.hypot(x - px, y - py) > MIN_DIST for px, py in placed_xy):
                break
        # else: after 200 failed attempts, fall back to the last sampled
        # (x, y) rather than looping forever — rare with only 4 objects.

        placed_xy.append((x, y))

        data.qpos[qadr:qadr + 3] = [x, y, BELT_Z]
        data.qpos[qadr+3:qadr+7] = quat

    # Forward kinematics to update xpos/xmat
    mujoco.mj_forward(model, data)


# ─────────────────────────────────────────────
# MAIN GENERATOR
# ─────────────────────────────────────────────

# ── Set arm to out-of-view pose (shoulder pointing straight down) ──
def park_arm(model, data):
    """
    Drive the UR5e to a pose where the arm hangs below the table,
    completely out of the camera's field of view.

    Joint order in ctrl[]:
      0: shoulder_pan   →  0.0      (face toward belt)
      1: shoulder_lift  → -1.5708   (upper arm points straight DOWN)
      2: elbow          →  0.0      (forearm inline with upper arm)
      3: wrist_1        →  0.0
      4: wrist_2        →  0.0
      5: wrist_3        →  0.0
    """
    parked = np.array([0.0, -1.5708, 0.0, 0.0, 0.0, 0.0])
    data.ctrl[:6] = parked
    data.qpos[:6] = parked  # also set qpos directly for instant effect
    mujoco.mj_forward(model, data)

def generate():
    setup_dirs()
    write_yaml()

    model    = mujoco.MjModel.from_xml_path(XML_PATH)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)

    park_arm(model, data)  # ← ADD THIS LINE HERE

    cam_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "realsense_camera")

    n_train  = int(TOTAL_IMAGES * (1 - VAL_SPLIT))
    n_val    = TOTAL_IMAGES - n_train

    print(f"Generating {n_train} train + {n_val} val images...")
    print(f"ROI: ({ROI_X1},{ROI_Y1}) -> ({ROI_X2},{ROI_Y2})  [{ROI_W}x{ROI_H}]")

    img_count = 0

    for split, count in [("train", n_train), ("val", n_val)]:
        print(f"\n── {split.upper()} ──")

        for i in range(count):
            # Randomize scene
            randomize_objects(model, data)

            # Render RGB
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=cam_id)
            rgb     = renderer.render()
            rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # Crop ROI
            roi_img = rgb_bgr[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]

            # Build label lines
            label_lines = []
            for obj_name, class_id in CLASSES.items():
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_name)

                corners_w   = get_obb_corners_world(body_id, model, data,
                                                     IS_CYLINDER[obj_name])
                corners_roi = corners_to_roi_pixels(corners_w, model, data, cam_id)

                if corners_roi is None:
                    continue
                if not is_visible_in_roi(corners_roi):
                    continue

                coords = corners_to_yolo_obb(corners_roi)
                # Skip degenerate boxes (check all coords in range)
                if not all(0 <= c <= 1 for c in coords):
                    # Clamp instead of skip for partially visible objects
                    coords = np.clip(coords, 0, 1)
                coord_str = " ".join(f"{c:.6f}" for c in coords)
                label_lines.append(f"{class_id} {coord_str}")

            # Save image + label
            fname = f"{img_count:06d}"
            img_path = os.path.join(OUTPUT_DIR, "images", split, f"{fname}.jpg")
            lbl_path = os.path.join(OUTPUT_DIR, "labels", split, f"{fname}.txt")

            cv2.imwrite(img_path, roi_img)
            with open(lbl_path, "w") as f:
                f.write("\n".join(label_lines))

            img_count += 1

            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{count} done  ({len(label_lines)} objects labeled)")

    print(f"\n✓ Dataset complete: {img_count} images in '{OUTPUT_DIR}'")
    print(f"  Train: {n_train}  |  Val: {n_val}")
    print(f"\nNext step — train YOLOv8n-OBB:")
    print(f"  pip install ultralytics")
    print(f"  yolo obb train data=dataset/dataset.yaml model=yolov8n-obb.pt epochs=100 imgsz=640")


if __name__ == "__main__":
    generate()
