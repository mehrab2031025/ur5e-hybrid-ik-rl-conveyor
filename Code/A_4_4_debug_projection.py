"""
debug_projection.py  — verbose version
"""
import mujoco
import numpy as np
import cv2
import os

XML_PATH   = os.path.join(os.path.dirname(__file__), "lab_env.xml")
CAM_WIDTH  = 640
CAM_HEIGHT = 480
ROI_X1, ROI_Y1 = 32,   153
ROI_X2, ROI_Y2 = 517, 300
OBJ_HALF = 0.03

CLASSES = {
    "red_cube":      (0,   255,   0),
    "blue_cube":     (255, 165,   0),
    "red_cylinder":  (0,   255, 255),
    "blue_cylinder": (255,   0, 255),
}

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

def run():
    model    = mujoco.MjModel.from_xml_path(XML_PATH)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
    park_arm(model, data)  # ← ADD THIS LINE HERE
    cam_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "realsense_camera")
    mujoco.mj_forward(model, data)

    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=cam_id)
    rgb = renderer.render()
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    print(f"\nCamera ID : {cam_id}")
    print(f"cam_xpos  : {data.cam_xpos[cam_id]}")
    print(f"cam_xmat  :\n{data.cam_xmat[cam_id].reshape(3,3)}\n")

    for obj_name, color in CLASSES.items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
        pos     = data.xpos[body_id].copy()
        print(f"\n── {obj_name}  world_pos={np.round(pos,3)}")

        px = world_to_pixel(pos, model, data, cam_id)
        
        if px is None:
            print("   !! BEHIND CAMERA — skipped")
            continue

        u, v = px
        print(f"   center pixel  u={u:.1f}  v={v:.1f}")
        print(f"   inside image? {0<=u<CAM_WIDTH and 0<=v<CAM_HEIGHT}")
        print(f"   inside ROI?   {ROI_X1<=u<=ROI_X2 and ROI_Y1<=v<=ROI_Y2}")

        # Draw center dot on full image
        cv2.circle(img, (int(u), int(v)), 8, color, -1)
        cv2.putText(img, obj_name[:6], (int(u)+10, int(v)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # Project 4 corners
        mat = data.xmat[body_id].reshape(3,3)
        corners_local = [[ OBJ_HALF,  OBJ_HALF, 0],
                         [-OBJ_HALF,  OBJ_HALF, 0],
                         [-OBJ_HALF, -OBJ_HALF, 0],
                         [ OBJ_HALF, -OBJ_HALF, 0]]
        corner_pixels = []
        for cl in corners_local:
            cw = (mat @ np.array(cl)) + pos
            cp = world_to_pixel(cw, model, data, cam_id)
            if cp is not None:
                corner_pixels.append((int(cp[0]), int(cp[1])))
                print(f"   corner {np.round(cl,3)} -> pixel ({cp[0]:.1f}, {cp[1]:.1f})")

        if len(corner_pixels) == 4:
            for j in range(4):
                cv2.line(img, corner_pixels[j], corner_pixels[(j+1)%4], color, 2)
            print(f"   ✓ Drew bounding box")
        else:
            print(f"   ✗ Only {len(corner_pixels)}/4 corners visible")

    # Draw ROI
    cv2.rectangle(img, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0,255,0), 2)
    cv2.putText(img, "ROI", (ROI_X1+5, ROI_Y1-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("Full image - projected objects", img)
    roi     = img[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    roi_big = cv2.resize(roi, (roi.shape[1]*3, roi.shape[0]*3),
                         interpolation=cv2.INTER_NEAREST)
    cv2.imshow("ROI crop (3x zoom)", roi_big)

    print("\nPress any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()
