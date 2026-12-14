import mujoco
import mujoco.viewer
import numpy as np
import cv2
import os

XML_PATH = os.path.join(os.path.dirname(__file__), "lab_env.xml")

# Camera render resolution
CAM_WIDTH  = 640
CAM_HEIGHT = 480
CONVEYOR_SPEED = -2.0

# ─────────────────────────────────────────────
# ROI COORDINATES — adjust these to your needs
# Format: (x_start, y_start, x_end, y_end)
# These are pixel coordinates on the 640x480 image
# ─────────────────────────────────────────────
ROI_X1 = 32
ROI_Y1 = 153
ROI_X2 = 517
ROI_Y2 = 300

# ─────────────────────────────────────────────
# Mouse callback for interactive ROI selection
# ─────────────────────────────────────────────
drawing    = False
ix, iy     = -1, -1
roi_coords = [ROI_X1, ROI_Y1, ROI_X2, ROI_Y2]  # live editable

def mouse_callback(event, x, y, flags, param):
    global drawing, ix, iy, roi_coords
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy  = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            roi_coords[2] = x
            roi_coords[3] = y
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        roi_coords[0] = min(ix, x)
        roi_coords[1] = min(iy, y)
        roi_coords[2] = max(ix, x)
        roi_coords[3] = max(iy, y)
        print(f"\n>>> ROI updated: X1={roi_coords[0]} Y1={roi_coords[1]} "
              f"X2={roi_coords[2]} Y2={roi_coords[3]}")
        print(">>> Copy these values into roi_coords at the top of the script!")

def run():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data  = mujoco.MjData(model)

    # Get actuator IDs
    actuator_names = ["red_cube_vel", "blue_cube_vel",
                      "red_cylinder_vel", "blue_cylinder_vel"]
    actuator_ids = []
    for name in actuator_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid >= 0:
            actuator_ids.append(aid)

    # Get camera ID
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "realsense_camera")

    # Renderer
    renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)

    # OpenCV windows
    cv2.namedWindow("Full RGB - Draw ROI here")
    cv2.setMouseCallback("Full RGB - Draw ROI here", mouse_callback)
    cv2.namedWindow("ROI - RGB")
    cv2.namedWindow("ROI - Depth")

    print("=" * 55)
    print("  ROI CALIBRATION TOOL")
    print("=" * 55)
    print("  LEFT CLICK + DRAG on 'Full RGB' window to set ROI")
    print("  S          -> Save current ROI coords to console")
    print("  R          -> Reset ROI to full image")
    print("  Q / ESC    -> Quit")
    print("=" * 55)
    print(f"  Starting ROI: {roi_coords}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():

            # Drive conveyor
            for aid in actuator_ids:
                data.ctrl[aid] = CONVEYOR_SPEED

            mujoco.mj_step(model, data)
            viewer.sync()

            # ── Render RGB ──
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=cam_id)
            rgb = renderer.render()
            rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # ── Render Depth ──
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=cam_id)
            depth = renderer.render()
            renderer.disable_depth_rendering()

            # ── Draw ROI rectangle on full image ──
            full_display = rgb_bgr.copy()
            x1, y1, x2, y2 = roi_coords
            cv2.rectangle(full_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(full_display,
                        f"ROI: ({x1},{y1}) -> ({x2},{y2})",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(full_display,
                        "Drag to select ROI | S=save | R=reset | Q=quit",
                        (10, CAM_HEIGHT - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("Full RGB - Draw ROI here", full_display)

            # ── Crop ROI (clamp to image bounds) ──
            cx1 = max(0, min(x1, CAM_WIDTH  - 1))
            cy1 = max(0, min(y1, CAM_HEIGHT - 1))
            cx2 = max(0, min(x2, CAM_WIDTH  - 1))
            cy2 = max(0, min(y2, CAM_HEIGHT - 1))

            if cx2 > cx1 and cy2 > cy1:
                roi_rgb   = rgb_bgr[cy1:cy2, cx1:cx2]
                roi_depth = depth[cy1:cy2, cx1:cx2]

                # ── ROI RGB window ──
                cv2.imshow("ROI - RGB", roi_rgb)

                # ── ROI Depth window ──
                depth_clipped = np.clip(roi_depth, 0, 5.0)
                depth_norm    = (depth_clipped / 5.0 * 255).astype(np.uint8)
                depth_color   = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
                # Show pixel dimensions
                h, w = roi_rgb.shape[:2]
                cv2.putText(depth_color, f"Size: {w}x{h}px",
                            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                # Min/max depth in ROI
                valid = depth_clipped[depth_clipped > 0]
                if valid.size > 0:
                    cv2.putText(depth_color,
                                f"Min:{valid.min():.2f}m Max:{valid.max():.2f}m",
                                (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                cv2.imshow("ROI - Depth", depth_color)

            # ── Key handling ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                print("\n" + "=" * 45)
                print("  FINAL ROI COORDINATES:")
                print(f"  ROI_X1 = {roi_coords[0]}")
                print(f"  ROI_Y1 = {roi_coords[1]}")
                print(f"  ROI_X2 = {roi_coords[2]}")
                print(f"  ROI_Y2 = {roi_coords[3]}")
                print("=" * 45)
            elif key == ord('r'):
                roi_coords[:] = [0, 0, CAM_WIDTH, CAM_HEIGHT]
                print("ROI reset to full image")

    cv2.destroyAllWindows()
    print("Exited.")

if __name__ == "__main__":
    run()
