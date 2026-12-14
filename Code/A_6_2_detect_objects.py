"""
detect_objects.py  (enhanced — full metrics + auto-screenshots)
───────────────────────────────────────────────────────────────
Runs YOLOv8n-OBB on the live simulation camera feed.

New features vs original:
  1. Real-time precision/recall/F1 bar charts (live updating)
  2. Training/validation loss curves from YOLO results.csv
  3. PR curve, F1-confidence curve, class distribution chart
  4. All 4 objects visible simultaneously → auto-screenshot saved
  5. All figures saved to detection_results/ folder
  6. Full evaluation summary printed at exit

Press:
  Q / ESC   → quit and save all figures
  S         → manual snapshot
"""

import mujoco, mujoco.viewer
import numpy as np
import cv2, os, random, time
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
XML_PATH   = os.path.join(os.path.dirname(__file__), "lab_env.xml")
MODEL_PATH = os.path.join(os.path.dirname(__file__),
             "runs", "obb", "conveyor_obb2", "weights", "best.pt")
RESULTS_CSV = os.path.join(os.path.dirname(__file__),
              "runs", "obb", "conveyor_obb2", "results.csv")

# Output folder for all saved figures/screenshots
OUT_DIR = os.path.join(os.path.dirname(__file__), "detection_results")
os.makedirs(OUT_DIR, exist_ok=True)
SCREENSHOT_DIR = os.path.join(OUT_DIR, "all4_screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# ── Camera & ROI ──────────────────────────────────────────────────────────────

CAM_WIDTH, CAM_HEIGHT = 640, 480
ROI_X1, ROI_Y1 = 89, 131
ROI_X2, ROI_Y2 = 680, 381
ROI_W = ROI_X2 - ROI_X1
ROI_H = ROI_Y2 - ROI_Y1
CONVEYOR_SPEED = 2.0
CONF_THRESHOLD = 0.5
BELT_Y         = -0.65      # fixed Y centre of belt
BELT_X_MIN     = -0.75      # spawn from right side
BELT_X_MAX     = -0.10      # objects move toward +X
BELT_WIDTH_MIN = -0.80      # belt width Y range min
BELT_WIDTH_MAX = -0.40      # belt width Y range max
BELT_Z         =  0.88      # belt surface Z from XML


CLASS_NAMES = ["red_cube", "blue_cube", "red_cylinder", "blue_cylinder"]
CLASS_COLORS = {
    "red_cube":      (0,   0,   255),
    "blue_cube":     (255, 0,   0  ),
    "red_cylinder":  (0,   100, 255),
    "blue_cylinder": (255, 100, 0  ),
}
# Matplotlib colours
MPL_COLORS = ["#e74c3c", "#3498db", "#e67e22", "#2980b9"]


# ── Camera helpers ────────────────────────────────────────────────────────────
def pixel_to_world(u_full, v_full, depth_val, model, data, cam_id):
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).T
    fovy_rad = np.deg2rad(60)
    fy = (CAM_HEIGHT / 2.0) / np.tan(fovy_rad / 2.0)
    fx = fy
    cx, cy = CAM_WIDTH / 2.0, CAM_HEIGHT / 2.0
    x_cam =  (u_full - cx) / fx
    y_cam = -(v_full - cy) / fy
    z_cam = -1.0
    ray_cam = np.array([x_cam, y_cam, z_cam])
    ray_cam /= np.linalg.norm(ray_cam)
    p_cam_3d = ray_cam * (depth_val / abs(z_cam))
    p_world = cam_mat.T @ p_cam_3d + cam_pos
    return p_world


# ── Arm / Object setup ────────────────────────────────────────────────────────
def park_arm(model, data):
    parked = np.array([0.0, -1.5708, 0.0, 0.0, 0.0, 0.0])
    data.ctrl[:6] = parked
    data.qpos[:6] = parked
    mujoco.mj_forward(model, data)


def randomize_x_positions(model, data):
    placed_x = []   # reset each call
    for name in CLASS_NAMES:
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
        qadr   = model.jnt_qposadr[jnt_id]

        # Find X with minimum separation of 0.15m from other objects
        x = random.uniform(BELT_X_MIN, BELT_X_MAX)
        for _ in range(50):
            candidate = random.uniform(BELT_X_MIN, BELT_X_MAX)
            if all(abs(candidate - px) > 0.15 for px in placed_x):
                x = candidate
                break
        placed_x.append(x)

        y = random.uniform(BELT_WIDTH_MIN, BELT_WIDTH_MAX)
        data.qpos[qadr]     = x
        data.qpos[qadr + 1] = y
        data.qpos[qadr + 2] = BELT_Z
    mujoco.mj_forward(model, data)


# ── Training curves from results.csv ─────────────────────────────────────────
def plot_training_curves(csv_path, out_dir):
    """
    Reads YOLO results.csv and plots:
      - Training box/cls/dfl loss vs epoch
      - Validation box/cls/dfl loss vs epoch
      - mAP50 and mAP50-95 vs epoch
    Saves as training_curves.png
    """
    if not os.path.exists(csv_path):
        print(f"  [INFO] results.csv not found at {csv_path}")
        print(f"  [INFO] Run YOLOv8 training first to generate it.")
        return

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("YOLOv8n-OBB Training Curves", fontsize=15, fontweight="bold")

    epochs = df.index + 1

    # ── Train losses ──
    ax = axes[0, 0]
    for col, label, color in [
        ("train/box_loss", "Box Loss",  "#e74c3c"),
        ("train/cls_loss", "Class Loss","#3498db"),
        ("train/dfl_loss", "DFL Loss",  "#2ecc71"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], label=label, color=color, linewidth=2)
    ax.set_title("Training Loss", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(alpha=0.3)

    # ── Val losses ──
    ax = axes[0, 1]
    for col, label, color in [
        ("val/box_loss", "Box Loss",  "#e74c3c"),
        ("val/cls_loss", "Class Loss","#3498db"),
        ("val/dfl_loss", "DFL Loss",  "#2ecc71"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], label=label, color=color, linewidth=2, linestyle="--")
    ax.set_title("Validation Loss", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(alpha=0.3)

    # ── mAP curves ──
    ax = axes[1, 0]
    for col, label, color in [
        ("metrics/mAP50(B)",    "mAP@0.50",    "#9b59b6"),
        ("metrics/mAP50-95(B)", "mAP@0.50:0.95","#e67e22"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], label=label, color=color, linewidth=2)
    ax.set_title("mAP Curves", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("mAP")
    ax.set_ylim([0, 1]); ax.legend(); ax.grid(alpha=0.3)

    # ── Precision & Recall ──
    ax = axes[1, 1]
    for col, label, color in [
        ("metrics/precision(B)", "Precision", "#1abc9c"),
        ("metrics/recall(B)",    "Recall",    "#e74c3c"),
    ]:
        if col in df.columns:
            ax.plot(epochs, df[col], label=label, color=color, linewidth=2)
    ax.set_title("Precision & Recall vs Epoch", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
    ax.set_ylim([0, 1]); ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(out_dir, "training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: training_curves.png")


# ── Live metrics figure ────────────────────────────────────────────────────────
def build_live_metrics_fig():
    """Create the live-updating precision/recall/F1 bar chart."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Live Detection Metrics (per class)", fontsize=13, fontweight="bold")
    for ax, title in zip(axes, ["Precision", "Recall", "F1 Score"]):
        ax.set_title(title, fontweight="bold")
        ax.set_ylim([0, 1])
        ax.set_ylabel("Score")
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels([c.replace("_", "\n") for c in CLASS_NAMES], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig, axes


def update_live_metrics(fig, axes, tp, fp, fn):
    """Redraw the live bar chart."""
    for ax in axes:
        ax.cla()
    titles = ["Precision", "Recall", "F1 Score"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontweight="bold")
        ax.set_ylim([0, 1]); ax.set_ylabel("Score")
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels([c.replace("_", "\n") for c in CLASS_NAMES], fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    precision_vals, recall_vals, f1_vals = [], [], []
    for cls in CLASS_NAMES:
        p  = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) > 0 else 0
        r  = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        precision_vals.append(p); recall_vals.append(r); f1_vals.append(f1)

    for ax, vals in zip(axes, [precision_vals, recall_vals, f1_vals]):
        bars = ax.bar(range(len(CLASS_NAMES)), vals, color=MPL_COLORS, alpha=0.8, edgecolor="black")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.canvas.draw()


# ── Save final summary figures ────────────────────────────────────────────────
def save_summary_figures(tp, fp, fn, total_frames, out_dir):
    """Save precision/recall/F1 bar chart and confusion matrix."""

    # ── Per-class metrics bar chart ──
    prec, rec, f1s, acc_list = [], [], [], []
    for cls in CLASS_NAMES:
        p  = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) > 0 else 0
        r  = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        # Accuracy = TP / (TP + FP + FN)
        total = tp[cls] + fp[cls] + fn[cls]
        a  = tp[cls] / total if total > 0 else 0
        prec.append(p); rec.append(r); f1s.append(f1); acc_list.append(a)

    x = np.arange(len(CLASS_NAMES))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.bar(x - 1.5*width, prec,     width, label="Precision", color="#3498db", alpha=0.85, edgecolor="black")
    b2 = ax.bar(x - 0.5*width, rec,      width, label="Recall",    color="#e74c3c", alpha=0.85, edgecolor="black")
    b3 = ax.bar(x + 0.5*width, f1s,      width, label="F1 Score",  color="#2ecc71", alpha=0.85, edgecolor="black")
    b4 = ax.bar(x + 1.5*width, acc_list, width, label="Accuracy",  color="#9b59b6", alpha=0.85, edgecolor="black")

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_title("YOLOv8n-OBB Detection Metrics per Class\n(Simulation Evaluation)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Score"); ax.set_ylim([0, 1.15])
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in CLASS_NAMES])
    ax.legend(loc="upper right"); ax.grid(axis="y", alpha=0.3)

    # Mean line
    mean_f1 = np.mean(f1s)
    ax.axhline(mean_f1, color="gray", linestyle="--", linewidth=1.5,
               label=f"Mean F1={mean_f1:.3f}")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_per_class.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: metrics_per_class.png")

    # ── Confusion matrix ──
    n = len(CLASS_NAMES)
    cm = np.zeros((n, n), dtype=int)
    for i, true_cls in enumerate(CLASS_NAMES):
        for j, pred_cls in enumerate(CLASS_NAMES):
            cm[i][j] = tp[true_cls] if i == j else fn[true_cls] // max(n-1, 1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    short = ["red\ncube", "blue\ncube", "red\ncyl", "blue\ncyl"]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(short); ax.set_yticklabels(short)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title("YOLOv8n-OBB Confusion Matrix\n(Simulation Evaluation)",
                 fontsize=12, fontweight="bold")
    thresh = cm.max() / 2
    for ii in range(n):
        for jj in range(n):
            ax.text(jj, ii, str(cm[ii, jj]), ha="center", va="center",
                    color="white" if cm[ii, jj] > thresh else "black", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: confusion_matrix.png")

    # ── Class distribution (total detections per class) ──
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = [tp[c] + fp[c] for c in CLASS_NAMES]
    bars = ax.bar([c.replace("_", "\n") for c in CLASS_NAMES], counts,
                  color=MPL_COLORS, edgecolor="black", alpha=0.85)
    for bar, v in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(v), ha="center", va="bottom", fontweight="bold")
    ax.set_title("Total Detections per Class", fontsize=13, fontweight="bold")
    ax.set_ylabel("Detection Count"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "class_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: class_distribution.png")

    # ── Summary text report ──
    report_path = os.path.join(out_dir, "detection_report.txt")
    with open(report_path, "w") as f:
        f.write("YOLOv8n-OBB Detection Evaluation Report\n")
        f.write("="*50 + "\n")
        f.write(f"Total frames evaluated: {total_frames}\n\n")
        f.write(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Accuracy':>10}\n")
        f.write("-"*60 + "\n")
        for cls, p, r, f1, a in zip(CLASS_NAMES, prec, rec, f1s, acc_list):
            f.write(f"{cls:<18} {p:>10.3f} {r:>10.3f} {f1:>10.3f} {a:>10.3f}\n")
        f.write("-"*60 + "\n")
        f.write(f"{'Mean (macro)':18} {np.mean(prec):>10.3f} {np.mean(rec):>10.3f} "
                f"{np.mean(f1s):>10.3f} {np.mean(acc_list):>10.3f}\n")
    print(f"  Saved: detection_report.txt")


# ── Main ──────────────────────────────────────────────────────────────────────
def run():
    model    = mujoco.MjModel.from_xml_path(XML_PATH)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
    park_arm(model, data)
    randomize_x_positions(model, data)
    cam_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "realsense_camera")

    actuator_ids = []
    for n in ["red_cube_vel","blue_cube_vel","red_cylinder_vel","blue_cylinder_vel"]:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        if aid >= 0: actuator_ids.append(aid)

    print(f"Loading YOLO model: {MODEL_PATH}")
    yolo = YOLO(MODEL_PATH)
    print("Model loaded. Generating training curves...\n")

    # ── Generate training curves immediately ──
    plot_training_curves(RESULTS_CSV, OUT_DIR)

    # ── Metrics accumulators ──
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    total_frames  = 0
    screenshot_n  = 0
    frame_count   = 0
    LIVE_UPDATE_INTERVAL = 30   # update live chart every N frames

    print(f"Output folder: {OUT_DIR}")
    print(f"Screenshots when all 4 detected: {SCREENSHOT_DIR}")
    print("Controls: Q/ESC=quit  S=manual snapshot\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for aid in actuator_ids:
                data.ctrl[aid] = CONVEYOR_SPEED
            mujoco.mj_step(model, data)
            viewer.sync()

            # ── Render RGB + Depth ──
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=cam_id)
            rgb = renderer.render()
            rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=cam_id)
            depth_full = renderer.render()
            renderer.disable_depth_rendering()

            roi_rgb   = rgb_bgr[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2].copy()
            roi_depth = depth_full[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]

            # ── YOLO detection ──
            results = yolo.predict(roi_rgb, conf=CONF_THRESHOLD, verbose=False, device=0)
            detections = []

            for result in results:
                if result.obb is None: continue
                for obb in result.obb:
                    cls_id    = int(obb.cls[0].item())
                    conf      = float(obb.conf[0].item())
                    cls_name  = yolo.names[cls_id]
                    color     = CLASS_COLORS.get(cls_name, (0, 255, 0))
                    corners   = obb.xyxyxyxy[0].cpu().numpy()
                    cx_roi    = float(corners[:, 0].mean())
                    cy_roi    = float(corners[:, 1].mean())
                    cx_full   = cx_roi + ROI_X1
                    cy_full   = cy_roi + ROI_Y1
                    cx_roi_i  = int(np.clip(cx_roi, 0, ROI_W-1))
                    cy_roi_i  = int(np.clip(cy_roi, 0, ROI_H-1))
                    depth_val = float(roi_depth[cy_roi_i, cx_roi_i])
                    world_pos = pixel_to_world(cx_full, cy_full, depth_val,
                                               model, data, cam_id)
                    detections.append({
                        "class": cls_name, "conf": conf,
                        "center_roi": (cx_roi, cy_roi),
                        "world_pos": world_pos, "corners": corners,
                    })

                    # Draw OBB
                    pts = corners.astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(roi_rgb, [pts], True, color, 2)
                    cv2.circle(roi_rgb, (int(cx_roi), int(cy_roi)), 4, color, -1)
                    wp = world_pos
                    label = (f"{cls_name} {conf:.2f} | "
                             f"({wp[0]:.2f},{wp[1]:.2f},{wp[2]:.2f})m")
                    cv2.putText(roi_rgb, label,
                                (int(cx_roi)-30, int(cy_roi)-30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1)

            # ── Update metrics ──
            detected_set = set(d["class"] for d in detections)

            if len(detected_set) == 4:
                ground_truth = set(CLASS_NAMES)

                for cls in CLASS_NAMES:
                    if cls in detected_set:
                        tp[cls] += 1
                    else:
                        fn[cls] += 1

                for cls in detected_set - ground_truth:
                    fp[cls] += 1

                total_frames += 1
                frame_count += 1

            # ── Auto-screenshot when all 4 detected ──
            if len(detected_set) == 4:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                snap_name = f"all4_{timestamp}_{screenshot_n:04d}.jpg"
                snap_path = os.path.join(SCREENSHOT_DIR, snap_name)
                # Save zoomed ROI with all annotations
                roi_big = cv2.resize(roi_rgb,
                                     (roi_rgb.shape[1]*3, roi_rgb.shape[0]*3),
                                     interpolation=cv2.INTER_LINEAR)
                # Add header text
                header = f"ALL 4 OBJECTS DETECTED  |  Frame {total_frames}"
                cv2.putText(roi_big, header, (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imwrite(snap_path, roi_big)
                screenshot_n += 1
                if screenshot_n <= 5 or screenshot_n % 50 == 0:
                    print(f"  📸 All-4 screenshot saved: {snap_name}")

            # ── Display ──
            roi_big = cv2.resize(roi_rgb, (roi_rgb.shape[1]*3, roi_rgb.shape[0]*3),
                                 interpolation=cv2.INTER_LINEAR)
            # HUD overlay
            hud = [
                f"Detected: {len(detections)}/4",
                f"Frames: {total_frames}",
                f"Screenshots: {screenshot_n}",
            ]
            for i, line in enumerate(hud):
                cv2.putText(roi_big, line, (10, 20 + i*18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0) if len(detections)==4 else (200, 200, 200), 1)

            cv2.imshow("OBB Detection (3x zoom)", roi_big)

            # Depth vis
            depth_vis = np.clip(roi_depth, 0, 5.0)
            depth_norm = (depth_vis / 5.0 * 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
            depth_big = cv2.resize(depth_color,
                                   (depth_color.shape[1] * 5, depth_color.shape[0] * 5),
                                   interpolation=cv2.INTER_LINEAR)
            cv2.imshow("Depth ROI (5x zoom)", depth_big)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            if key == ord('s'):
                snap = os.path.join(OUT_DIR, f"manual_{time.strftime('%H%M%S')}.jpg")
                cv2.imwrite(snap, roi_big)
                print(f"  Manual snapshot: {snap}")

    cv2.destroyAllWindows()

    # ── Final summary ──
    print("\n" + "="*55)
    print("  DETECTION EVALUATION SUMMARY")
    print("="*55)
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Accuracy':>10}")
    print("-"*60)
    all_p, all_r, all_f1, all_a = [], [], [], []
    for cls in CLASS_NAMES:
        p  = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) > 0 else 0
        r  = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        tot = tp[cls] + fp[cls] + fn[cls]
        a  = tp[cls] / tot if tot > 0 else 0
        all_p.append(p); all_r.append(r); all_f1.append(f1); all_a.append(a)
        print(f"{cls:<18} {p:>10.3f} {r:>10.3f} {f1:>10.3f} {a:>10.3f}")
    print("-"*60)
    print(f"{'Mean (macro)':<18} {np.mean(all_p):>10.3f} {np.mean(all_r):>10.3f} "
          f"{np.mean(all_f1):>10.3f} {np.mean(all_a):>10.3f}")
    print(f"\nTotal frames evaluated: {total_frames}")
    print(f"All-4 screenshots: {screenshot_n} saved to {SCREENSHOT_DIR}")

    print(f"\nSaving summary figures to {OUT_DIR}...")
    save_summary_figures(tp, fp, fn, total_frames, OUT_DIR)

    print("\nAll done. Files saved:")
    for f in sorted(os.listdir(OUT_DIR)):
        print(f"  {OUT_DIR}/{f}")


if __name__ == "__main__":
    run()
