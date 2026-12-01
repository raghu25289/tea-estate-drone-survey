"""Detect discoloration independently in Gazebo RGB frames and fuse in estate coordinates."""
from itertools import combinations
import json
from math import tan
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
GRID_STEP = 2.0
MIN_PATCH_AREA = 450
GOLD = "#ffd670"
INK = "#1b2e28"


def detect(frame, pose, hfov):
    frame_height, frame_width = frame.shape[:2]
    x, y, z = pose
    scale = 2 * z * tan(hfov / 2) / frame_width
    b, g, r = np.moveaxis(frame.astype(np.float32) / 255, -1, 0)
    greenness = (g - r) / np.maximum(g + r, .01)
    # Keep crop-like pixels. Brown soil and road pixels have low or negative greenness.
    crop = ((greenness > .06) & (g > 1.28*b)).astype(np.float32)
    support = cv2.blur(crop, (25, 25))
    local_score = cv2.blur(crop*greenness, (25, 25)) / np.maximum(support, .001)
    valid = support > .36
    valid[:20] = valid[-20:] = False
    valid[:, :20] = valid[:, -20:] = False
    scores = local_score[valid]
    if not scores.size:
        raise ValueError("No crop-like image support. Check the camera frame and lighting.")
    baseline = float(np.median(scores))
    median_deviation = np.median(abs(scores - baseline))
    threshold = baseline - max(.043, 5 * float(median_deviation))
    mask = (valid & (local_score < threshold)).astype(np.uint8)
    for mode, size in ((cv2.MORPH_CLOSE, 13), (cv2.MORPH_OPEN, 9)):
        mask = cv2.morphologyEx(mask, mode, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    enough = np.where(stats[1:, cv2.CC_STAT_AREA] * scale**2 >= MIN_PATCH_AREA)[0] + 1
    mask = np.isin(labels, enough).astype(np.uint8)
    patches = []
    for label in enough:
        u, v = centers[label]
        patches.append({
            "center_east_north_m": [x+(u-(frame_width-1)/2)*scale, y-(v-(frame_height-1)/2)*scale],
            "area_m2": float(stats[label, cv2.CC_STAT_AREA] * scale**2),
            "rgb_greenness": float(np.median(local_score[labels == label])),
        })
    return {"image": frame, "mask": mask, "pose": pose, "scale": scale,
            "baseline_rgb_greenness": baseline, "detection_threshold": threshold,
            "patches": patches}


def survey(path, calibration):
    results = {}
    for name, pose in calibration["cameras"].items():
        frame = cv2.imread(str(path / "frames" / f"{name}.ppm"))
        if frame is None or tuple(frame.shape[1::-1]) != tuple(calibration["image_size_px"]):
            raise ValueError(f"Missing or mis-sized {name} frame in {path}")
        results[name] = detect(frame, pose, calibration["horizontal_fov_rad"])
    return results


def project(results, gx, gy):
    masks = []
    for data in results.values():
        h, w = data["mask"].shape
        x, y, _ = data["pose"]
        u = (gx-x) / data["scale"] + (w-1)/2
        v = (y-gy) / data["scale"] + (h-1)/2
        masks.append(cv2.remap(data["mask"], u.astype(np.float32), v.astype(np.float32),
                               cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0)
    return np.stack(masks)


def outline(axis, x, y, mask):
    axis.contour(x, y, mask, levels=[.5], colors="#203429", linewidths=3.4)
    axis.contour(x, y, mask, levels=[.5], colors=GOLD, linewidths=1.8)


def render(results, consensus, gx, gy, result):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    fig = plt.figure(figsize=(14.5, 8.5), facecolor="#f3f4ee")
    grid = fig.add_gridspec(2, 3, width_ratios=[1.7, 1, 1],
                           left=.066, right=.975, bottom=.122, top=.815, wspace=.15, hspace=.22)
    estate = fig.add_subplot(grid[:, 0])
    texture = cv2.imread(str(ROOT / "survey" / "estate-texture.png"))
    estate.imshow(cv2.cvtColor(texture, cv2.COLOR_BGR2RGB), extent=(-500, 500, -400, 400))
    if consensus.any():
        estate.contourf(gx, gy, consensus, levels=[.5, 1.5], colors=[GOLD], alpha=.31)
        outline(estate, gx, gy, consensus)
    for name, data in results.items():
        x, y, _ = data["pose"]
        marker = "".join(word[0] for word in name.replace("west", " west").replace("east", " east").split()).upper()
        estate.scatter(x, y, s=60, marker="D", facecolors="#f2f7ed",
                       edgecolors="#14372c", linewidths=1.4, zorder=5)
        estate.text(x+18, y+14, marker, color="#fcfff9", size=9, weight="bold",
                    bbox={"facecolor": "#18342bdd", "boxstyle": "round,pad=.24", "edgecolor": "none"})
    east, north = result["consensus"]["center_east_north_m"]
    estate.annotate(f"Shared patch\n{east:.0f} m east, {abs(north):.0f} m south",
                    xy=(east, north), xytext=(180, -235), color=INK, weight="bold",
                    arrowprops={"arrowstyle": "-", "color": GOLD, "lw": 2},
                    bbox={"boxstyle": "round,pad=.5", "facecolor": "#f6f7ed", "edgecolor": "none"})
    estate.set_xlabel("East / west from estate centre (m)")
    estate.set_ylabel("North / south from estate centre (m)")
    estate.set_title("Estate map", loc="left", weight="bold", fontsize=13, color=INK)
    estate.legend(handles=[
        Line2D([], [], linestyle="none", marker="D", markerfacecolor="#f2f7ed",
               markeredgecolor="#14372c", label="Camera position"),
        Line2D([], [], color=GOLD, lw=2.4, label="All four camera detections")],
        loc="upper left", frameon=True, facecolor="#f5f7ef", edgecolor="none", fontsize=9)
    estate.annotate("N", xy=(449, 358), xytext=(449, 260), color="#f5f7ef", ha="center",
                    arrowprops={"arrowstyle": "->", "color": "#f5f7ef", "lw": 1.45}, fontweight="bold")
    for spine in estate.spines.values():
        spine.set_visible(False)

    for index, (name, data) in enumerate(results.items()):
        axis = fig.add_subplot(grid[index//2, index%2+1])
        axis.imshow(cv2.cvtColor(data["image"], cv2.COLOR_BGR2RGB))
        px, py = np.meshgrid(np.arange(data["mask"].shape[1]), np.arange(data["mask"].shape[0]))
        if data["mask"].any():
            outline(axis, px, py, data["mask"])
        axis.set_title(f"{name.title()} drone", loc="left", fontsize=12, weight="bold", color=INK)
        axis.set_axis_off()
    agreement = result["fleet"]["cameras_agreeing"]
    area = result["consensus"]["area_m2"] / 10_000
    control = result["validation"]["healthy_control_detections"]
    fig.text(.066, .948, "Tea estate survey", color="#426057", fontsize=12, weight="bold")
    fig.text(.066, .888, f"{agreement} camera views confirm the same discoloured patch",
             color=INK, fontsize=24, weight="bold")
    fig.text(.066, .844, f"80-hectare simulated estate   •   {area:.2f} ha confirmed patch   •   {control}/4 healthy control views flagged",
             color="#426057", fontsize=11)
    fig.text(.066, .041, "Gazebo RGB captures at four fixed survey positions. Outlines show the independent detections. Map coordinates use the estate centre as the origin.",
             color="#426057", fontsize=9)
    fig.savefig(ROOT / "tea-estate-confirmation.png", dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    calibration = json.loads((ROOT / "survey" / "camera_calibration.json").read_text())
    results = survey(ROOT / "survey", calibration)
    control = survey(ROOT / "healthy-control", calibration)
    width, height = calibration["estate_size_m"]
    east = np.arange(-width/2 + GRID_STEP/2, width/2, GRID_STEP)
    north = np.arange(height/2 - GRID_STEP/2, -height/2, -GRID_STEP)
    gx, gy = np.meshgrid(east, north)
    projected = project(results, gx, gy)
    consensus = np.all(projected, axis=0)
    if not consensus.any():
        raise RuntimeError("Four-view confirmation failed. The projected detections did not overlap.")
    overlap = [
        np.count_nonzero(a & b) / np.count_nonzero(a | b)
        for a, b in combinations(projected, 2)
    ]
    centers = np.array([data["patches"][0]["center_east_north_m"] for data in results.values()])
    spread = max(float(np.linalg.norm(a-b)) for a, b in combinations(centers, 2))
    # Load simulation truth only after the four image results have been fused.
    truth_image = cv2.imread(str(ROOT / "survey" / "simulation-truth.png"), cv2.IMREAD_GRAYSCALE)
    truth = cv2.resize(truth_image, consensus.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
    intersection = np.count_nonzero(consensus & truth)
    summary = {
        "estate": {"width_m": width, "height_m": height, "area_ha": width*height/10_000},
        "fleet": {"cameras_agreeing": int(sum(mask.any() for mask in projected)),
                  "max_centroid_separation_m": spread, "minimum_pairwise_iou": min(overlap)},
        "consensus": {"center_east_north_m": [float(gx[consensus].mean()), float(gy[consensus].mean())],
                      "area_m2": int(np.count_nonzero(consensus)) * GRID_STEP**2},
        "validation": {"simulation_truth_area_m2": int(np.count_nonzero(truth)) * GRID_STEP**2,
                       "consensus_vs_truth_iou": intersection / np.count_nonzero(consensus | truth),
                       "healthy_control_detections": sum(bool(v["patches"]) for v in control.values())},
        "views": {name: {key: value for key, value in data.items() if key not in ("image", "mask")}
                  for name, data in results.items()},
    }
    render(results, consensus, gx, gy, summary)
    output = json.dumps(summary, indent=2) + "\n"
    (ROOT / "results.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
