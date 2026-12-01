"""Receive synchronized Gazebo streams and serve a stitched survey clip and twin."""
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import GRID_STEP, detect, project

CONFIG = json.loads((HERE.parent / "survey/camera_calibration.json").read_text())
CAMERAS = CONFIG["cameras"]
SOURCE_SIZE = CONFIG["image_size_px"]
PIXEL_M = .5
CLIP_LENGTH = 12
STAMP_SKEW_LIMIT_NS = 20_000_000
READINGS = {}
LOCK = threading.Condition()
FILES = {
    "twin.json": "application/json",
    "orthomosaic.png": "image/png",
    "patch-mask.png": "image/png",
    "stitched-patch.mp4": "video/mp4",
    "clip-timing.json": "application/json",
    "tea-estate-ai-inputs.zip": "application/zip",
}


def encode(extension, frame):
    ok, output = cv2.imencode(extension, frame)
    if not ok:
        raise RuntimeError(f"Could not encode {extension}")
    return output.tobytes()


def write_atomic(name, content):
    target = HERE / name
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_bytes(content)
    temp.replace(target)


def ground_grid():
    w, h = SOURCE_SIZE
    focal = w / (2 * math.tan(CONFIG["horizontal_fov_rad"] / 2))
    west = max(x - (w-1) * z / (2*focal) for x, y, z in CAMERAS.values())
    east = min(x + (w-1) * z / (2*focal) for x, y, z in CAMERAS.values())
    south = max(y - (h-1) * z / (2*focal) for x, y, z in CAMERAS.values())
    north = min(y + (h-1) * z / (2*focal) for x, y, z in CAMERAS.values())
    west, south = (math.ceil(v / PIXEL_M) * PIXEL_M for v in (west, south))
    east, north = (math.floor(v / PIXEL_M) * PIXEL_M for v in (east, north))
    # Even pixel dimensions are required for H.264 yuv420p.
    east -= ((round((east-west) / PIXEL_M) % 2) * PIXEL_M)
    south += ((round((north-south) / PIXEL_M) % 2) * PIXEL_M)
    gx, gy = np.meshgrid(np.arange(west + PIXEL_M/2, east, PIXEL_M, dtype=np.float32),
                         np.arange(north - PIXEL_M/2, south, -PIXEL_M, dtype=np.float32))
    return (west, south, east, north), gx, gy


BOUNDS, X, Y = ground_grid()
WEST, SOUTH, EAST, NORTH = BOUNDS
ESTATE_W, ESTATE_H = CONFIG["estate_size_m"]
AREA_X, AREA_Y = np.meshgrid(
    np.arange(-ESTATE_W/2 + GRID_STEP/2, ESTATE_W/2, GRID_STEP, dtype=np.float32),
    np.arange(ESTATE_H/2 - GRID_STEP/2, -ESTATE_H/2, -GRID_STEP, dtype=np.float32))
MAPS = {}
for name, (x, y, z) in CAMERAS.items():
    width, height = SOURCE_SIZE
    scale = 2*z*math.tan(CONFIG["horizontal_fov_rad"]/2)/width
    u = (X-x)/scale + (width-1)/2
    v = (y-Y)/scale + (height-1)/2
    border = np.minimum.reduce([u, v, width-1-u, height-1-v])
    MAPS[name] = (u, v, np.maximum(1, np.minimum(border, 100)))


def stitch(frames):
    pixels = np.zeros((*X.shape, 3), dtype=np.float32)
    weights = np.zeros(X.shape, dtype=np.float32)
    for name, image in frames.items():
        u, v, weight = MAPS[name]
        pixels += cv2.remap(image, u, v, cv2.INTER_LINEAR).astype(np.float32) * weight[..., None]
        weights += weight
    return np.rint(pixels / weights[..., None]).astype(np.uint8)


def reconstruct(frames, stamps):
    views = {name: detect(image, CAMERAS[name], CONFIG["horizontal_fov_rad"]) for name, image in frames.items()}
    votes = project(views, X, Y).sum(axis=0)
    mask = (votes == len(CAMERAS)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    footprint = []
    if contours:
        contour = max(contours, key=cv2.contourArea)
        boundary = cv2.approxPolyDP(contour, 1.4, True).reshape(-1, 2)
        footprint = [[float(X[row, col]), float(Y[row, col])] for col, row in boundary]
        if footprint:
            footprint.append(footprint[0])
    area_grid = np.all(project(views, AREA_X, AREA_Y), axis=0)
    center = [float(a[area_grid].mean()) for a in (AREA_X, AREA_Y)] if area_grid.any() else None
    mosaic = stitch(frames)
    annotated = mosaic.copy()
    cv2.drawContours(annotated, contours, -1, (22, 32, 22), 4, cv2.LINE_AA)
    cv2.drawContours(annotated, contours, -1, (101, 215, 255), 2, cv2.LINE_AA)
    stamp_s = round(max(stamps.values()) / 1e9, 3)
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 34), (27, 35, 24), -1)
    label = "4 camera views | sim " + format(stamp_s, ".2f") + " s"
    cv2.putText(annotated, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX,
                .57, (231, 241, 236), 1, cv2.LINE_AA)
    twin = {
        "schema_version": "1.0",
        "source": "gazebo_simulated_rgb",
        "geometry": "2.5D planar orthomosaic using calibrated camera poses and known flat terrain",
        "coordinate_frame": {"origin": "estate centre", "axes": ["east", "north", "up"], "units": "m",
                             "ground_height_m": 0, "physical_georeference": None},
        "sim_time_s": stamp_s,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sync": {"max_sim_time_skew_ms": (max(stamps.values())-min(stamps.values()))/1e6,
                 "max_allowed_skew_ms": STAMP_SKEW_LIMIT_NS/1e6},
        "patch": {"status": "confirmed" if center else "not_detected",
                  "label": "visible_canopy_discolouration",
                  "causal_diagnosis": None, "supporting_views": len(CAMERAS) if center else 0,
                  "area_m2": float(area_grid.sum()*GRID_STEP**2), "area_grid_cell_m": GRID_STEP,
                  "center_east_north_m": center, "footprint_ring_east_north_m": footprint},
        "raster": {"width_px": mosaic.shape[1], "height_px": mosaic.shape[0], "metres_per_pixel": PIXEL_M,
                   "west_south_east_north_m": BOUNDS, "row_direction": "south",
                   "pixel_0_0_center_east_north_m": [WEST + PIXEL_M/2, NORTH - PIXEL_M/2]},
        "assets": {"orthomosaic": "orthomosaic.png", "pixel_mask": "patch-mask.png", "clip": "stitched-patch.mp4",
                   "clip_timing": "clip-timing.json"},
        "observations": {name: {"camera_east_north_up_m": CAMERAS[name], "sim_timestamp_ns": stamps[name],
                                "topic": f"/tea_survey/{name}/rgb",
                                "patches": views[name]["patches"]} for name in CAMERAS},
    }
    return twin, mosaic, mask * 255, annotated


def publish(channel, jpeg, stamp):
    with LOCK:
        READINGS[channel] = (stamp, jpeg, time.monotonic())
        LOCK.notify_all()


def record(samples, twin, imagery, mask):
    frames, sim_stamps = zip(*samples)
    target = HERE / "stitched-patch.tmp.mp4"
    height, width = frames[0].shape[:2]
    args = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", "1", "-i", "pipe:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    subprocess.run(args, input=b"".join(frame.tobytes() for frame in frames), check=True)
    target.replace(HERE / "stitched-patch.mp4")
    timing = {"frame_rate_fps": 1, "frames": len(frames),
              "source_sim_timestamps_s": [stamp / 1e9 for stamp in sim_stamps],
              "source": "Gazebo synchronized four-camera reconstruction"}
    write_atomic("clip-timing.json", (json.dumps(timing, indent=2) + "\n").encode())
    bundle_temp = HERE / "tea-estate-ai-inputs.tmp.zip"
    with ZipFile(bundle_temp, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("twin.json", json.dumps(twin, indent=2) + "\n")
        bundle.writestr("orthomosaic.png", imagery)
        bundle.writestr("patch-mask.png", mask)
        bundle.write(HERE / "stitched-patch.mp4", "stitched-patch.mp4")
        bundle.write(HERE / "clip-timing.json", "clip-timing.json")
    bundle_temp.replace(HERE / "tea-estate-ai-inputs.zip")


def consume(directory):
    pending = {name: deque(maxlen=5) for name in CAMERAS}
    seen, clip = {}, []
    clip_complete = False
    while True:
        for name in CAMERAS:
            path = directory / f"{name}.live"
            try:
                stat = path.stat()
                if seen.get(name) == stat.st_mtime_ns:
                    continue
                stamp_line, ppm = path.read_bytes().split(b"\n", 1)
            except FileNotFoundError:
                continue
            seconds, nanos = map(int, stamp_line.split())
            stamp = seconds * 1_000_000_000 + nanos
            frame = cv2.imdecode(np.frombuffer(ppm, np.uint8), cv2.IMREAD_COLOR)
            if frame is None or list(frame.shape[1::-1]) != SOURCE_SIZE:
                continue
            seen[name] = stat.st_mtime_ns
            pending[name].append((stamp, frame))
            publish(name, encode(".jpg", frame), stamp)
        if all(pending.values()):
            newest_common = min(items[-1][0] for items in pending.values())
            selected = {name: min(items, key=lambda entry: abs(entry[0]-newest_common)) for name, items in pending.items()}
            stamps = {name: pair[0] for name, pair in selected.items()}
            if max(stamps.values()) - min(stamps.values()) <= STAMP_SKEW_LIMIT_NS:
                for name, items in pending.items():
                    while items and items[0][0] <= stamps[name]:
                        items.popleft()
                twin, mosaic, mask, annotated = reconstruct({n: pair[1] for n, pair in selected.items()}, stamps)
                imagery, encoded_mask = encode(".png", mosaic), encode(".png", mask)
                write_atomic("orthomosaic.png", imagery)
                write_atomic("patch-mask.png", encoded_mask)
                write_atomic("twin.json", (json.dumps(twin, indent=2) + "\n").encode())
                publish("stitched", encode(".jpg", annotated), max(stamps.values()))
                if not clip_complete:
                    clip.append((annotated, max(stamps.values())))
                    if len(clip) == CLIP_LENGTH:
                        record(clip, twin, imagery, encoded_mask)
                        clip.clear()
                        clip_complete = True
                        print(f"Saved {CLIP_LENGTH} temporally matched frames as stitched-patch.mp4.", flush=True)
            else:
                for items in pending.values():
                    while items and items[0][0] < newest_common - STAMP_SKEW_LIMIT_NS:
                        items.popleft()
        time.sleep(.08)


class Viewer(BaseHTTPRequestHandler):
    def do_HEAD(self):
        name = urlsplit(self.path).path.removeprefix("/api/")
        if name not in FILES:
            return self.send_error(404)
        try:
            size = (HERE / name).stat().st_size
        except FileNotFoundError:
            return self.send_error(503, "Waiting for the synchronized camera feeds")
        self.send_response(200)
        self.send_header("Content-Type", FILES[name])
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/stream/"):
            channel = path.rsplit("/", 1)[-1]
            if channel in CAMERAS or channel == "stitched":
                return self.stream(channel)
        if path == "/status":
            with LOCK:
                status = {channel: {"sim_time_s": value[0]/1e9, "age_s": time.monotonic()-value[2]}
                          for channel, value in READINGS.items()}
            return self.send_bytes(json.dumps(status).encode(), "application/json")
        name = "viewer.html" if path == "/" else path.removeprefix("/api/")
        if name == "viewer.html" or name in FILES:
            try:
                return self.send_bytes((HERE / name).read_bytes(), FILES.get(name, "text/html; charset=utf-8"))
            except FileNotFoundError:
                return self.send_error(503, "Waiting for the synchronized camera feeds")
        self.send_error(404)

    def send_bytes(self, data, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def stream(self, channel):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        previous = None
        try:
            while True:
                with LOCK:
                    changed = LOCK.wait_for(
                        lambda: channel in READINGS and READINGS[channel][0] != previous, timeout=15)
                    if not changed:
                        return
                    stamp, frame, _ = READINGS[channel]
                self.wfile.write(
                    f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n"
                    f"X-Sim-Timestamp-Ns: {stamp}\r\n\r\n".encode() + frame + b"\r\n")
                self.wfile.flush()
                previous = stamp
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def log_message(self, *_):
        return


def main():
    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    host, port = "127.0.0.1", int(os.environ.get("TEA_PORT", "8765"))
    with TemporaryDirectory(prefix="tea-live-") as scratch, ThreadingHTTPServer((host, port), Viewer) as server:
        env = dict(os.environ, GZ_IP="127.0.0.1",
                   GZ_PARTITION=os.environ.get("GZ_PARTITION", "tea-estate-preview"))
        capture = subprocess.Popen([str(HERE / "capture"), scratch, "--continuous"], env=env)
        threading.Thread(target=consume, args=(Path(scratch),), daemon=True).start()
        print(f"Camera streams and digital twin available at http://{host}:{port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            capture.terminate()
            capture.wait()


if __name__ == "__main__":
    main()
