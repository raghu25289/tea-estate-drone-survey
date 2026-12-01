"""Build the Gazebo estate, camera calibration and held-out simulation truth."""
import argparse
import json
from math import pi
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1000, 800
CAMERAS = {
    "northwest": (-130, 100, 318),
    "northeast": (130, 100, 327),
    "southwest": (-130, -100, 322),
    "southeast": (130, -100, 335),
}
HFOV, IMAGE_SIZE = 1.51, (960, 720)


def make_texture(root, healthy):
    rng = np.random.default_rng(61)
    cols, rows = 2500, 2000
    x, y = np.meshgrid(np.linspace(-500, 500, cols, dtype=np.float32),
                       np.linspace(400, -400, rows, dtype=np.float32))
    variation = cv2.resize(rng.normal(0, 1, (45, 60)).astype(np.float32),
                           (cols, rows), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0, 1.25, x.shape).astype(np.float32)
    winding = 4 * np.sin(x / 105) + 3.5 * np.sin(x / 49 + y / 75)
    row_phase = np.mod(y - winding + 2.5, 5.0) - 2.5
    row_strength = np.clip((1.8 - abs(row_phase)) / 0.62, 0, 1)

    boundary = (abs(x) < 481 + 4 * np.cos(y/30)) & (abs(y) < 371 + 4 * np.sin(x/30))
    road = ((abs(x - (12 + 7 * np.sin(y / 67))) < 4.1) |
            (abs(y - (128 + 5.5 * np.sin(x / 86))) < 5.4) |
            (abs(y - (-154 + 5 * np.sin(x / 105))) < 4.0))
    boundary_track = (abs(x) > 469) | (abs(y) > 360)
    row_strength *= boundary & ~road & ~boundary_track

    edge = np.cos(y / 51) * np.sin(x / 57) + variation * 0.2
    soil = np.array([86, 75, 48], np.float32) + (grain + 4 * edge)[..., None]
    road_strength = (road | (boundary & boundary_track)).astype(np.float32)[..., None]
    soil = soil * (1 - road_strength) + (np.array([130, 107, 73]) + grain[..., None]) * road_strength
    leaf_light = (grain + 3.2 * variation + 6 * np.cos(row_phase * 1.4)
                  + 4.9 * np.sin(x / 54 + y / 81))
    leaf = np.array([62, 101, 44], np.float32) + leaf_light[..., None]

    patch_x, patch_y = x - 76, y + 43
    along, across = .9397*patch_x + .3420*patch_y, -.3420*patch_x + .9397*patch_y
    shape_radius = np.sqrt((along / 49.)**2 + (across / 28.)**2)
    irregularity = .085 * np.sin(y / 8.5) + .058 * np.sin(x / 6.4)
    fade = np.clip((1.06 + irregularity - shape_radius) * 5.4, 0, 1)
    truth = (fade >= .5) & boundary & ~road
    if healthy:
        fade.fill(0)
        truth.fill(False)

    leaf += fade[..., None] * np.array([18, 3, 4], np.float32)
    terrain = soil * (1 - row_strength[..., None]) + leaf * row_strength[..., None]
    cv2.imwrite(str(root / "estate-texture.png"), np.clip(terrain[..., ::-1], 0, 255).astype(np.uint8))
    cv2.imwrite(str(root / "simulation-truth.png"), truth.astype(np.uint8) * 255)


def add(parent, tag, value=None, **attrs):
    element = ET.SubElement(parent, tag, {key: str(val) for key, val in attrs.items()})
    if value is not None:
        element.text = str(value)
    return element


def visual(link, name, pose, shape, dimensions, color=None):
    node = add(link, "visual", name=name)
    add(node, "pose", pose)
    geom = add(add(node, "geometry"), shape)
    if shape == "box":
        add(geom, "size", dimensions)
    elif shape == "cylinder":
        add(geom, "radius", dimensions[0])
        add(geom, "length", dimensions[1])
    else:
        add(geom, "uri", dimensions)
    material = add(node, "material")
    if color:
        add(material, "ambient", color)
        add(material, "diffuse", color)
    return material


def make_mesh(root):
    template = """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
<library_geometries><geometry id="estate-mesh" name="estate"><mesh>
<source id="positions"><float_array id="pos-array" count="12">-500 -400 0  500 -400 0  500 400 0  -500 400 0</float_array>
<technique_common><accessor source="#pos-array" count="4" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
<source id="normals"><float_array id="norm-array" count="3">0 0 1</float_array>
<technique_common><accessor source="#norm-array" count="1" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
<source id="uv"><float_array id="uv-array" count="8">0 0  1 0  1 1  0 1</float_array>
<technique_common><accessor source="#uv-array" count="4" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
<vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
<triangles count="2"><input semantic="VERTEX" source="#vertices" offset="0"/><input semantic="NORMAL" source="#normals" offset="1"/><input semantic="TEXCOORD" source="#uv" offset="2" set="0"/>
<p>0 0 0  1 0 1  2 0 2  0 0 0  2 0 2  3 0 3</p></triangles>
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="scene"><node id="estate"><instance_geometry url="#estate-mesh"/></node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#scene"/></scene></COLLADA>
"""
    (root / "estate.dae").write_text(template)


def build(root, healthy):
    root.mkdir(parents=True, exist_ok=True)
    make_texture(root, healthy)
    make_mesh(root)
    sdf = ET.Element("sdf", {"version": "1.9"})
    world = add(sdf, "world", name="tea_estate")
    physics = add(world, "physics", name="survey", type="ignored")
    add(physics, "max_step_size", 0.01)
    add(physics, "real_time_factor", 1)
    for filename, name in (("physics", "Physics"), ("sensors", "Sensors"),
                           ("user-commands", "UserCommands"), ("scene-broadcaster", "SceneBroadcaster")):
        plugin = add(world, "plugin", filename=f"gz-sim-{filename}-system", name=f"gz::sim::systems::{name}")
        if name == "Sensors":
            add(plugin, "render_engine", "ogre2")

    scene = add(world, "scene")
    add(scene, "ambient", ".78 .78 .78 1")
    add(scene, "background", ".32 .43 .49 1")
    add(scene, "shadows", "false")
    light = add(world, "light", name="daylight", type="directional")
    add(light, "diffuse", ".58 .58 .58 1")
    add(light, "specular", "0 0 0 1")
    add(light, "direction", "-0.22 0.28 -0.93")
    add(light, "cast_shadows", "false")
    add(light, "pose", "0 0 250 0 0 0")

    estate = add(world, "model", name="tea_fields")
    add(estate, "static", "true")
    link = add(estate, "link", name="ground")
    material = visual(link, "tea_rows", "0 0 0 0 0 0", "mesh", "estate.dae")
    add(material, "diffuse", "1 1 1 1")
    metal = add(add(material, "pbr"), "metal")
    add(metal, "albedo_map", "estate-texture.png")
    add(metal, "roughness", 1)
    add(metal, "metalness", 0)

    for name, (x, y, height) in CAMERAS.items():
        drone = add(world, "model", name=f"drone_{name}")
        add(drone, "static", "true")
        add(drone, "pose", f"{x} {y} {height} 0 0 0")
        link = add(drone, "link", name="airframe")
        visual(link, "body", "0 0 0 0 0 0", "box", "0.5 0.29 0.17", ".83 .78 .68 1")
        for index, (rx, ry) in enumerate(((-.3, -.3), (-.3, .3), (.3, -.3), (.3, .3))):
            visual(link, f"rotor_{index}", f"{rx} {ry} .03 0 0 0", "cylinder", (.16, .025), ".12 .14 .16 1")
        camera = add(link, "sensor", name="rgb_camera", type="camera")
        add(camera, "pose", f"0 0 -.25 0 {pi/2} {pi/2}")
        add(camera, "topic", f"/tea_survey/{name}/rgb")
        add(camera, "always_on", "true")
        add(camera, "update_rate", 1)
        optics = add(camera, "camera")
        add(optics, "horizontal_fov", HFOV)
        image = add(optics, "image")
        add(image, "width", IMAGE_SIZE[0])
        add(image, "height", IMAGE_SIZE[1])
        add(image, "format", "R8G8B8")
        clip = add(optics, "clip")
        add(clip, "near", .1)
        add(clip, "far", 950)


    ET.indent(sdf)
    ET.ElementTree(sdf).write(root / "tea_estate.sdf", encoding="utf-8", xml_declaration=True)
    calibration = {
        "estate_size_m": [WIDTH, HEIGHT], "image_size_px": IMAGE_SIZE, "horizontal_fov_rad": HFOV,
        "cameras": {name: [x, y, z-.25] for name, (x, y, z) in CAMERAS.items()},
    }
    (root / "camera_calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--healthy-control", action="store_true")
    args = parser.parse_args()
    build(ROOT / ("healthy-control" if args.healthy_control else "survey"), args.healthy_control)
