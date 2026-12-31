import json, math, os
import bpy
from mathutils import Euler, Vector

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD_PNG = os.path.join(ROOT_DIR, "calib", "charuco_7x5.png")
OUT_DIR = os.path.join(ROOT_DIR, "sim_calib", "pinhole")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_W, OUT_H = 800, 600
OVERSCAN = 1.3
RENDER_W, RENDER_H = int(round(OUT_W * OVERSCAN)), int(round(OUT_H * OVERSCAN))
SENSOR_W_MM = 3.67
FOCAL_MM = 2.8

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
engines = {e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items}
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
scene.render.resolution_x = RENDER_W
scene.render.resolution_y = RENDER_H
scene.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("World")
scene.world = world
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.35, 0.35, 0.38, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8

# Even frontal lighting for sharp marker detection
light_data = bpy.data.lights.new("KeyLight", type="AREA")
light_data.energy = 80
light_data.size = 3.0
light_obj = bpy.data.objects.new("KeyLight", light_data)
light_obj.location = (0.0, -0.3, 0.5)
light_obj.rotation_euler = (math.radians(80), 0.0, 0.0)
scene.collection.objects.link(light_obj)

# Camera at origin looking along +Y
cam_data = bpy.data.cameras.new("CalibCam")
cam_data.lens = FOCAL_MM
cam_data.sensor_width = SENSOR_W_MM * OVERSCAN
cam_obj = bpy.data.objects.new("CalibCam", cam_data)
cam_obj.location = (0.0, 0.0, 0.0)
cam_obj.rotation_euler = (math.radians(90), 0.0, 0.0)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

# Planar ChArUco board (7:5 aspect -> 0.35 m x 0.25 m)
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.6, 0.0))
board = bpy.context.active_object
board.name = "CharucoBoard"
board.scale = (0.35, 0.25, 1.0)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

mat = bpy.data.materials.new("CharucoMat")
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
bsdf.inputs["Roughness"].default_value = 0.9
bsdf.inputs["Specular IOR Level"].default_value = 0.0
tex = nt.nodes.new("ShaderNodeTexImage")
img = bpy.data.images.load(BOARD_PNG)
img.pack()
tex.image = img
tex.interpolation = "Closest"
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
board.data.materials.append(mat)

# 16 diverse board poses (x, y_depth, z, rx_deg, ry_deg, rz_deg)
# Base rotation rx=90 faces -Y toward camera at origin.
poses = [
    ( 0.00, 0.56,  0.00,  90,   0,   0),
    (-0.18, 0.62,  0.12,  76,  18,   8),
    ( 0.18, 0.62,  0.12,  76, -18,  -8),
    (-0.18, 0.64, -0.11, 105,  15,  -6),
    ( 0.18, 0.64, -0.11, 105, -15,   6),
    ( 0.00, 0.48,  0.04,  82,   0,  16),
    ( 0.00, 0.78, -0.04,  98,   0, -16),
    (-0.24, 0.70,  0.00,  90,  26,  10),
    ( 0.24, 0.70,  0.00,  90, -26, -10),
    ( 0.00, 0.60,  0.16,  66,   0,   4),
    ( 0.00, 0.60, -0.15, 114,   0,  -4),
    (-0.14, 0.52, -0.08,  98,  20,  12),
    ( 0.14, 0.52,  0.08,  80, -20, -12),
    (-0.22, 0.80,  0.14,  72,  24, -10),
    ( 0.22, 0.80, -0.12, 108, -24,  10),
    ( 0.05, 0.68,  0.03,  84,  14,  22),
]

fx = OUT_W * (FOCAL_MM / SENSOR_W_MM)
meta = {
    "out_size": [OUT_W, OUT_H],
    "K_out": [[fx, 0.0, OUT_W / 2.0], [0.0, fx, OUT_H / 2.0], [0.0, 0.0, 1.0]],
    "K_render": [[fx, 0.0, RENDER_W / 2.0], [0.0, fx, RENDER_H / 2.0], [0.0, 0.0, 1.0]],
    "poses": [],
}

for idx, (x, y, z, rx, ry, rz) in enumerate(poses):
    board.location = (x, y, z)
    board.rotation_euler = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ")
    bpy.context.view_layer.update()
    p = os.path.join(OUT_DIR, f"pose_{idx:02d}.png")
    scene.render.filepath = p
    bpy.ops.render.render(write_still=True)
    meta["poses"].append(p)

with open(os.path.join(ROOT_DIR, "sim_calib", "pinhole_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"Rendered {len(poses)} ChArUco pinhole views to {OUT_DIR}")
