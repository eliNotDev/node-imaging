import argparse, math, os, sys
import bpy
import numpy as np
from mathutils import Vector

# Parse args after '--'
argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []

ap = argparse.ArgumentParser()
ap.add_argument("--glb", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--hide-markers", action="store_true")
ap.add_argument("--tile-w", type=int, default=640)
ap.add_argument("--tile-h", type=int, default=480)
args = ap.parse_args(argv)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
engines = {e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items}
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
scene.render.resolution_x = args.tile_w
scene.render.resolution_y = args.tile_h
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "Standard"

bpy.ops.import_scene.gltf(filepath=args.glb)

# Hide camera marker pyramids when rendering gt_scene.glb
if args.hide_markers:
    for obj in list(bpy.data.objects):
        if obj.name.startswith("CamMarker"):
            obj.hide_render = True

# Compute mesh bounds to normalize camera distances if reconstruction is in arbitrary scale
mesh_objs = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and not o.name.startswith("CamMarker")]
# Ensure vertex color attributes display properly when trimesh exports COLOR_0
for obj in mesh_objs:
    me = obj.data
    has_color_attr = len(getattr(me, "color_attributes", [])) > 0
    if has_color_attr:
        attr_name = me.color_attributes[0].name
        mat = obj.data.materials[0] if obj.data.materials else bpy.data.materials.new(f"VC_{obj.name}")
        if not obj.data.materials:
            obj.data.materials.append(mat)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is not None and not bsdf.inputs["Base Color"].is_linked:
            attr_node = nt.nodes.new("ShaderNodeAttribute")
            attr_node.attribute_name = attr_name
            nt.links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.75

# Compute bounding box & approximate scale relative to GT (floor diagonal ~8.5m, radius ~3m)
all_pts = []
for obj in mesh_objs:
    mw = obj.matrix_world
    for corner in obj.bound_box:
        all_pts.append(np.array(mw @ Vector(corner)))
if all_pts:
    all_pts = np.stack(all_pts, axis=0)
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    center = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
else:
    center = np.zeros(3)
    span = 4.0

# Scale camera distance linearly with span if span is far from GT's ~6m floor
scale = max(0.35, min(2.5, span / 6.0))
target = Vector((0.0, 0.0, 0.30 * scale)) if abs(center[2]) < 1.5 * scale else Vector(center.tolist())

# Bright neutral lighting for inspection
world = bpy.data.worlds.new("EvalWorld")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.14, 0.17, 0.23, 1.0)
bg.inputs["Strength"].default_value = 1.15

for name, loc, energy, size in [
    ("Key", (2.5 * scale, -3.0 * scale, 4.0 * scale), 300 * scale * scale, 3.0 * scale),
    ("Fill", (-3.0 * scale, 2.0 * scale, 3.0 * scale), 180 * scale * scale, 3.0 * scale),
]:
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.size = size
    lo_obj = bpy.data.objects.new(name, ld)
    lo_obj.location = Vector(loc)
    lo_obj.rotation_euler = (target - lo_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lo_obj)

# Reference Z=0 horizontal grid lines (thin bar) in side view so floor tilt is unmistakable
views = [
    ("front_oblique", Vector((2.2 * scale, -2.6 * scale, 1.85 * scale)), Vector((0.0, 0.0, 0.28 * scale)), 28.0),
    ("side_profile", Vector((4.0 * scale, 0.0, 0.35 * scale)), Vector((0.0, 0.0, 0.30 * scale)), 32.0),
    ("top_down", Vector((0.0, -0.02 * scale, 4.8 * scale)), Vector((0.0, 0.0, 0.0)), 26.0),
    ("closeup", Vector((0.85 * scale, -1.55 * scale, 0.85 * scale)), Vector((0.0, -0.10 * scale, 0.35 * scale)), 36.0),
]

cam_data = bpy.data.cameras.new("EvalCam")
cam_data.sensor_width = 36.0
cam_obj = bpy.data.objects.new("EvalCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

tmp_dir = os.path.dirname(os.path.abspath(args.out))
os.makedirs(tmp_dir, exist_ok=True)
tiles = []
out_stem = os.path.splitext(os.path.basename(args.out))[0]
for vname, loc, tgt, lens in views:
    cam_data.lens = lens
    cam_obj.location = loc
    cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
    tp = os.path.join(tmp_dir, f"_tile_{out_stem}_{vname}.png")
    scene.render.filepath = tp
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(tp)
    arr = np.array(im.pixels[:], dtype=np.float32).reshape(args.tile_h, args.tile_w, 4)
    bpy.data.images.remove(im)
    tiles.append(arr)
    try:
        os.remove(tp)
    except OSError:
        pass

# Stitch 2x2 grid (note: Blender image.pixels is bottom-to-top)
top_row = np.concatenate([tiles[0], tiles[1]], axis=1)
bot_row = np.concatenate([tiles[2], tiles[3]], axis=1)
grid = np.concatenate([bot_row, top_row], axis=0)

# Draw thin white divider crosshairs
tw, th = args.tile_w, args.tile_h
grid[th - 1 : th + 1, :, :3] = 0.8
grid[:, tw - 1 : tw + 1, :3] = 0.8

out_img = bpy.data.images.new("GridOut", width=tw * 2, height=th * 2, alpha=True)
out_img.pixels[:] = grid.ravel()
out_img.filepath_raw = args.out
out_img.file_format = "PNG"
out_img.save()
print(f"Rendered 2x2 grid -> {args.out}")
