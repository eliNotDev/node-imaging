import argparse, json, math, os, sys
import bpy
from mathutils import Matrix, Vector

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--fov", choices=["65", "120"], default="65")
    ap.add_argument("--focal-mm", type=float, default=None)
    ap.add_argument("--overscan", type=float, default=None)
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "sim_frames"))
    ap.add_argument("--node4-traj-frames", type=int, default=0)
    ap.add_argument("--move-frames", type=int, default=12)
    ap.add_argument("--dynamic-frames", type=int, default=12)
    return ap.parse_args(argv)


args = parse_args()
OUT_DIR = os.path.abspath(args.out_dir)
os.makedirs(OUT_DIR, exist_ok=True)

OUT_W, OUT_H = 800, 600
SENSOR_W_MM = 3.67
if args.fov == "120":
    FOCAL_MM = 1.4
    OVERSCAN = 1.5
else:
    FOCAL_MM = 2.8
    OVERSCAN = 1.3

if args.focal_mm is not None:
    FOCAL_MM = args.focal_mm
if args.overscan is not None:
    OVERSCAN = args.overscan

RENDER_W, RENDER_H = int(round(OUT_W * OVERSCAN)), int(round(OUT_H * OVERSCAN))
HFOV_DEG = 2.0 * math.degrees(math.atan(SENSOR_W_MM / (2.0 * FOCAL_MM)))

NODE_COLORS = [
    (0.22, 0.74, 0.97),  # Node 0: #38bdf8
    (0.65, 0.55, 0.98),  # Node 1: #a78bfa
    (0.20, 0.83, 0.60),  # Node 2: #34d399
    (0.98, 0.75, 0.14),  # Node 3: #fbbf24
    (0.98, 0.44, 0.52),  # Node 4: #fb7185
]

# Distinct target vantage points for per-camera triggered moves (angle_deg, z_m)
NODE_MOVE_TARGETS = {
    0: (-95.0, 1.35),
    1: (-5.0, 1.55),
    2: (25.0, 1.60),
    3: (65.0, 0.80),
    4: (105.0, 1.35),
}

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

engine_override = os.environ.get("BLENDER_ENGINE", "").upper()
if engine_override == "CYCLES":
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
else:
    engines = {e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"

scene.render.resolution_x = RENDER_W
scene.render.resolution_y = RENDER_H
scene.render.image_settings.file_format = "PNG"


def _enable_nodes(datablock):
    if bpy.app.version < (5, 0, 0) and hasattr(datablock, "use_nodes"):
        datablock.use_nodes = True


def make_checker_mat(name, c1, c2, tiles=8, tex_size=256):
    img = bpy.data.images.new(f"{name}_checker", width=tex_size, height=tex_size, alpha=True)
    tiles = max(2, int(round(tiles)))
    pixels = [0.0] * (tex_size * tex_size * 4)
    cell = tex_size / tiles
    for y in range(tex_size):
        ty = int(y / cell)
        row_off = y * tex_size * 4
        for x in range(tex_size):
            tx = int(x / cell)
            col = c1 if (tx + ty) % 2 == 0 else c2
            idx = row_off + x * 4
            pixels[idx] = col[0]
            pixels[idx + 1] = col[1]
            pixels[idx + 2] = col[2]
            pixels[idx + 3] = 1.0
    img.pixels.foreach_set(pixels)
    img.pack()

    mat = bpy.data.materials.new(name)
    _enable_nodes(mat)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Closest"
    tex.extension = "REPEAT"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_solid_mat(name, color, emission_strength=0.45):
    mat = bpy.data.materials.new(name)
    _enable_nodes(mat)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.35
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


world = bpy.data.worlds.new("World")
scene.world = world
_enable_nodes(world)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6

light_data = bpy.data.lights.new("KeyLight", type="AREA")
light_data.energy = 250
light_data.size = 2.5
light_obj = bpy.data.objects.new("KeyLight", light_data)
light_obj.location = (1.5, -2.0, 3.0)
scene.collection.objects.link(light_obj)

bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0, 0, 0))
bpy.context.active_object.name = "Floor"
bpy.context.active_object.data.materials.append(
    make_checker_mat("Floor", (0.75, 0.75, 0.75), (0.25, 0.25, 0.28), tiles=16)
)

monkey_base_loc = Vector((0.0, 0.0, 0.45))
monkey_base_rot = (0.0, 0.0, math.radians(-20))
bpy.ops.mesh.primitive_monkey_add(size=0.55, location=monkey_base_loc)
monkey_obj = bpy.context.active_object
monkey_obj.name = "Monkey"
monkey_obj.rotation_euler = monkey_base_rot
monkey_obj.data.materials.append(
    make_checker_mat("Monkey", (0.85, 0.35, 0.15), (0.15, 0.35, 0.65), tiles=10)
)

bpy.ops.mesh.primitive_cube_add(size=0.4, location=(-0.65, 0.35, 0.2))
bpy.context.active_object.name = "Box"
bpy.context.active_object.data.materials.append(
    make_checker_mat("Box", (0.2, 0.7, 0.3), (0.9, 0.85, 0.2), tiles=6)
)

bpy.ops.mesh.primitive_cylinder_add(radius=0.18, depth=0.65, location=(0.6, 0.25, 0.325))
bpy.context.active_object.name = "Cyl"
bpy.context.active_object.data.materials.append(
    make_checker_mat("Cyl", (0.6, 0.2, 0.7), (0.9, 0.9, 0.9), tiles=8)
)

fx = OUT_W * (FOCAL_MM / SENSOR_W_MM)
K_out = [[fx, 0.0, OUT_W / 2.0], [0.0, fx, OUT_H / 2.0], [0.0, 0.0, 1.0]]
K_render = [[fx, 0.0, RENDER_W / 2.0], [0.0, fx, RENDER_H / 2.0], [0.0, 0.0, 1.0]]

target = Vector((0.0, 0.0, 0.35))
radius = 2.0
angles_deg = [-60.0, -30.0, 0.0, 30.0, 60.0]
base_zs = [1.05 + 0.1 * (i % 2) for i in range(5)]

gt_meta = {
    "out_size": [OUT_W, OUT_H],
    "focal_mm": FOCAL_MM,
    "sensor_w_mm": SENSOR_W_MM,
    "overscan": OVERSCAN,
    "hfov_deg": round(HFOV_DEG, 2),
    "K_out": K_out,
    "K_render": K_render,
    "cameras": [],
    "traj_node4": [],
    "node_moves": {},
    "dynamic_frames": [],
}
cam_objects = []

for i, deg in enumerate(angles_deg):
    rad = math.radians(deg)
    cam_loc = Vector((radius * math.sin(rad), -radius * math.cos(rad), base_zs[i]))
    cam_data = bpy.data.cameras.new(f"Cam_{i}")
    cam_data.lens = FOCAL_MM
    cam_data.sensor_width = SENSOR_W_MM * OVERSCAN

    cam_obj = bpy.data.objects.new(f"Cam_{i}", cam_data)
    cam_obj.location = cam_loc
    cam_obj.rotation_euler = (target - cam_loc).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_objects.append(cam_obj)

    bpy.context.view_layer.update()

    img_path = os.path.join(OUT_DIR, f"cam_{i}.png")
    scene.render.filepath = img_path
    bpy.ops.render.render(write_still=True)

    gt_meta["cameras"].append({
        "node_id": i,
        "image": img_path,
        "c2w_blender": [list(row) for row in cam_obj.matrix_world],
    })

# Optional legacy Node 4 trajectory
if args.node4_traj_frames > 0:
    traj_dir = os.path.join(OUT_DIR, "traj_node4")
    os.makedirs(traj_dir, exist_ok=True)
    t_cam_data = bpy.data.cameras.new("Cam4_Traj")
    t_cam_data.lens = FOCAL_MM
    t_cam_data.sensor_width = SENSOR_W_MM * OVERSCAN
    t_cam_obj = bpy.data.objects.new("Cam4_Traj", t_cam_data)
    scene.collection.objects.link(t_cam_obj)
    scene.camera = t_cam_obj

    n_frames = args.node4_traj_frames
    for k in range(n_frames):
        frac = k / max(1, n_frames - 1)
        deg = 60.0 + frac * 45.0
        rad = math.radians(deg)
        z = 1.05 + 0.15 * math.sin(frac * math.pi)
        loc = Vector((radius * math.sin(rad), -radius * math.cos(rad), z))
        t_cam_obj.location = loc
        t_cam_obj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()

        tp = os.path.join(traj_dir, f"frame_{k:02d}.png")
        scene.render.filepath = tp
        bpy.ops.render.render(write_still=True)
        gt_meta["traj_node4"].append({
            "frame": k,
            "angle_deg": round(deg, 2),
            "image": tp,
            "c2w_blender": [list(row) for row in t_cam_obj.matrix_world],
        })
    bpy.data.objects.remove(t_cam_obj, do_unlink=True)

# Individual camera move sequences (all 5 cameras)
if args.move_frames > 0:
    m_cam_data = bpy.data.cameras.new("MoveCam")
    m_cam_data.lens = FOCAL_MM
    m_cam_data.sensor_width = SENSOR_W_MM * OVERSCAN
    m_cam_obj = bpy.data.objects.new("MoveCam", m_cam_data)
    scene.collection.objects.link(m_cam_obj)
    scene.camera = m_cam_obj

    n_steps = args.move_frames
    for nid in range(5):
        ndir = os.path.join(OUT_DIR, "moves", f"node_{nid}")
        os.makedirs(ndir, exist_ok=True)
        a0, z0 = angles_deg[nid], base_zs[nid]
        a1, z1 = NODE_MOVE_TARGETS[nid]
        steps = []
        for k in range(n_steps):
            frac = k / max(1, n_steps - 1)
            deg = a0 + (a1 - a0) * frac
            z = z0 + (z1 - z0) * frac
            rad = math.radians(deg)
            loc = Vector((radius * math.sin(rad), -radius * math.cos(rad), z))
            m_cam_obj.location = loc
            m_cam_obj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
            bpy.context.view_layer.update()

            sp = os.path.join(ndir, f"step_{k:02d}.png")
            scene.render.filepath = sp
            bpy.ops.render.render(write_still=True)
            steps.append({
                "step": k,
                "angle_deg": round(deg, 2),
                "z_m": round(z, 3),
                "image": sp,
                "c2w_blender": [list(row) for row in m_cam_obj.matrix_world],
            })
        gt_meta["node_moves"][str(nid)] = steps
    bpy.data.objects.remove(m_cam_obj, do_unlink=True)
    print(f"Rendered {n_steps}-step move sequences for all 5 nodes -> {os.path.join(OUT_DIR, 'moves')}")

# Dynamic moving-object loop (stationary cameras, orbiting Monkey)
if args.dynamic_frames > 0:
    n_dyn = args.dynamic_frames
    for k in range(n_dyn):
        tdir = os.path.join(OUT_DIR, "dynamic", f"t_{k:02d}")
        os.makedirs(tdir, exist_ok=True)
        ang = (2.0 * math.pi * k) / n_dyn
        mx = 0.45 * math.sin(ang)
        my = -0.35 + 0.35 * math.cos(ang)
        mz = 0.45 + 0.08 * math.sin(2.0 * ang)
        mrz = math.radians(-20) + 0.8 * math.sin(ang)
        monkey_obj.location = (mx, my, mz)
        monkey_obj.rotation_euler = (0.0, 0.0, mrz)
        bpy.context.view_layer.update()

        imgs = []
        for i in range(5):
            scene.camera = cam_objects[i]
            dp = os.path.join(tdir, f"cam_{i}.png")
            scene.render.filepath = dp
            bpy.ops.render.render(write_still=True)
            imgs.append(dp)
        gt_meta["dynamic_frames"].append({
            "t": k,
            "monkey_pos": [round(mx, 4), round(my, 4), round(mz, 4)],
            "images": imgs,
        })
    # Restore Monkey to resting position before overview / gt_scene.glb
    monkey_obj.location = monkey_base_loc
    monkey_obj.rotation_euler = monkey_base_rot
    bpy.context.view_layer.update()
    print(f"Rendered {n_dyn} dynamic 5-view frames -> {os.path.join(OUT_DIR, 'dynamic')}")

with open(os.path.join(OUT_DIR, "gt_cameras.json"), "w") as f:
    json.dump(gt_meta, f, indent=2)
print(f"Rendered 5 overscanned views (HFOV={HFOV_DEG:.1f} deg, {RENDER_W}x{RENDER_H}) to {OUT_DIR}")

# Add color-coded pyramid camera frustum markers for the overview render & gt_scene.glb
marker_depth = 0.22
for i, cam_obj in enumerate(cam_objects):
    color = NODE_COLORS[i % len(NODE_COLORS)]
    bpy.ops.mesh.primitive_cone_add(
        vertices=4,
        radius1=0.14,
        radius2=0.0,
        depth=marker_depth,
        location=(0.0, 0.0, 0.0),
    )
    marker = bpy.context.active_object
    marker.name = f"CamMarker_{i}"
    marker.data.materials.append(make_solid_mat(f"CamMarkerMat_{i}", color, emission_strength=0.45))

    local_offset = Matrix.Translation((0.0, 0.0, -marker_depth / 2.0)) @ Matrix.Rotation(math.radians(45), 4, "Z")
    marker.matrix_world = cam_obj.matrix_world @ local_offset

overview_data = bpy.data.cameras.new("OverviewCam")
overview_data.lens = 28.0
overview_data.sensor_width = 36.0
overview_obj = bpy.data.objects.new("OverviewCam", overview_data)
overview_loc = Vector((2.4, -3.1, 2.3))
overview_obj.location = overview_loc
overview_obj.rotation_euler = (target - overview_loc).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(overview_obj)
scene.camera = overview_obj
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
bpy.context.view_layer.update()

overview_path = os.path.join(OUT_DIR, "overview.png")
scene.render.filepath = overview_path
bpy.ops.render.render(write_still=True)

gt_glb_path = os.path.join(OUT_DIR, "gt_scene.glb")
bpy.ops.export_scene.gltf(
    filepath=gt_glb_path,
    export_format="GLB",
    export_materials="EXPORT",
    export_cameras=True,
    export_lights=True,
)

blend_path = os.path.join(OUT_DIR, "scene.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend_path)
print("Exported overview, gt_scene.glb, and scene.blend to", OUT_DIR)
