"""
Blender script to render the Gauss-Bonnet animation.

Run from Blender's Scripting workspace or:
  blender --background --python blender_render_animation.py

Or run interactively: open Blender, go to Scripting, open this file, run it.

This script:
1. Clears the default scene
2. Preloads bunny and sphere OBJ sequences into memory
3. Creates objects and registers frame-change handler to swap meshes
4. Sets up materials, camera, lights
5. Renders the animation (or scrub timeline to preview)
"""

import bpy
import math
from pathlib import Path

# === CONFIGURATION ===
FRAMES_DIR = Path(__file__).parent.parent.parent / "frames"
BUNNY_SEQ = FRAMES_DIR / "bunny"
SPHERE_SEQ = FRAMES_DIR / "sphere"
NUM_FRAMES = None  # Auto-detect from frames/bunny/*.obj count
FPS = 12
# 50% closer than before (was 5 units apart, now 2.5)
BUNNY_OFFSET = (-1.4, 0, 0)
SPHERE_OFFSET = (1.4, 0, 0)
SPHERE_SCALE = 0.8  # Sphere at 80% of previous size

# Preloaded mesh cache: mesh_cache_bunny[i], mesh_cache_sphere[i]
mesh_cache_bunny = []
mesh_cache_sphere = []


def obj_import(filepath: str):
    """Import OBJ, compatible with Blender 3.x and 4.x."""
    try:
        bpy.ops.wm.obj_import(filepath=str(filepath))
    except AttributeError:
        bpy.ops.import_scene.obj(filepath=str(filepath), use_split_objects=False)


def preload_meshes():
    """Load all frame meshes into cache. Returns (bunny_meshes, sphere_meshes)."""
    global mesh_cache_bunny, mesh_cache_sphere
    mesh_cache_bunny = []
    mesh_cache_sphere = []
    n = get_num_frames()

    for i in range(n):
        bp = BUNNY_SEQ / f"bunny_{i:04d}.obj"
        sp = SPHERE_SEQ / f"sphere_{i:04d}.obj"
        if bp.exists():
            obj_import(str(bp))
            obj = bpy.context.active_object
            mesh = obj.data
            mesh.use_fake_user = True  # Keep mesh alive after object removal
            for f in mesh.polygons:
                f.use_smooth = True

            mesh_cache_bunny.append(mesh)
            bpy.data.objects.remove(obj)
        else:
            mesh_cache_bunny.append(None)
        if sp.exists():
            obj_import(str(sp))
            obj = bpy.context.active_object
            mesh = obj.data
            mesh.use_fake_user = True
            for f in mesh.polygons:
                f.use_smooth = True

            mesh_cache_sphere.append(mesh)
            bpy.data.objects.remove(obj)
        else:
            mesh_cache_sphere.append(None)

    return mesh_cache_bunny, mesh_cache_sphere


def frame_change_handler(scene, depsgraph):
    """On frame change, swap bunny and sphere mesh data."""
    frame = scene.frame_current
    if frame < 0 or frame >= len(mesh_cache_bunny) or not mesh_cache_bunny:
        return
    bunny_obj = bpy.data.objects.get("Bunny")
    sphere_obj = bpy.data.objects.get("GaussSphere")
    if bunny_obj and mesh_cache_bunny[frame]:
        bunny_obj.data = mesh_cache_bunny[frame]

    if sphere_obj and mesh_cache_sphere[frame]:
        sphere_obj.data = mesh_cache_sphere[frame]
        # Re-apply two-sided material: swapping mesh data replaces materials
        sphere_mat = bpy.data.materials.get("gauss_sphere")
        if sphere_mat:
            sphere_obj.data.materials.clear()
            sphere_obj.data.materials.append(sphere_mat)

def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def create_materials():
    """Create materials including two-sided red/blue for Gauss sphere."""
    base_mat = bpy.data.materials.new(name="base")
    base_mat.use_nodes = True
    base_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.4, 0.85, 0.9, 1.0)
    base_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.4

    red_mat = bpy.data.materials.new(name="red")
    red_mat.use_nodes = True
    red_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.2, 0.2, 1.0)
    red_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.3

    # Two-sided material: red front, blue back (for fold-over visibility)
    sphere_mat = bpy.data.materials.new(name="gauss_sphere")
    sphere_mat.use_nodes = True
    nt = sphere_mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    mix = nodes.new("ShaderNodeMixShader")
    mix.location = (200, 0)
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-200, 0)
    red_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    red_bsdf.location = (-200, 150)
    red_bsdf.inputs["Base Color"].default_value = (0.9, 0.2, 0.2, 1.0)
    red_bsdf.inputs["Roughness"].default_value = 0.3
    blue_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    blue_bsdf.location = (-200, -150)
    blue_bsdf.inputs["Base Color"].default_value = (0.2, 0.4, 0.9, 1.0)
    blue_bsdf.inputs["Roughness"].default_value = 0.3
    links.new(geom.outputs["Backfacing"], mix.inputs["Fac"])
    links.new(red_bsdf.outputs["BSDF"], mix.inputs[1])
    links.new(blue_bsdf.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])

    return base_mat, red_mat, sphere_mat


def get_num_frames():
    global NUM_FRAMES
    if NUM_FRAMES is not None:
        return NUM_FRAMES
    if not BUNNY_SEQ.exists():
        return 120
    count = len(list(BUNNY_SEQ.glob("bunny_*.obj")))
    NUM_FRAMES = count if count > 0 else 120
    return NUM_FRAMES


def main():
    n_frames = get_num_frames()
    if not BUNNY_SEQ.exists() or not (BUNNY_SEQ / "bunny_0000.obj").exists():
        print("ERROR: Run precompute_sequences.py first to generate frames!")
        return

    clear_scene()
    base_mat, red_mat, sphere_mat = create_materials()

    print("Preloading meshes...")
    preload_meshes()
    print(f"Loaded {len(mesh_cache_bunny)} bunny frames, {len(mesh_cache_sphere)} sphere frames")

    # Create bunny object with first frame mesh
    bunny_obj = bpy.data.objects.new("Bunny", mesh_cache_bunny[0])
    bpy.context.collection.objects.link(bunny_obj)
    bunny_obj.location = BUNNY_OFFSET
    # Rotate 90° about x-axis
    bunny_obj.rotation_euler = (math.pi / 2, 0, 0)
    # Scale so sphere is ~70% of bunny's bounding sphere
    mesh = bunny_obj.data
    verts = [mesh.vertices[i].co for i in range(len(mesh.vertices))]
    nv = len(verts)
    center = (
        sum(v.x for v in verts) / nv,
        sum(v.y for v in verts) / nv,
        sum(v.z for v in verts) / nv,
    )
    r_bunny = max(
        math.sqrt((v.x - center[0]) ** 2 + (v.y - center[1]) ** 2 + (v.z - center[2]) ** 2)
        for v in verts
    )
    # Target: bunny bounding sphere = sphere_radius / 0.5
    bunny_scale = (SPHERE_SCALE / 0.5) / r_bunny
    bunny_obj.scale = (bunny_scale,) * 3
    # Materials from OBJ mtl are usually auto-assigned; add fallbacks if needed
    if not bunny_obj.data.materials:
        bunny_obj.data.materials.append(base_mat)
        bunny_obj.data.materials.append(red_mat)

    # Create sphere object (Gauss map surface) - same 90° x rotation as bunny
    sphere_obj = bpy.data.objects.new("GaussSphere", mesh_cache_sphere[0])
    bpy.context.collection.objects.link(sphere_obj)
    sphere_obj.location = SPHERE_OFFSET
    sphere_obj.rotation_euler = (math.pi / 2, 0, 0)
    sphere_obj.scale = (SPHERE_SCALE,) * 3
    sphere_obj.data.materials.clear()
    sphere_obj.data.materials.append(sphere_mat)

    # Wireframe sphere backdrop for Gauss map (same rotation as bunny/sphere surface)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0)
    wire_sphere = bpy.context.active_object
    wire_sphere.name = "SphereBackdrop"
    wire_sphere.location = SPHERE_OFFSET
    wire_sphere.rotation_euler = (math.pi / 2, 0, 0)
    wire_sphere.scale = (SPHERE_SCALE,) * 3
    wire_mat = bpy.data.materials.new(name="wire")
    wire_mat.use_nodes = True
    wire_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.12, 0.12, 0.18, 1.0)
    wire_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 1.0
    wire_sphere.data.materials.append(wire_mat)
    wire_sphere.display_type = "WIRE"

    # Camera - frame bunny (left) and sphere (right) nicely
    bpy.ops.object.camera_add(location=(0, -6.3, 4.0))
    cam = bpy.context.active_object
    cam.rotation_euler = (1.05, 0, 0)

    # Environment light
    if bpy.context.scene.world is None:
        bpy.context.scene.world = bpy.data.worlds.new("World")
    world = bpy.context.scene.world
    world.use_nodes = True
    nt = world.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
        out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = (0.7, 0.75, 0.8, 1.0)
    bg.inputs["Strength"].default_value = 0.1

    # Lights
    bpy.ops.object.light_add(type="AREA", location=(5, -5, 8))
    bpy.context.active_object.data.energy = 300
    bpy.context.active_object.data.size = 4
    bpy.ops.object.light_add(type="AREA", location=(-4, 4, 5))
    bpy.context.active_object.data.energy = 100
    bpy.context.active_object.data.size = 3
    bpy.ops.object.light_add(type="AREA", location=(0, 6, 4))
    bpy.context.active_object.data.energy = 80
    bpy.context.active_object.data.size = 2

    # Animation
    n_frames = get_num_frames()
    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = n_frames - 1
    scene.render.fps = FPS
    scene.frame_current = 0
    scene.camera = cam

    # Frame handler
    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(frame_change_handler)

    # Smooth shading for all mesh objects
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            obj.select_set(True)
    bpy.ops.object.shade_smooth()

    # Select camera for convenience
    bpy.ops.object.select_all(action="DESELECT")
    cam.select_set(True)
    bpy.context.view_layer.objects.active = cam

    print("Scene ready. Scrub timeline to preview; Render > Render Animation to render.")


if __name__ == "__main__":
    main()
