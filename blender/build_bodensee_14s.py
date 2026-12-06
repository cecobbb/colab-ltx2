"""
Procedural 14-second Lake Constance (Bodensee) 2-Cyclists + Drone Ascent Blender Script
=======================================================================================
Builds a clean 3D clay/layout animation (337 frames @ 24 fps = 14.00 s at 960x544)
for Lightricks LTX-2.5 `IC-LoRA-Layout-To-Render`, then encodes:
  - blender_output/clip1_layout_7s.mp4  (frames 1..169,   169 frames = 7.00 s)
  - blender_output/clip2_layout_7s.mp4  (frames 169..337, 169 frames = 7.00 s)
  - blender_output/full_layout_14s.mp4  (frames 1..337,   337 frames = 14.00 s)
  - blender_output/frame_0001_layout.png
  - blender_output/bodensee_14s_scene.blend

Run in background (builds scene, renders PNGs, encodes MP4s):
  /Applications/Blender.app/Contents/MacOS/Blender -b -P blender/build_bodensee_14s.py

Build only the .blend file without rendering (for opening/tweaking in Blender GUI):
  /Applications/Blender.app/Contents/MacOS/Blender -b -P blender/build_bodensee_14s.py -- --no-render
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FPS = 24
CLIP_FRAMES = 169            # 8 * 21 + 1 (LTX-2.5 compliant 7.00 s)
TOTAL_FRAMES = 337           # 2 * 169 - 1 (shared handoff at frame 169 = 14.00 s)
RENDER_WIDTH = 960           # Divisible by 32 (Stage 2 in LTX-2.5 = 1920x1088)
RENDER_HEIGHT = 544

RIDER_SPEED_MPS = 5.2        # ~18.7 km/h forward along the path
PATH_START_S = 12.0
BIKE_SPACING_S = 2.6         # Trailing E-MTB behind leading step-through e-bike
WHEEL_RADIUS = 0.35

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR = PROJECT_ROOT / "blender_output"
FRAMES_DIR = OUT_DIR / "frames"


# ---------------------------------------------------------------------------
# Helpers: Math & Path Geometry
# ---------------------------------------------------------------------------
def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def path_point(s: float) -> Vector:
    """
    Smooth S-curve lakeside path along +X.
    In Blender right-handed coordinates (+X forward, +Z up):
      +Y is LEFT (embankment / trees), -Y is RIGHT (Lake Constance shoreline).
    """
    x = s
    y = 4.2 * math.sin(s * 0.042) - 1.6 * math.cos(s * 0.022)
    return Vector((x, y, 0.06))


def path_frame(s: float) -> tuple[Vector, Vector, Vector]:
    """Return (position, unit_forward, unit_left) along the path at arc parameter s."""
    eps = 0.05
    p0 = path_point(s - eps)
    p1 = path_point(s + eps)
    fwd = (p1 - p0).normalized()
    up = Vector((0.0, 0.0, 1.0))
    left = up.cross(fwd).normalized()
    return path_point(s), fwd, left


def set_obj_color(obj: bpy.types.Object, rgba: tuple[float, float, float, float]):
    obj.color = rgba


def link_obj(obj: bpy.types.Object, collection: bpy.types.Collection):
    if obj.name not in collection.objects:
        collection.objects.link(obj)


def create_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    collection: bpy.types.Collection,
    color: tuple[float, float, float, float],
    smooth: bool = False,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, collection)
    set_obj_color(obj, color)
    return obj


def add_cylinder_between(
    bm: bmesh.types.BMesh,
    p_start: Vector,
    p_end: Vector,
    radius: float,
    segments: int = 12,
):
    vec = p_end - p_start
    length = vec.length
    if length < 1e-5:
        return
    mid = (p_start + p_end) * 0.5
    rot = vec.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
    mat = Matrix.Translation(mid) @ rot
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=length,
        matrix=mat,
    )


def add_box(
    bm: bmesh.types.BMesh,
    center: Vector,
    size: Vector,
    euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    scale_mat = Matrix.Diagonal((size.x, size.y, size.z, 1.0))
    rot_mat = Euler(euler, "XYZ").to_matrix().to_4x4()
    mat = Matrix.Translation(center) @ rot_mat @ scale_mat
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def add_uv_sphere(
    bm: bmesh.types.BMesh,
    center: Vector,
    radius: float,
    scale: Vector = Vector((1.0, 1.0, 1.0)),
    u_segments: int = 14,
    v_segments: int = 10,
):
    scale_mat = Matrix.Diagonal((scale.x, scale.y, scale.z, 1.0))
    mat = Matrix.Translation(center) @ scale_mat
    bmesh.ops.create_uvsphere(
        bm,
        u_segments=u_segments,
        v_segments=v_segments,
        radius=radius,
        matrix=mat,
    )


def add_torus_wheel(
    name: str,
    parent: bpy.types.Object,
    local_pos: Vector,
    radius: float,
    tube_radius: float,
    collection: bpy.types.Collection,
    tire_color: tuple[float, float, float, float],
) -> bpy.types.Object:
    """Create a wheel lying in the local X-Z plane (axle along local Y)."""
    bm = bmesh.new()
    major_seg = 32
    minor_seg = 12
    verts_grid = []
    for i in range(major_seg):
        theta = (2.0 * math.pi * i) / major_seg
        cx = radius * math.cos(theta)
        cz = radius * math.sin(theta)
        ring = []
        for j in range(minor_seg):
            phi = (2.0 * math.pi * j) / minor_seg
            r = radius + tube_radius * math.cos(phi)
            x = r * math.cos(theta)
            y = tube_radius * math.sin(phi)
            z = r * math.sin(theta)
            ring.append(bm.verts.new((x, y, z)))
        verts_grid.append(ring)

    for i in range(major_seg):
        ni = (i + 1) % major_seg
        for j in range(minor_seg):
            nj = (j + 1) % minor_seg
            bm.faces.new(
                (
                    verts_grid[i][j],
                    verts_grid[ni][j],
                    verts_grid[ni][nj],
                    verts_grid[i][nj],
                )
            )

    # Spokes so wheel rotation is visually unmistakable
    for k in range(6):
        ang = (math.pi * k) / 6.0
        p1 = Vector((math.cos(ang) * radius * 0.92, 0.0, math.sin(ang) * radius * 0.92))
        p2 = -p1
        add_cylinder_between(bm, p1, p2, 0.009, segments=6)

    # Hub
    add_cylinder_between(
        bm, Vector((0.0, -0.05, 0.0)), Vector((0.0, 0.05, 0.0)), 0.045, segments=12
    )

    obj = create_mesh_object(name, bm, collection, tire_color, smooth=True)
    obj.parent = parent
    obj.location = local_pos
    return obj


# ---------------------------------------------------------------------------
# Scene Setup & Environment
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build_environment(env_col: bpy.types.Collection):
    s_samples = [i * 2.0 for i in range(-30, 231)]  # s = -60 .. 460 m

    # 1. Paved lakeside cycle path (3.2 m wide)
    bm_path = bmesh.new()
    prev_pair = None
    for s in s_samples:
        p, _, left = path_frame(s)
        v_l = bm_path.verts.new(p + left * 1.6)
        v_r = bm_path.verts.new(p - left * 1.6)
        if prev_pair is not None:
            bm_path.faces.new((prev_pair[0], prev_pair[1], v_r, v_l))
        prev_pair = (v_l, v_r)
    create_mesh_object("Lakeside_Cycle_Path", bm_path, env_col, (0.34, 0.35, 0.37, 1.0))

    # 2. Left-side grass embankment (narrow curved strip + wide flat meadow plane to avoid quad crossing)
    bm_grass = bmesh.new()
    prev_pair = None
    for s in s_samples:
        p, _, left = path_frame(s)
        v_in = bm_grass.verts.new(p + left * 1.55 + Vector((0, 0, -0.01)))
        v_out = bm_grass.verts.new(p + left * 16.0 + Vector((0, 0, 0.25)))
        if prev_pair is not None:
            bm_grass.faces.new((prev_pair[0], prev_pair[1], v_out, v_in))
        prev_pair = (v_in, v_out)
    create_mesh_object("Shoreline_Grass_Left", bm_grass, env_col, (0.42, 0.48, 0.35, 1.0))

    bm_meadow = bmesh.new()
    bmesh.ops.create_grid(
        bm_meadow,
        x_segments=8,
        y_segments=8,
        size=1000.0,
        matrix=Matrix.Translation((260.0, 1012.0, 0.20)),
    )
    create_mesh_object("Shoreline_Meadow_Left", bm_meadow, env_col, (0.42, 0.48, 0.35, 1.0))

    # 3. Right-side narrow green verge + reed bed clusters along water's edge
    bm_verge = bmesh.new()
    prev_pair = None
    for s in s_samples:
        p, _, left = path_frame(s)
        v_in = bm_verge.verts.new(p - left * 1.55 + Vector((0, 0, -0.01)))
        v_out = bm_verge.verts.new(p - left * 4.4 + Vector((0, 0, -0.08)))
        if prev_pair is not None:
            bm_verge.faces.new((prev_pair[0], v_in, v_out, prev_pair[1]))
        prev_pair = (v_in, v_out)
    create_mesh_object("Shoreline_Verge_Right", bm_verge, env_col, (0.40, 0.47, 0.33, 1.0))

    bm_reeds = bmesh.new()
    for i in range(440):
        s = -30.0 + i * 1.02
        p, fwd, left = path_frame(s)
        base = p - left * (3.6 + 1.1 * math.sin(i * 1.7)) + Vector((0, 0, -0.05))
        for b in range(3):
            offset = fwd * (b * 0.18 - 0.18) + left * (0.14 * math.cos(i + b))
            top = base + offset + Vector((0.08 * math.sin(i + b), 0.08 * math.cos(i), 1.05 + 0.35 * ((i + b) % 3) / 2.0))
            add_cylinder_between(bm_reeds, base + offset, top, 0.035, segments=5)
    create_mesh_object("Shoreline_Reeds", bm_reeds, env_col, (0.36, 0.44, 0.28, 1.0))

    # 4. Left-side shoreline trees (silhouette cues along the entire path)
    bm_trunks = bmesh.new()
    bm_foliage = bmesh.new()
    for idx in range(42):
        s = -30.0 + idx * 11.2
        p, _, left = path_frame(s)
        t_pos = p + left * (6.5 + 4.5 * ((idx * 3) % 4))
        trunk_h = 2.6 + 0.4 * (idx % 3)
        add_cylinder_between(
            bm_trunks,
            t_pos,
            t_pos + Vector((0.0, 0.0, trunk_h)),
            0.22,
            segments=8,
        )
        add_uv_sphere(
            bm_foliage,
            t_pos + Vector((0.0, 0.0, trunk_h + 1.5)),
            2.1 + 0.4 * (idx % 2),
            scale=Vector((1.0, 1.0, 0.85)),
            u_segments=10,
            v_segments=8,
        )
    create_mesh_object("Shoreline_Tree_Trunks", bm_trunks, env_col, (0.33, 0.28, 0.24, 1.0))
    create_mesh_object("Shoreline_Tree_Canopies", bm_foliage, env_col, (0.38, 0.45, 0.32, 1.0), smooth=True)

    # 5. Lake Constance (Bodensee) expansive water plane
    bm_water = bmesh.new()
    bmesh.ops.create_grid(
        bm_water,
        x_segments=32,
        y_segments=32,
        size=1800.0,
        matrix=Matrix.Translation((600.0, -700.0, -0.10)),
    )
    create_mesh_object("Lake_Constance_Water", bm_water, env_col, (0.56, 0.62, 0.68, 1.0))

    # 6. Two-layer panoramic Alpine mountain ridge wrapping seamlessly across the lake horizon
    center = Vector((100.0, -50.0, 0.0))
    for layer_idx, (radius, h_base, h_amp, color) in enumerate(
        (
            (1300.0, 32.0, 42.0, (0.60, 0.63, 0.68, 1.0)),
            (1580.0, 68.0, 65.0, (0.68, 0.70, 0.75, 1.0)),
        )
    ):
        bm_alps = bmesh.new()
        ridge_pts = []
        num_ridge = 96
        for i in range(num_ridge):
            t = i / (num_ridge - 1)
            phi = math.radians(lerp(-118.0, 32.0, t))
            dir_v = Vector((math.cos(phi), math.sin(phi), 0.0))
            p_in = center + dir_v * (radius - 90.0) + Vector((0.0, 0.0, -2.0))
            h = (
                h_base
                + h_amp * abs(math.sin(t * 9.0 + layer_idx * 0.7))
                + (h_amp * 0.45) * math.sin(t * 21.0 + 1.1) ** 2
                + (h_amp * 0.2) * math.cos(t * 37.0)
            )
            p_top = center + dir_v * radius + Vector((0.0, 0.0, h))
            p_out = center + dir_v * (radius + 160.0) + Vector((0.0, 0.0, -2.0))
            ridge_pts.append((bm_alps.verts.new(p_in), bm_alps.verts.new(p_top), bm_alps.verts.new(p_out)))

        for i in range(num_ridge - 1):
            a0, a1, a2 = ridge_pts[i]
            b0, b1, b2 = ridge_pts[i + 1]
            bm_alps.faces.new((a0, b0, b1, a1))
            bm_alps.faces.new((a1, b1, b2, a2))

        create_mesh_object(f"Distant_Alps_Layer_{layer_idx + 1}", bm_alps, env_col, color, smooth=True)


# ---------------------------------------------------------------------------
# Articulated E-Bike + Cyclist Rig
# ---------------------------------------------------------------------------
def solve_2bone_ik(
    hip: Vector,
    ankle: Vector,
    l1: float,
    l2: float,
    pole_fwd: Vector = Vector((1.0, 0.0, 0.25)),
) -> Vector:
    """Analytical 2-bone leg IK keeping knees bent forward (+X) naturally."""
    diff = ankle - hip
    d = max(0.05, min(l1 + l2 - 0.02, diff.length))
    dir_v = diff.normalized()
    # Law of cosines for angle at hip
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    # Bend direction orthogonal to hip->ankle in the +X forward plane
    bend = pole_fwd - dir_v * pole_fwd.dot(dir_v)
    if bend.length < 1e-4:
        bend = Vector((1.0, 0.0, 0.0))
    bend.normalize()
    return hip + dir_v * (l1 * cos_a) + bend * (l1 * sin_a)


def build_cyclist_rig(
    name_prefix: str,
    style: str,
    bike_col: bpy.types.Collection,
    frame_color: tuple[float, float, float, float],
    rider_top_color: tuple[float, float, float, float],
    helmet_color: tuple[float, float, float, float],
) -> dict:
    """
    Create a self-contained animated bike + rider rig aligned along local +X.
    style: 'emtb' (slanted top tube) or 'amola_step_through' (wave frame + fenders + rear rack).
    """
    root = bpy.data.objects.new(f"{name_prefix}_Root", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.4
    link_obj(root, bike_col)

    rear_axle = Vector((-0.56, 0.0, WHEEL_RADIUS))
    front_axle = Vector((0.58, 0.0, WHEEL_RADIUS))
    bb = Vector((-0.08, 0.0, 0.30))          # Bottom bracket / crank center
    seat_top = Vector((-0.24, 0.0, 0.96))
    seat_cluster = Vector((-0.20, 0.0, 0.72))
    head_bot = Vector((0.40, 0.0, 0.66))
    head_top = Vector((0.36, 0.0, 0.92))
    stem_tip = Vector((0.40, 0.0, 0.98))

    # Wheels
    tire_color = (0.14, 0.14, 0.15, 1.0)
    rear_wheel = add_torus_wheel(
        f"{name_prefix}_RearWheel", root, rear_axle, WHEEL_RADIUS, 0.036, bike_col, tire_color
    )
    front_wheel = add_torus_wheel(
        f"{name_prefix}_FrontWheel", root, front_axle, WHEEL_RADIUS, 0.036, bike_col, tire_color
    )

    # Bike Frame Mesh
    bm_frame = bmesh.new()
    # Thick integrated downtube (e-bike battery silhouette)
    add_cylinder_between(bm_frame, bb, head_bot + Vector((-0.02, 0.0, 0.04)), 0.055, segments=12)
    # Seat tube & seat post
    add_cylinder_between(bm_frame, bb, seat_cluster, 0.028, segments=10)
    add_cylinder_between(bm_frame, seat_cluster, seat_top, 0.018, segments=10)
    # Head tube & suspension fork legs
    add_cylinder_between(bm_frame, head_bot, head_top, 0.032, segments=12)
    add_cylinder_between(bm_frame, head_bot + Vector((0, 0.06, 0)), front_axle + Vector((0, 0.06, 0)), 0.022, segments=10)
    add_cylinder_between(bm_frame, head_bot + Vector((0, -0.06, 0)), front_axle + Vector((0, -0.06, 0)), 0.022, segments=10)
    # Rear triangle (chainstays + seatstays)
    for side in (-0.055, 0.055):
        add_cylinder_between(bm_frame, bb + Vector((0, side, 0)), rear_axle + Vector((0, side, 0)), 0.017, segments=8)
        add_cylinder_between(bm_frame, seat_cluster + Vector((0, side * 0.7, -0.10)), rear_axle + Vector((0, side, 0)), 0.016, segments=8)
    # Stem + handlebars
    add_cylinder_between(bm_frame, head_top, stem_tip, 0.02, segments=8)
    grip_l = stem_tip + Vector((-0.03, 0.34, 0.02))
    grip_r = stem_tip + Vector((-0.03, -0.34, 0.02))
    add_cylinder_between(bm_frame, grip_l, grip_r, 0.015, segments=8)
    # Saddle
    add_box(bm_frame, seat_top + Vector((0.0, 0.0, 0.03)), Vector((0.24, 0.13, 0.05)))

    if style == "emtb":
        # Slanted MTB top tube + rear shock silhouette
        add_cylinder_between(bm_frame, seat_cluster, head_top - Vector((0, 0, 0.04)), 0.026, segments=10)
        add_cylinder_between(bm_frame, bb + Vector((0, 0, 0.16)), seat_cluster - Vector((0.02, 0, 0.12)), 0.026, segments=8)
    else:
        # Step-through HoheAcht AMOLA Terra: low brace + rear luggage rack + fenders
        add_cylinder_between(bm_frame, bb + Vector((0.02, 0, 0.18)), seat_cluster - Vector((0, 0, 0.12)), 0.022, segments=8)
        # Rear luggage rack
        rack_y = 0.09
        rack_f = Vector((-0.24, 0.0, 0.78))
        rack_b = Vector((-0.78, 0.0, 0.77))
        for side in (-rack_y, rack_y):
            add_cylinder_between(bm_frame, rack_f + Vector((0, side, 0)), rack_b + Vector((0, side, 0)), 0.010, segments=6)
            add_cylinder_between(bm_frame, rear_axle + Vector((0, side * 0.7, 0.02)), rack_b + Vector((0.05, side, 0)), 0.009, segments=6)
            add_cylinder_between(bm_frame, rear_axle + Vector((0, side * 0.7, 0.02)), rack_f + Vector((-0.02, side, 0)), 0.009, segments=6)
        add_cylinder_between(bm_frame, rack_b + Vector((0, -rack_y, 0)), rack_b + Vector((0, rack_y, 0)), 0.010, segments=6)
        add_cylinder_between(bm_frame, rack_f + Vector((0, -rack_y, 0)), rack_f + Vector((0, rack_y, 0)), 0.010, segments=6)
        # Fenders (segmented arcs)
        for axle, a0, a1 in ((rear_axle, 0.25, 2.75), (front_axle, 0.15, 2.35)):
            segs = 10
            for k in range(segs):
                t0 = lerp(a0, a1, k / segs)
                t1 = lerp(a0, a1, (k + 1) / segs)
                r_f = WHEEL_RADIUS + 0.05
                p_a = axle + Vector((r_f * math.cos(t0), 0.0, r_f * math.sin(t0)))
                p_b = axle + Vector((r_f * math.cos(t1), 0.0, r_f * math.sin(t1)))
                add_cylinder_between(bm_frame, p_a, p_b, 0.026, segments=6)

    frame_obj = create_mesh_object(f"{name_prefix}_Frame", bm_frame, bike_col, frame_color, smooth=True)
    frame_obj.parent = root

    # Rider Upper Body (pelvis, torso, arms, head)
    hip_center = seat_top + Vector((-0.02, 0.0, 0.10))
    shoulder_center = hip_center + Vector((0.26, 0.0, 0.46))
    head_center = shoulder_center + Vector((0.09, 0.0, 0.21))

    bm_torso = bmesh.new()
    # Pelvis
    add_box(bm_torso, hip_center, Vector((0.20, 0.28, 0.14)))
    # Torso leaning gently forward
    add_cylinder_between(bm_torso, hip_center, shoulder_center, 0.135, segments=12)
    # Shoulders
    sh_l = shoulder_center + Vector((0.0, 0.17, 0.0))
    sh_r = shoulder_center + Vector((0.0, -0.17, 0.0))
    add_cylinder_between(bm_torso, sh_l, sh_r, 0.075, segments=10)
    # Arms reaching grips with natural elbow bend
    elbow_l = (sh_l + grip_l) * 0.5 + Vector((-0.05, 0.05, -0.07))
    elbow_r = (sh_r + grip_r) * 0.5 + Vector((-0.05, -0.05, -0.07))
    add_cylinder_between(bm_torso, sh_l, elbow_l, 0.048, segments=8)
    add_cylinder_between(bm_torso, elbow_l, grip_l, 0.040, segments=8)
    add_cylinder_between(bm_torso, sh_r, elbow_r, 0.048, segments=8)
    add_cylinder_between(bm_torso, elbow_r, grip_r, 0.040, segments=8)
    torso_obj = create_mesh_object(f"{name_prefix}_Torso", bm_torso, bike_col, rider_top_color, smooth=True)
    torso_obj.parent = root

    # Helmet / Head
    bm_head = bmesh.new()
    add_uv_sphere(bm_head, head_center, 0.115, scale=Vector((1.08, 0.94, 1.05)))
    # Helmet shell + visor peak
    add_uv_sphere(bm_head, head_center + Vector((0.0, 0.0, 0.03)), 0.132, scale=Vector((1.16, 1.02, 0.92)))
    if style != "emtb":
        # Subtle ponytail cue for woman rider
        add_cylinder_between(
            bm_head,
            head_center + Vector((-0.11, 0.0, -0.01)),
            head_center + Vector((-0.19, 0.0, -0.18)),
            0.032,
            segments=8,
        )
    head_obj = create_mesh_object(f"{name_prefix}_HelmetHead", bm_head, bike_col, helmet_color, smooth=True)
    head_obj.parent = root

    # Animated leg segments (thigh + shin) for L & R
    def make_limb_seg(seg_name: str, rad: float, length: float, col: tuple[float, float, float, float]) -> bpy.types.Object:
        bm = bmesh.new()
        # Oriented along +Z from origin (0,0,0) to (0,0,length)
        add_cylinder_between(bm, Vector((0, 0, 0)), Vector((0, 0, length)), rad, segments=10)
        obj = create_mesh_object(seg_name, bm, bike_col, col, smooth=True)
        obj.parent = root
        return obj

    l1, l2 = 0.42, 0.42
    pants_color = (0.18, 0.20, 0.23, 1.0)
    thigh_l = make_limb_seg(f"{name_prefix}_ThighL", 0.068, l1, pants_color)
    shin_l = make_limb_seg(f"{name_prefix}_ShinL", 0.048, l2, pants_color)
    thigh_r = make_limb_seg(f"{name_prefix}_ThighR", 0.068, l1, pants_color)
    shin_r = make_limb_seg(f"{name_prefix}_ShinR", 0.048, l2, pants_color)

    return {
        "root": root,
        "rear_wheel": rear_wheel,
        "front_wheel": front_wheel,
        "bb": bb,
        "hip_l": hip_center + Vector((0.0, 0.11, -0.02)),
        "hip_r": hip_center + Vector((0.0, -0.11, -0.02)),
        "l1": l1,
        "l2": l2,
        "thigh_l": thigh_l,
        "shin_l": shin_l,
        "thigh_r": thigh_r,
        "shin_r": shin_r,
    }


def aim_segment(obj: bpy.types.Object, p_start: Vector, p_end: Vector):
    obj.location = p_start
    vec = p_end - p_start
    if vec.length > 1e-5:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = vec.normalized().to_track_quat("Z", "Y")


def animate_cyclist(rig: dict, frame: int, s_pos: float, lateral_offset: float, crank_phase: float):
    pos, fwd, left = path_frame(s_pos)
    root = rig["root"]
    root.location = pos + left * lateral_offset
    yaw = math.atan2(fwd.y, fwd.x)
    root.rotation_mode = "XYZ"
    root.rotation_euler = (0.0, 0.0, yaw)
    root.keyframe_insert(data_path="location", frame=frame)
    root.keyframe_insert(data_path="rotation_euler", frame=frame)

    # Rotate wheels strictly FORWARD (+Y rotation rolls top of wheel toward +X)
    wheel_rot_y = (s_pos - PATH_START_S) / WHEEL_RADIUS
    for w in (rig["rear_wheel"], rig["front_wheel"]):
        w.rotation_mode = "XYZ"
        w.rotation_euler = (0.0, wheel_rot_y, 0.0)
        w.keyframe_insert(data_path="rotation_euler", frame=frame)

    # Animate legs pedaling forward
    crank_r = 0.165
    theta_l = wheel_rot_y * 1.45 + crank_phase
    theta_r = theta_l + math.pi
    bb = rig["bb"]
    ankle_l = bb + Vector((crank_r * math.cos(theta_l), 0.11, crank_r * math.sin(theta_l) + 0.04))
    ankle_r = bb + Vector((crank_r * math.cos(theta_r), -0.11, crank_r * math.sin(theta_r) + 0.04))

    knee_l = solve_2bone_ik(rig["hip_l"], ankle_l, rig["l1"], rig["l2"])
    knee_r = solve_2bone_ik(rig["hip_r"], ankle_r, rig["l1"], rig["l2"])

    for seg, p0, p1 in (
        (rig["thigh_l"], rig["hip_l"], knee_l),
        (rig["shin_l"], knee_l, ankle_l),
        (rig["thigh_r"], rig["hip_r"], knee_r),
        (rig["shin_r"], knee_r, ankle_r),
    ):
        aim_segment(seg, p0, p1)
        seg.keyframe_insert(data_path="location", frame=frame)
        seg.keyframe_insert(data_path="rotation_quaternion", frame=frame)


# ---------------------------------------------------------------------------
# Drone Camera (14s Continuous Trajectory: Chase -> Medium Ascent -> High Vista)
# ---------------------------------------------------------------------------
def setup_and_animate_drone(cam_col: bpy.types.Collection):
    cam_data = bpy.data.cameras.new("Drone_24mm")
    cam_data.lens = 24.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 5000.0
    cam_obj = bpy.data.objects.new("Drone_Camera", cam_data)
    link_obj(cam_obj, cam_col)
    bpy.context.scene.camera = cam_obj

    target_obj = bpy.data.objects.new("Drone_Target", None)
    target_obj.empty_display_type = "SPHERE"
    target_obj.empty_display_size = 0.6
    link_obj(target_obj, cam_col)

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target_obj
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    for frame in range(1, TOTAL_FRAMES + 1):
        t_sec = (frame - 1) / FPS
        s_lead = PATH_START_S + t_sec * RIDER_SPEED_MPS
        s_mid_riders = s_lead - BIKE_SPACING_S * 0.5
        p_riders, fwd, left = path_frame(s_mid_riders)

        # Normalized ascent progress:
        #   0..2.5s  (frames 1..60)  : low rear 3/4 chase
        #   2.5..7s  (frames 61..169): smooth ascent up to ~9.5 m (end of Clip 1)
        #   7..14s   (frames 169..337): continuous ascent up to ~28 m + wide sunset reveal (Clip 2)
        u = 0.0 if t_sec <= 2.5 else smootherstep((t_sec - 2.5) / 11.5)

        alt = lerp(2.3, 28.0, u ** 1.35)
        back_dist = lerp(5.4, 64.0, u ** 1.25)
        side_left = lerp(1.6, 30.0, u ** 1.2)

        cam_pos = p_riders - fwd * back_dist + left * side_left + Vector((0.0, 0.0, alt))

        # Keep horizontal gaze aligned from camera through the two riders while leveling pitch
        # smoothly from -12.5 deg (close chase) to -7.0 deg (upper-third Alps/sky + lower-third riders)
        horiz_dir = Vector((p_riders.x - cam_pos.x, p_riders.y - cam_pos.y, 0.0)).normalized()
        pitch_deg = lerp(-12.5, -7.0, u)
        tgt_pos = cam_pos + horiz_dir * 200.0 + Vector((0.0, 0.0, 200.0 * math.tan(math.radians(pitch_deg))))

        cam_obj.location = cam_pos
        target_obj.location = tgt_pos
        cam_obj.keyframe_insert(data_path="location", frame=frame)
        target_obj.keyframe_insert(data_path="location", frame=frame)

    return cam_obj


# ---------------------------------------------------------------------------
# Render Settings & Encoding
# ---------------------------------------------------------------------------
def configure_render():
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = TOTAL_FRAMES
    scene.render.fps = FPS
    scene.render.resolution_x = RENDER_WIDTH
    scene.render.resolution_y = RENDER_HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    # Clean clay/layout Workbench shading (fast and ideal for IC-LoRA-Layout-To-Render)
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "OBJECT"
    scene.display.shading.show_shadows = True
    scene.display.shading.shadow_intensity = 0.55
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "BOTH"

    # Soft studio world background (sky-like light gradient for crisp horizon contrast)
    world = bpy.data.worlds.new("LayoutWorld")
    scene.world = world
    world.color = (0.78, 0.80, 0.84)


def find_ffmpeg() -> str:
    for candidate in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError("ffmpeg not found. Install via `brew install ffmpeg`.")


def encode_mp4_segments():
    ffmpeg = find_ffmpeg()
    pattern = str(FRAMES_DIR / "frame_%04d.png")

    jobs = [
        ("clip1_layout_7s.mp4", 1, CLIP_FRAMES),
        ("clip2_layout_7s.mp4", CLIP_FRAMES, CLIP_FRAMES),
        ("full_layout_14s.mp4", 1, TOTAL_FRAMES),
    ]
    for filename, start_num, num_frames in jobs:
        out_mp4 = OUT_DIR / filename
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(FPS),
            "-start_number",
            str(start_num),
            "-i",
            pattern,
            "-frames:v",
            str(num_frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
        print(f"Encoded {out_mp4} ({num_frames} frames @ {FPS} fps)")


def main():
    user_args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    no_render = "--no-render" in user_args

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    clear_scene()
    root_col = bpy.context.scene.collection
    env_col = bpy.data.collections.new("Environment")
    bikes_col = bpy.data.collections.new("Cyclists")
    cam_col = bpy.data.collections.new("Camera")
    for c in (env_col, bikes_col, cam_col):
        root_col.children.link(c)

    print("Building Lake Constance 14s procedural scene...")
    build_environment(env_col)

    # Bike 1 (Man, left lane, trailing): matte dark charcoal-slate E-MTB
    rig_man = build_cyclist_rig(
        "Man_EMTB",
        style="emtb",
        bike_col=bikes_col,
        frame_color=(0.17, 0.19, 0.21, 1.0),
        rider_top_color=(0.35, 0.40, 0.30, 1.0),
        helmet_color=(0.14, 0.14, 0.16, 1.0),
    )

    # Bike 2 (Woman, right lane, leading): glossy bronze-brown HoheAcht step-through
    rig_woman = build_cyclist_rig(
        "Woman_AmolaTerra",
        style="amola_step_through",
        bike_col=bikes_col,
        frame_color=(0.45, 0.29, 0.16, 1.0),
        rider_top_color=(0.86, 0.83, 0.78, 1.0),
        helmet_color=(0.90, 0.91, 0.93, 1.0),
    )

    print("Animating cyclists forward across 337 frames (14.00s @ 24fps)...")
    for frame in range(1, TOTAL_FRAMES + 1):
        t_sec = (frame - 1) / FPS
        s_lead = PATH_START_S + t_sec * RIDER_SPEED_MPS
        animate_cyclist(rig_woman, frame, s_lead, lateral_offset=-0.45, crank_phase=0.0)
        animate_cyclist(rig_man, frame, s_lead - BIKE_SPACING_S, lateral_offset=0.65, crank_phase=1.2)

    setup_and_animate_drone(cam_col)
    configure_render()

    blend_path = OUT_DIR / "bodensee_14s_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved Blender scene: {blend_path}")

    if no_render:
        print("--no-render specified; skipping frame rendering and MP4 encoding.")
        return

    bpy.context.scene.render.filepath = str(FRAMES_DIR / "frame_")
    print(f"Rendering {TOTAL_FRAMES} frames at {RENDER_WIDTH}x{RENDER_HEIGHT}...")
    bpy.ops.render.render(animation=True)

    first_frame = FRAMES_DIR / "frame_0001.png"
    layout_first = OUT_DIR / "frame_0001_layout.png"
    if first_frame.exists():
        shutil.copy2(first_frame, layout_first)
        print(f"Saved first frame preview: {layout_first}")

    encode_mp4_segments()
    print("Done! Ready for LTX_2_5_Blender_LayoutToRender_2x7s.ipynb.")


if __name__ == "__main__":
    main()
