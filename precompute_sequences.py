#!/usr/bin/env python3
"""
Precompute OBJ sequences for the Gauss-Bonnet theorem animation.

1. Load bunny mesh and starting vertex
2. Sort triangles by geodesic distance from start (using Geodesics In Heat)
3. Output frame sequences:
   - bunny_XXXX.obj: Full bunny with red region (growing flood-fill)
   - sphere_XXXX.obj: Unit sphere with Gauss map of the red region
     (with normal displacement for multiply-covered regions)
"""

import argparse
import os
from pathlib import Path

import numpy as np
import potpourri3d as pp3d


def load_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load OBJ mesh; returns V (Nx3), F (Mx3) with 0-based indices."""
    V, F = pp3d.read_mesh(path)
    return V, F


def compute_face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Compute unit face normals for each triangle."""
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    n = np.cross(e1, e2)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    lens = np.where(lens > 1e-12, lens, 1.0)
    return n / lens


def compute_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Compute unit vertex normals as area-weighted average of incident face normals."""
    face_normals = compute_face_normals(V, F)
    face_areas = np.linalg.norm(
        np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1
    ) / 2
    nv = len(V)
    vnorm = np.zeros((nv, 3))
    vweight = np.zeros(nv)
    for i, (a, b, c) in enumerate(F):
        w = face_areas[i]
        vnorm[a] += w * face_normals[i]
        vnorm[b] += w * face_normals[i]
        vnorm[c] += w * face_normals[i]
        vweight[a] += w
        vweight[b] += w
        vweight[c] += w
    vweight = np.where(vweight > 1e-12, vweight, 1.0)
    vnorm = vnorm / vweight[:, np.newaxis]
    lens = np.linalg.norm(vnorm, axis=1, keepdims=True)
    lens = np.where(lens > 1e-12, lens, 1.0)
    return vnorm / lens


def compute_face_centroids(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Compute centroid of each triangle."""
    return np.mean(V[F], axis=1)


def compute_triangle_geodesic_distances(
    V: np.ndarray, F: np.ndarray, start_vert: int
) -> np.ndarray:
    """Compute geodesic distance from start vertex to each vertex."""
    solver = pp3d.MeshHeatMethodDistanceSolver(V, F)
    return solver.compute_distance(start_vert)


def triangle_distance_from_vertices(
    dist: np.ndarray, F: np.ndarray
) -> np.ndarray:
    """Per-triangle distance: take min of vertex distances (for flood-fill order)."""
    return np.min(dist[F], axis=1)


def write_obj(
    path: str,
    V: np.ndarray,
    F: np.ndarray,
    groups: list[tuple[str, np.ndarray]] | None = None,
    mtllib: str | None = None,
) -> None:
    """
    Write OBJ with optional mesh groups.

    groups: list of (name, face_indices) for g/usemtl blocks.
    mtllib: if set, write mtllib directive (for bunny materials).
    """
    with open(path, "w") as f:
        if mtllib:
            f.write(f"mtllib {mtllib}\n")
        f.write("# Generated for Gauss-Bonnet animation\n")
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        if groups:
            for name, face_indices in groups:
                f.write(f"g {name}\n")
                f.write(f"usemtl {name}\n")
                for i in face_indices:
                    # OBJ uses 1-based indices
                    a, b, c = F[i][0] + 1, F[i][1] + 1, F[i][2] + 1
                    f.write(f"f {a} {b} {c}\n")
        else:
            for row in F:
                a, b, c = row[0] + 1, row[1] + 1, row[2] + 1
                f.write(f"f {a} {b} {c}\n")


def create_sphere_mesh( subdivisions: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Create a unit sphere mesh via subdivision of icosahedron."""
    t = (1 + np.sqrt(5)) / 2
    V = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        dtype=float,
    )
    F = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=int,
    )

    def subdivide(V, F):
        nv = len(V)
        edge_mid = {}
        newV = list(V)
        newF = []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in edge_mid:
                m = len(newV)
                newV.append((V[a] + V[b]) / 2)
                edge_mid[key] = m
            return edge_mid[key]

        for a, b, c in F:
            ab = mid(a, b)
            bc = mid(b, c)
            ca = mid(c, a)
            newF.extend(
                [
                    [a, ab, ca],
                    [b, bc, ab],
                    [c, ca, bc],
                    [ab, bc, ca],
                ]
            )

        return np.array(newV), np.array(newF)

    for _ in range(subdivisions):
        V, F = subdivide(V, F)

    # Project to unit sphere
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    V = V / np.where(norms > 1e-10, norms, 1.0)

    return V, F


def _spherical_edge_midpoint(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """
    Compute midpoint on the spherical arc between p_a and p_b.
    Each p = r * n (radius * unit direction). We interpolate radius linearly
    and direction via angle bisector (n_a + n_b normalized) for spherical approx.
    """
    r_a = np.linalg.norm(p_a)
    r_b = np.linalg.norm(p_b)
    n_a = p_a / (r_a + 1e-12)
    n_b = p_b / (r_b + 1e-12)
    r_mid = (r_a + r_b) / 2
    n_sum = n_a + n_b
    n_len = np.linalg.norm(n_sum)
    if n_len < 1e-10:
        # Opposite directions: use average position, project to sphere of r_mid
        p_mid = (p_a + p_b) / 2
        p_len = np.linalg.norm(p_mid)
        return p_mid / (p_len + 1e-12) * r_mid if p_len > 1e-12 else n_a * r_mid
    n_mid = n_sum / n_len
    return n_mid * r_mid


def _subdivide_sphere_mesh(
    V: np.ndarray, F: np.ndarray, max_edge_length: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Subdivide triangles with edges longer than max_edge_length.
    Uses consistent edge splitting so shared edges get the same new vertex.
    """
    V = list(V)
    F = list(F)
    edge_mid_cache: dict[tuple[int, int], int] = {}

    def get_midpoint(ia: int, ib: int) -> int:
        key = (min(ia, ib), max(ia, ib))
        if key not in edge_mid_cache:
            p_mid = _spherical_edge_midpoint(
                np.array(V[ia]), np.array(V[ib])
            )
            idx = len(V)
            V.append(p_mid)
            edge_mid_cache[key] = idx
        return edge_mid_cache[key]

    max_iter = 20
    for _ in range(max_iter):
        to_split = []
        for i, (a, b, c) in enumerate(F):
            lab = np.linalg.norm(np.array(V[b]) - np.array(V[a]))
            lbc = np.linalg.norm(np.array(V[c]) - np.array(V[b]))
            lca = np.linalg.norm(np.array(V[a]) - np.array(V[c]))
            if max(lab, lbc, lca) > max_edge_length:
                to_split.append((i, a, b, c, lab, lbc, lca))
        if not to_split:
            break
        # Process splits (reverse order to preserve indices)
        for i, a, b, c, lab, lbc, lca in reversed(to_split):
            max_len = max(lab, lbc, lca)
            if max_len == lab:
                m = get_midpoint(a, b)
                F[i] = [a, m, c]
                F.append([m, b, c])
            elif max_len == lbc:
                m = get_midpoint(b, c)
                F[i] = [a, b, m]
                F.append([a, m, c])
            else:
                m = get_midpoint(c, a)
                F[i] = [a, b, m]
                F.append([b, c, m])

    return np.array(V), np.array(F)


def build_gauss_sphere_frame(
    V_bunny: np.ndarray,
    F_bunny: np.ndarray,
    vertex_normals: np.ndarray,
    vert_dist: np.ndarray,
    tri_order: np.ndarray,
    n_triangles: int,
    displacement_scale: float = 0.15,
    base_radius: float = 1.0,
    max_edge_length: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a continuous mesh for the Gauss map on the sphere.

    Uses vertex normals so triangles that share an edge on the bunny map to
    spherical triangles that share an edge. Subdivides long edges so triangles
    better approximate spherical arcs (avoiding cutting into sphere/self-intersection).
    """
    if n_triangles <= 0:
        V_s, F_s = create_sphere_mesh(1)
        return V_s * base_radius, F_s

    red_face_indices = tri_order[:n_triangles]
    red_faces = F_bunny[red_face_indices]  # (n_tri, 3)

    # Collect unique vertices and build old_idx -> new_idx mapping
    used_verts = np.unique(red_faces.ravel())
    old_to_new = np.full(len(V_bunny), -1, dtype=int)
    old_to_new[used_verts] = np.arange(len(used_verts))

    # Map each vertex to sphere: position = normal * (1 + displacement * geodesic_dist)
    V_sphere = np.zeros((len(used_verts), 3))
    for i, v_old in enumerate(used_verts):
        n = vertex_normals[v_old]
        d = vert_dist[v_old]
        r = base_radius + displacement_scale * d
        V_sphere[i] = n * r

    # Remap face indices
    F_sphere = old_to_new[red_faces]

    # Subdivide long edges for better spherical approximation
    V_sphere, F_sphere = _subdivide_sphere_mesh(
        V_sphere, F_sphere, max_edge_length
    )

    return V_sphere, F_sphere


def main():
    parser = argparse.ArgumentParser(
        description="Precompute OBJ sequences for Gauss-Bonnet animation"
    )
    parser.add_argument(
        "--bunny",
        default="bunny.obj",
        help="Path to bunny OBJ",
    )
    parser.add_argument(
        "--startvert",
        default="startvert.txt",
        help="Path to file with starting vertex index (0-based)",
    )
    parser.add_argument(
        "--outdir",
        default="frames",
        help="Output directory for frame sequences",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=120,
        help="Number of frames (default 120 for 10s at 12fps)",
    )
    parser.add_argument(
        "--displacement",
        type=float,
        default=0.24,
        help="Normal displacement scale for Gauss sphere multiply-cover",
    )
    parser.add_argument(
        "--max-edge",
        type=float,
        default=0.12,
        help="Max edge length on Gauss sphere before subdivision",
    )
    args = parser.parse_args()

    base = Path(args.outdir)
    base.mkdir(parents=True, exist_ok=True)
    (base / "bunny").mkdir(exist_ok=True)
    (base / "sphere").mkdir(exist_ok=True)

    # Load mesh and start vertex (0-based)
    V, F = load_obj(args.bunny)
    with open(args.startvert) as f:
        start_vert = int(f.read().strip())

    n_faces = len(F)
    print(f"Loaded {len(V)} vertices, {n_faces} faces")
    print(f"Start vertex: {start_vert} (0-based)")

    # Geodesic distances
    print("Computing geodesic distances (heat method)...")
    vert_dist = compute_triangle_geodesic_distances(V, F, start_vert)
    tri_dist = triangle_distance_from_vertices(vert_dist, F)
    tri_order = np.argsort(tri_dist)
    print("Done.")

    vertex_normals = compute_vertex_normals(V, F)

    # Reparameterize by geodesic radius: time ∝ radius
    max_radius = float(np.max(tri_dist))
    sorted_tri_dist = tri_dist[tri_order]
    # For each frame fi, t = fi/(frames-1), target_radius = t * max_radius
    # n_tri = count of triangles with tri_dist <= target_radius
    frame_times = np.linspace(0, 1, args.frames)
    target_radii = frame_times * max_radius
    n_tris_per_frame = np.searchsorted(sorted_tri_dist, target_radii, side="right")
    # Ensure first frame has at least 1 triangle, last has all
    n_tris_per_frame = np.clip(n_tris_per_frame, 1, n_faces)
    n_tris_per_frame[-1] = n_faces  # Last frame always complete

    print(f"Writing {args.frames} frames (parameterized by geodesic radius)...")

    for fi in range(args.frames):
        n_tri = int(n_tris_per_frame[fi])

        # Bunny frame: full mesh with gray/red groups
        red_faces = set(tri_order[:n_tri])
        gray_faces = [i for i in range(n_faces) if i not in red_faces]
        red_face_arr = np.array(sorted(red_faces))
        gray_face_arr = np.array(gray_faces)

        bunny_path = base / "bunny" / f"bunny_{fi:04d}.obj"
        write_obj(
            str(bunny_path),
            V,
            F,
            groups=[
                ("base", gray_face_arr),
                ("red", red_face_arr),
            ],
            mtllib="materials.mtl",
        )

        # Sphere frame: Gauss map with displacement (continuous surface via vertex normals)
        V_s, F_s = build_gauss_sphere_frame(
            V,
            F,
            vertex_normals,
            vert_dist,
            tri_order,
            n_tri,
            displacement_scale=args.displacement,
            max_edge_length=args.max_edge,
        )
        sphere_path = base / "sphere" / f"sphere_{fi:04d}.obj"
        write_obj(str(sphere_path), V_s, F_s)

        if (fi + 1) % 20 == 0 or fi == 0:
            print(f"  Frame {fi + 1}/{args.frames}: {n_tri} triangles (r={target_radii[fi]:.4f})")

    # Write MTL for bunny (base/turquoise and red materials)
    mtl_path = base / "bunny" / "materials.mtl"
    with open(mtl_path, "w") as f:
        f.write("newmtl base\n")
        f.write("Kd 0.4 0.85 0.9\n")
        f.write("Ka 0.2 0.4 0.45\n\n")
        f.write("newmtl red\n")
        f.write("Kd 0.9 0.2 0.2\n")
        f.write("Ka 0.3 0.1 0.1\n")

    print(f"\nDone. Frames in {base}")
    print(f"  Bunny: {base / 'bunny'}")
    print(f"  Sphere: {base / 'sphere'}")


if __name__ == "__main__":
    main()
