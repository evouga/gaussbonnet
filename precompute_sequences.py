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
import heapq
from pathlib import Path

import numpy as np
import potpourri3d as pp3d
import trimesh


def load_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load OBJ mesh; returns V (Nx3), F (Mx3) with 0-based indices."""
    V, F = pp3d.read_mesh(path)
    return V, F


def loop_subdivide(V: np.ndarray, F: np.ndarray, iterations: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Apply Loop subdivision to upsample and smooth the mesh."""
    V_new, F_new = trimesh.remesh.subdivide_loop(V, F, iterations=iterations)
    return np.array(V_new), np.array(F_new)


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


def _build_edge_face_map(F: np.ndarray) -> dict[tuple[int, int], list[int]]:
    """Map edge (min, max) -> list of face indices that use it."""
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F):
        for u, v in [(a, b), (b, c), (c, a)]:
            key = (min(u, v), max(u, v))
            edge_faces.setdefault(key, []).append(fi)
    return edge_faces


def _build_face_neighbors(F: np.ndarray, edge_faces: dict) -> list[list[int]]:
    """Precompute face_neighbors[fi] = list of neighbor face indices."""
    n_faces = len(F)
    face_neighbors: list[set[int]] = [set() for _ in range(n_faces)]
    for faces in edge_faces.values():
        for fi in faces:
            for fj in faces:
                if fi != fj:
                    face_neighbors[fi].add(fj)
    return [list(s) for s in face_neighbors]


def _compute_spherical_face_areas(
    F: np.ndarray,
    vertex_normals: np.ndarray,
    vert_dist: np.ndarray,
    base_radius: float,
    displacement_scale: float,
) -> np.ndarray:
    """Precompute spherical triangle areas (Gauss map at layer 0) for each bunny face."""
    r = base_radius + displacement_scale * vert_dist
    p0 = vertex_normals[F[:, 0]] * r[F[:, 0]].reshape(-1, 1)
    p1 = vertex_normals[F[:, 1]] * r[F[:, 1]].reshape(-1, 1)
    p2 = vertex_normals[F[:, 2]] * r[F[:, 2]].reshape(-1, 1)
    # Area = 0.5 * |cross(p1-p0, p2-p0)|
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    return areas


def _remove_slivers_by_collapse(
    V: np.ndarray, F: np.ndarray, min_area_ratio: float = 1e-4
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove sliver triangles via iterative edge collapse.
    Collapses shortest edge of faces with area < min_area_ratio * median_area.
    Deterministic for temporal coherence.
    """
    V = np.array(V, dtype=float)
    F = np.array(F, dtype=int)

    def edge_len(a: int, b: int) -> float:
        return np.linalg.norm(V[b] - V[a])

    def compute_areas(F_arr: np.ndarray) -> np.ndarray:
        e1 = V[F_arr[:, 1]] - V[F_arr[:, 0]]
        e2 = V[F_arr[:, 2]] - V[F_arr[:, 0]]
        return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)

    max_iter = 50
    for _ in range(max_iter):
        areas = compute_areas(F)
        median_a = np.median(areas[areas > 1e-12]) if np.any(areas > 1e-12) else 1e-6
        threshold = min_area_ratio * median_a
        slivers = np.where(areas < threshold)[0]
        if len(slivers) == 0:
            break

        fi = int(slivers[0])
        a, b, c = F[fi]
        lab, lbc, lca = edge_len(a, b), edge_len(b, c), edge_len(c, a)
        if lab <= lbc and lab <= lca:
            v_remove, v_keep = b, a
        elif lbc <= lab and lbc <= lca:
            v_remove, v_keep = c, b
        else:
            v_remove, v_keep = a, c

        V[v_keep] = 0.5 * (V[v_keep] + V[v_remove])
        F[F == v_remove] = v_keep
        degenerate = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
        F = F[~degenerate]
        if len(F) == 0:
            break

    return V, F


def _compute_gauss_normals_layer0(
    F: np.ndarray,
    vertex_normals: np.ndarray,
    vert_dist: np.ndarray,
    base_radius: float,
    displacement_scale: float,
    layer_jump: float,
) -> np.ndarray:
    """Precompute Gauss map face normals at layer 0 for all faces (vectorized)."""
    r = base_radius + displacement_scale * vert_dist
    p0 = vertex_normals[F[:, 0]] * r[F[:, 0]].reshape(-1, 1)
    p1 = vertex_normals[F[:, 1]] * r[F[:, 1]].reshape(-1, 1)
    p2 = vertex_normals[F[:, 2]] * r[F[:, 2]].reshape(-1, 1)
    n = np.cross(p1 - p0, p2 - p0)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln = np.where(ln > 1e-12, ln, 1.0)
    normals = n / ln
    # Fallback for degenerate faces
    degenerate = np.linalg.norm(n, axis=1) < 1e-12
    normals[degenerate] = vertex_normals[F[degenerate, 0]]
    return normals


def _dijkstra_triangle_order(
    F: np.ndarray,
    tri_dist: np.ndarray,
    face_neighbors: list[list[int]],
    gauss_normals: np.ndarray,
    start_vert: int,
    orientation_penalty: float,
    sliver_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Order triangles by Dijkstra from source triangles containing start_vert.
    Edge cost = max(0, tri_dist[neighbor] - tri_dist[current]) + orientation_penalty if orientations differ.
    """
    n_faces = len(F)
    # Source faces: those containing start_vert
    sources = [fi for fi in range(n_faces) if start_vert in F[fi]]
    if not sources:
        sources = [np.argmin(tri_dist)]

    dist = np.full(n_faces, np.inf)
    for s in sources:
        dist[s] = 0.0

    pq = [(0.0, s) for s in sources]
    heapq.heapify(pq)
    visited = np.zeros(n_faces, dtype=bool)
    order: list[int] = []

    while pq and len(order) < n_faces:
        d, fi = heapq.heappop(pq)
        if visited[fi]:
            continue
        visited[fi] = True
        if sliver_mask is None or not sliver_mask[fi]:
            order.append(fi)

        n_self = gauss_normals[fi]
        for nfi in face_neighbors[fi]:
            if visited[nfi]:
                continue
            geo_cost = max(0.0, float(tri_dist[nfi] - tri_dist[fi]))
            n_neighbor = gauss_normals[nfi]
            orient_penalty = orientation_penalty if np.dot(n_self, n_neighbor) < -0.01 else 0.0
            edge_cost = geo_cost + orient_penalty
            new_dist = dist[fi] + edge_cost
            if new_dist < dist[nfi]:
                dist[nfi] = new_dist
                heapq.heappush(pq, (new_dist, nfi))

    # Add any unvisited faces (disconnected components), excluding slivers
    for fi in range(n_faces):
        if not visited[fi] and (sliver_mask is None or not sliver_mask[fi]):
            order.append(fi)
            dist[fi] = np.inf  # Never reached

    return np.array(order), dist


def _gauss_face_normal(
    vertex_normals: np.ndarray,
    vert_dist: np.ndarray,
    face: np.ndarray,
    base_radius: float,
    displacement_scale: float,
    layer: int,
    layer_jump: float,
) -> np.ndarray:
    """Unit normal of the spherical triangle (face normal on Gauss sphere)."""
    def pos(v):
        n = vertex_normals[v]
        r = base_radius + displacement_scale * vert_dist[v] + layer_jump * layer
        return n * r
    p0, p1, p2 = pos(face[0]), pos(face[1]), pos(face[2])
    n = np.cross(p1 - p0, p2 - p0)
    ln = np.linalg.norm(n)
    return n / (ln + 1e-12) if ln > 1e-12 else vertex_normals[face[0]]


def build_gauss_sphere_frame(
    V_bunny: np.ndarray,
    F_bunny: np.ndarray,
    vertex_normals: np.ndarray,
    vert_dist: np.ndarray,
    tri_order: np.ndarray,
    n_triangles: int,
    face_neighbors: list[list[int]],
    edge_faces: dict,
    displacement_scale: float = 0.15,
    base_radius: float = 1.0,
    max_edge_length: float = 0.12,
    layer_jump: float = 0.02,
    min_area_ratio: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a continuous mesh for the Gauss map on the sphere.

    Uses vertex normals and layer indices to avoid clipping at orientation
    flip boundaries. Quadrilaterals bridge edges between different layers.
    """
    if n_triangles <= 0:
        V_s, F_s = create_sphere_mesh(1)
        return V_s * base_radius, F_s

    red_face_indices = tri_order[:n_triangles]
    red_set = set(red_face_indices)

    # Assign layer index to each red face (in add order)
    layer_index = np.full(len(F_bunny), -1, dtype=int)
    normal_cache: dict[tuple[int, int], np.ndarray] = {}

    def get_face_normal(face_idx: int, L: int) -> np.ndarray:
        key = (face_idx, L)
        if key not in normal_cache:
            normal_cache[key] = _gauss_face_normal(
                vertex_normals, vert_dist, F_bunny[face_idx],
                base_radius, displacement_scale, L, layer_jump
            )
        return normal_cache[key]

    for idx in range(n_triangles):
        fi = red_face_indices[idx]
        neighbors: list[tuple[int, int]] = [
            (nfi, layer_index[nfi]) for nfi in face_neighbors[fi]
            if nfi in red_set and layer_index[nfi] >= 0
        ]

        if not neighbors:
            layer_index[fi] = 0
        else:
            # Compare orientation with each neighbor (at neighbor's layer)
            same_orientation_layers: list[int] = []
            for nfi, nl in neighbors:
                n_self = get_face_normal(fi, nl)
                n_neighbor = get_face_normal(nfi, nl)
                if np.dot(n_self, n_neighbor) >= -0.01:
                    same_orientation_layers.append(nl)

            if not same_orientation_layers:
                # Opposite to ALL neighbors: increment layer
                max_layer = max(nl for _, nl in neighbors)
                layer_index[fi] = max_layer + 1
            else:
                # Same orientation as at least one: use lowest layer among those
                layer_index[fi] = min(same_orientation_layers)

    # Build mesh with vertex-per-(bunny_vertex, layer) and quads at layer boundaries
    def vertex_position(v: int, L: int) -> np.ndarray:
        n = vertex_normals[v]
        r = base_radius + displacement_scale * vert_dist[v] + layer_jump * L
        return n * r

    vkey_to_idx: dict[tuple[int, int], int] = {}
    V_sphere: list[np.ndarray] = []
    F_sphere: list[tuple[int, int, int]] = []
    processed_edges: set[tuple[tuple[int, int], int, int]] = set()

    def get_vertex(v: int, L: int) -> int:
        key = (v, L)
        if key not in vkey_to_idx:
            vkey_to_idx[key] = len(V_sphere)
            V_sphere.append(vertex_position(v, L))
        return vkey_to_idx[key]

    for idx in range(n_triangles):
        fi = red_face_indices[idx]
        face = F_bunny[fi]
        L = layer_index[fi]
        ia = get_vertex(face[0], L)
        ib = get_vertex(face[1], L)
        ic = get_vertex(face[2], L)
        F_sphere.append((ia, ib, ic))

        # Add quads for edges shared with different-layer neighbors
        for ei in range(3):
            a, b = face[ei], face[(ei + 1) % 3]
            key = (min(a, b), max(a, b))
            for nfi in edge_faces.get(key, []):
                if nfi != fi and nfi in red_set:
                    nL = layer_index[nfi]
                    if nL != L:
                        lo, hi = min(L, nL), max(L, nL)
                        edge_key = (key, lo, hi)
                        if edge_key not in processed_edges:
                            processed_edges.add(edge_key)
                            v0_lo = get_vertex(a, lo)
                            v1_lo = get_vertex(b, lo)
                            v0_hi = get_vertex(a, hi)
                            v1_hi = get_vertex(b, hi)
                            # Quad (v0_lo, v1_lo, v1_hi, v0_hi) diagonalized
                            F_sphere.append((v0_lo, v1_lo, v1_hi))
                            F_sphere.append((v0_lo, v1_hi, v0_hi))

    V_out = np.array(V_sphere)
    F_out = np.array(F_sphere)

    # Subdivide long edges for better spherical approximation
    V_out, F_out = _subdivide_sphere_mesh(V_out, F_out, max_edge_length)

    # Remove sliver triangles (causes visual artifacts)
    V_out, F_out = _remove_slivers_by_collapse(V_out, F_out, min_area_ratio=min_area_ratio)

    return V_out, F_out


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
    parser.add_argument(
        "--layer-jump",
        type=float,
        default=0.02,
        help="Discrete displacement jump between layers at orientation flips",
    )
    parser.add_argument(
        "--orientation-penalty",
        type=float,
        default=0.3,
        help="Dijkstra penalty when crossing to opposite Gauss map orientation",
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=1e-4,
        help="Exclude/collapse triangles with area < this ratio of median (sliver removal)",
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

    # Loop subdivision: upsample and smooth
    print("Applying Loop subdivision (1 iteration)...")
    V, F = loop_subdivide(V, F, iterations=1)
    n_faces = len(F)
    print(f"Loaded {len(V)} vertices, {n_faces} faces (after subdivision)")
    print(f"Start vertex: {start_vert} (0-based)")

    # Geodesic distances
    print("Computing geodesic distances (heat method)...")
    vert_dist = compute_triangle_geodesic_distances(V, F, start_vert)
    tri_dist = triangle_distance_from_vertices(vert_dist, F)
    print("Done.")

    # Precompute adjacency and Gauss normals
    print("Precomputing adjacency and Gauss map normals...")
    vertex_normals = compute_vertex_normals(V, F)
    edge_faces = _build_edge_face_map(F)
    face_neighbors = _build_face_neighbors(F, edge_faces)
    gauss_normals = _compute_gauss_normals_layer0(
        F, vertex_normals, vert_dist,
        base_radius=1.0, displacement_scale=args.displacement, layer_jump=args.layer_jump
    )
    # Precompute sliver mask: exclude bunny triangles that map to near-zero area on sphere
    spherical_areas = _compute_spherical_face_areas(
        F, vertex_normals, vert_dist,
        base_radius=1.0, displacement_scale=args.displacement
    )
    median_area = np.median(spherical_areas[spherical_areas > 1e-12])
    sliver_mask = spherical_areas < (args.min_area_ratio * median_area)
    n_slivers = int(np.sum(sliver_mask))
    if n_slivers > 0:
        print(f"Excluding {n_slivers} sliver triangles from flood-fill")
    print("Done.")

    # Dijkstra ordering: prefer same orientation before crossing curvature boundaries
    print("Running Dijkstra for triangle ordering...")
    tri_order, dijkstra_dist = _dijkstra_triangle_order(
        F, tri_dist, face_neighbors, gauss_normals,
        start_vert, args.orientation_penalty, sliver_mask
    )
    # Costs in Dijkstra exploration order (roughly increasing)
    costs_in_order = np.where(
        np.isfinite(dijkstra_dist[tri_order]),
        dijkstra_dist[tri_order],
        np.inf
    )
    max_cost = float(np.max(dijkstra_dist[np.isfinite(dijkstra_dist)])) if np.any(np.isfinite(dijkstra_dist)) else 1.0

    # Reparameterize by cost: time ∝ cost (Dijkstra exploration)
    frame_times = np.linspace(0, 1, args.frames)
    target_costs = frame_times * max_cost
    n_tris_per_frame = np.searchsorted(costs_in_order, target_costs, side="right")
    n_valid = len(tri_order)
    n_tris_per_frame = np.clip(n_tris_per_frame, 1, n_valid)
    n_tris_per_frame[-1] = n_valid

    print(f"Writing {args.frames} frames (parameterized by Dijkstra cost)...")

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
            face_neighbors,
            edge_faces,
            displacement_scale=args.displacement,
            max_edge_length=args.max_edge,
            layer_jump=args.layer_jump,
            min_area_ratio=args.min_area_ratio,
        )
        sphere_path = base / "sphere" / f"sphere_{fi:04d}.obj"
        write_obj(str(sphere_path), V_s, F_s)

        if (fi + 1) % 20 == 0 or fi == 0:
            print(f"  Frame {fi + 1}/{args.frames}: {n_tri} triangles (cost={target_costs[fi]:.2f})")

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
