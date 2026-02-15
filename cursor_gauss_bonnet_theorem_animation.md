# Gauss-Bonnet theorem animation
_Exported on 2/15/2026 at 11:47:34 CST from Cursor (2.4.37)_

---

**User**

I need a 10-second animation for a talk that illustrates the Gauss-Bonnet theorem. My vision for this animation is the following: on the left, we have the Stanford bunny. A red dot slowly flood-fills the bunny. As the red region grows, we see the image of that region via the Gauss map growing on a unit sphere on the right.

I have a high-quality (manifold, Delaunay) bunny.obj and a vertex index in startvert.txt where I want the red region to start.

==========

I'm thinking of the following approach (but feel free to suggest something better)!

1. First, precompute an .obj sequence for the red region growing on the bunny / sphere. This can be done by:
- sorting the triangles by geodesic distance from the starting vertex (any reasonable approach here is fine; e.g. estimating the geodesic distance of the triangle centroids using Geodesics In Heat);
- add one triangle at a time to a mesh of the red region on the bunny, and to its image on the Gauss sphere. Apply a normal displacement proportional to geodesic distance so that we can see places where the Gauss map multiply-covers the sphere.

2. Create a Blender scene that ingests the above .obj sequences and renders the animation. (If you cannot find the best placement and orientation of the camera in the scene, that is fine; I can do this part.)

---

**Cursor**

Exploring the project structure and locating the bunny mesh and starting vertex.


Creating the implementation plan and starting implementation.


Adding the full unit sphere as a backdrop for the Gauss map and fixing frame-index logic:


Creating the Blender script:


Simplifying the Blender script: preloading all meshes and swapping mesh data on frame change.


Keeping cached meshes alive when removing their objects:


Running the precompute script to verify it works:


Adding a README and fixing the Blender script to auto-detect frame count.


Regenerating the full 120-frame sequence for the 10-second animation and adding a README.


Checking whether the precompute script adds mtllib correctly:


Adding mtllib directly in `write_obj` when writing grouped meshes:


Summary of what’s set up:

## Summary

### 1. **Precompute script** (`precompute_sequences.py`)

- Loads `bunny.obj` and the start vertex from `startvert.txt` (vertex 892).
- Uses **Geodesics in Heat** (via `potpourri3d`) for geodesic distances from the start vertex.
- Sorts triangles by minimum vertex distance for flood-fill order.
- Writes OBJ sequences:
  - **Bunny**: full mesh with `gray` and `red` groups (red = flood-filled region).
  - **Sphere**: Gauss map as small triangles on the unit sphere, with normal displacement proportional to geodesic distance so multiply-covered regions are visible.
- Uses a power-law spacing (`^0.7`) so more triangles are added early in the animation.

### 2. **Blender script** (`blender_render_animation.py`)

- Loads all frame meshes at startup.
- Registers a frame-change handler to swap bunny and sphere meshes per frame.
- Adds a wireframe sphere behind the Gauss map patches.
- Sets up camera and lights (you can tweak placement).

### Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Precompute (120 frames ≈ 10 s at 12 fps)
python precompute_sequences.py

# 3. In Blender: Scripting → open blender_render_animation.py → Run Script
# Or: blender --python blender_render_animation.py
```

### Files

| File | Purpose |
|------|---------|
| `precompute_sequences.py` | Geodesic sort, OBJ sequence generation |
| `blender_render_animation.py` | Blender scene setup and frame handler |
| `requirements.txt` | `numpy`, `potpourri3d` |
| `frames/bunny/`, `frames/sphere/` | Output OBJ sequences |

### Options

- **`--frames`**: Number of frames (default 120).
- **`--displacement`**: Normal displacement scale for multiply-covered regions (default 0.12).
- **`--startvert`**: Path to file with start vertex index.

Camera position and orientation can be adjusted in the Blender script around lines 163–165.

---

**User**

Thanks! Please try to fix the following issues with the implementation:

1. Please assume that the input vertex index is 0-indexed rather than 1-indexed.

2. The image of the red region via the Gauss map needs to be a continuous surface, not a triangle soup. For example, use vertex normals when mapping each triangle so that triangles on the bunny that share an edge map to spherical triangles that share an edge.

3. In the blender scene:
- please rotate the bunny by 90 degrees about the x-axis;
- scale the bunny so that the sphere on the right is roughly 70% the size of the bounding sphere of the bunny;
- bring the bunny and sphere ~50% closer together.

---

**Cursor**

Implementing all three fixes.


Summary of changes:

## 1. 0-indexed start vertex

- `startvert.txt` is now interpreted as 0-based.
- The value is used directly (no subtraction).
- `startvert.txt` still contains `892`; if you previously used 1-based indexing, change it to `891` for the same vertex.

## 2. Continuous Gauss map surface

- The Gauss map now uses **vertex normals** instead of face normals.
- Shared edges on the bunny map to shared edges on the sphere.
- Implementation:
  - Compute area-weighted vertex normals.
  - Map each vertex to `vertex_normal * (1 + displacement_scale * geodesic_distance)`.
  - Reuse the bunny’s face connectivity for the sphere mesh.
  - Build a compact mesh with only vertices used in the red region.

## 3. Blender scene updates

- **Bunny rotation**: 90° about the x-axis (`rotation_euler = (π/2, 0, 0)`).
- **Bunny scale**: Bounding sphere radius is computed; bunny is scaled so the sphere is about 70% of that radius (`scale = (SPHERE_SCALE/0.7) / r_bunny`).
- **Positions**: Objects moved 50% closer: offsets changed from ±2.5 to ±1.25.

The 120-frame sequence has been regenerated with these updates.

---

**User**

Great, the previous issues are now fixed.
 
1. The surface on the Gauss sphere sometimes cuts into the sphere mesh, and sometimes self-intersects, due to a single linear triangle poorly-approximating what should be a spherical triangle. 

Please try to fix this issue: for instance, by splitting/subdividing triangles on the Gauss map whose edge are too long, and then repositioning the added vertices. Please do this in a way that doesn't introduce gaps or discontinuities on the surface interior.

2. The animation plays too quickly at the beginning of the flood-fill compared to the end. Please reparameterize the animation timeline so that time increases *roughly* proportionally to the geodesic radius of the red region.

---

**Cursor**

Implementing both fixes: subdividing long edges on the Gauss sphere and reparameterizing the animation by geodesic radius.


Summary of changes:

## 1. Gauss sphere subdivision

- **`_spherical_edge_midpoint`**: Computes the midpoint on the spherical arc between two points `p_a` and `p_b` by interpolating radius linearly and direction via the angle bisector `(n_a + n_b) / |n_a + n_b|`.
- **`_subdivide_sphere_mesh`**: Iteratively splits triangles whose edges exceed `max_edge_length` (default 0.12):
  - Uses an edge cache so shared edges get the same new vertex.
  - Places new vertices on the spherical arc between endpoints.
  - Repeats until no edge exceeds the threshold (up to 20 iterations).

This keeps the Gauss map surface continuous and reduces cutting into the sphere and self-intersections.

## 2. Animation reparameterization by geodesic radius

- **Before**: Frame indices used a power-law spacing (`^0.7`), so more triangles were added early.
- **After**: For each frame `fi`, `t = fi / (frames-1)` and `target_radius = t * max_radius`. The number of triangles is the count with `tri_dist <= target_radius`.
- The flood-fill front advances roughly linearly in geodesic distance over time.

## New option

- **`--max-edge 0.12`**: Maximum edge length on the Gauss sphere before subdivision. Smaller values give finer meshes and better spherical approximation but increase vertex/face count.

---

**User**

This is starting to look good! A few more requests:

- In Blender, the same rotation should be applied to the surface on the sphere as is applied to the bunny.
- Increase the rate at which the Gauss sphere surface displaces from the sphere (maybe double the current rate?) so that it is easier to see where the surface folds over.
- Give the Gauss sphere surface a two-sided material with different colors (red and blue, say), again so that it is easier to see fold-overs.
- Slightly shrink the sphere and sphere surface (maybe to 80% of its current size).
- Set all objects in the Blender scene to be smooth-shaded and add an environment light.
- Color the non-red portions of the bunny a more interesting color (light cyan/turquoise perhaps).
- Try to adjust the camera so that the bunny and sphere are nicely in frame.

---

**Cursor**

Implementing the requested changes.


Summary of changes:

## Precompute (`precompute_sequences.py`)

1. **Displacement**: Default increased from 0.12 to 0.24.
2. **Bunny base color**: Non-red region changed from gray to light cyan/turquoise (Kd 0.4, 0.85, 0.9). Material name updated from `gray` to `base` in the MTL.

## Blender (`blender_render_animation.py`)

1. **Rotation**: Gauss sphere surface and wireframe sphere backdrop now use the same 90° x-axis rotation as the bunny.
2. **Sphere scale**: `SPHERE_SCALE` reduced from 1.0 to 0.8.
3. **Two-sided Gauss sphere material**: Red on front faces, blue on back faces (via Geometry → Backfacing → Mix Shader).
4. **Smooth shading**: All mesh objects set to smooth shading.
5. **Environment light**: World background node added with light gray (0.7, 0.75, 0.8) and strength 0.4.
6. **Bunny base color**: Fallback material set to light cyan/turquoise (0.4, 0.85, 0.9).
7. **Camera**: Position set to (0, -4.5, 2.8) and rotation to (1.15, 0, 0) to frame both objects.

Regenerate frames with:

```bash
python precompute_sequences.py --frames 120
```

---

**User**

The two-sided material created for the spherical surface mesh only renders correctly on the first frame of the animation. There appears to be a bug where the frame change handler does not re-apply the material to the object on the next frame.

There is a second, unrelated issue: at edges of the spherical mesh where the triangle orientation switches sign, the two "layers" of the surface have very similar normal displacement and the triangles clip through each other. Here is one way to fix this issue:
- keep track of a "layer index" for every triangle added to the red region.
- when adding a triangle to the red region / spherical image of the red region, if that triangle has opposite orientation on the Gauss sphere than its neighbor with highest "layer index", apply a discrete jump to the normal displacement of that triangle and increment its layer index.
- otherwise, the new triangle has the same layer index as its neighbor of highest index.
- to keep the mesh continuous, duplicate the edge shared by two triangles of different layer indices and connect the two edge copies with a quadrilateral (diagonalized into two triangles).

---

**Cursor**

Implementing both fixes: re-applying the sphere material in the frame handler, then adding layer-index logic and quad bridging in the precompute script.


Implementing the layer-index logic and quad bridging:


Fixing orientation comparison and adding the `layer_jump` argument:


Summary of changes:

## 1. Blender material fix

The frame-change handler now re-applies the two-sided material after swapping mesh data:

```python
if sphere_obj and mesh_cache_sphere[frame]:
    sphere_obj.data = mesh_cache_sphere[frame]
    sphere_mat = bpy.data.materials.get("gauss_sphere")
    if sphere_mat:
        sphere_obj.data.materials.clear()
        sphere_obj.data.materials.append(sphere_mat)
```

## 2. Layer index and quad bridging (precompute)

- **Layer index**: Each triangle gets a layer index. When adding a triangle, its neighbors in the red region are checked. If its Gauss map normal is opposite to the neighbor with the highest layer (dot < -0.01), its layer is set to `max_layer + 1`; otherwise it uses the same layer.
- **Displacement**: `r = base_radius + displacement_scale * geodesic_dist + layer_jump * layer_index`
- **Quad bridging**: For edges shared by triangles with different layers, the edge is duplicated and a quad is added between the two layers, then split into two triangles.
- **Vertex duplication**: Vertices are stored per `(bunny_vertex, layer)` so each layer has its own positions.

## New option

- **`--layer-jump 0.08`**: Extra displacement per layer at orientation flips (default 0.08).

Regenerate frames with:

```bash
python precompute_sequences.py --frames 120
```

The 120-frame run may take several minutes because of the layer logic and subdivision.

---

**User**

Sorry, I just realized a problem with the approach I suggested.

A new triangle's layer index should be incremented only if its orientation is different than *all* of its neighbors. Otherwise it should have the layer index of the neighbor with same orientation of lowest index.

---

**Cursor**

Updated the layer logic as follows:

- **Opposite to all neighbors** → `layer = max(neighbor layers) + 1`
- **Same orientation as at least one neighbor** → `layer = min(layer of neighbors with same orientation)`

---

**User**

The orientation switches back and forth too much during the flood-fill, so let's try the following modification:

Instead of adding triangles in order of increasing geodesic distance, please run Dijkstra, with the cost of moving from a triangle to its neighbor equal to the difference in geodesic distance *plus* a penalty if the orientations of the Gauss map of the two triangles differ. (Make this penalty a tunable parameter.) The goal here is to prefer to grow the red region in directions that have the same Gaussian curvature sign before crossing into regions of opposite curvature.

Also, the precompute_sequences script has become quite slow: please try to optimize the code a bit by e.g. precomputing adjacency data structures.


---

**Cursor**

Summary of changes:

## 1. Dijkstra ordering with orientation penalty

- **Replaced** geodesic-distance sort with Dijkstra from triangles containing the start vertex.
- **Edge cost** from face `f` to neighbor `n`:
  - `geo_cost = max(0, tri_dist[n] - tri_dist[f])`
  - `orient_penalty = orientation_penalty` if Gauss map normals differ (dot < -0.01)
  - `total = geo_cost + orient_penalty`
- **New option**: `--orientation-penalty 0.3` (default). Higher values delay crossing curvature boundaries.

## 2. Precomputed adjacency and optimizations

- **`_build_edge_face_map`**: Built once and reused.
- **`_build_face_neighbors`**: `face_neighbors[fi]` = list of neighbor faces (via sets for deduplication).
- **`_compute_gauss_normals_layer0`**: Vectorized Gauss map normals at layer 0 for Dijkstra.
- **`build_gauss_sphere_frame`**: Takes precomputed `face_neighbors` and `edge_faces` instead of rebuilding them each call.

## 3. Frame parameterization

- Frames are parameterized by Dijkstra cost instead of geodesic radius.
- For frame `t`, `target_cost = t * max_cost` and `n_tri` = number of triangles with cost ≤ `target_cost`.

---

**User**

Please run one round of Loop subdivision as a preprocessing step on the bunny, to upsample and smooth the input mesh.

---

**Cursor**

Loop subdivision is now applied as a preprocessing step. The mesh goes from 2823 vertices / 5642 faces to 11286 vertices / 22568 faces after one iteration. The original vertices are kept, so the start vertex index remains valid.

---

**User**

Sliver triangles on the sphere (with area very close to 0) are causing visual artifacts. I am not sure the best way to fix this issue. Maybe simply delete them from the spherical mesh (via edge collapse) before computing the normal displacements? This needs to be done in a way that doesn't create a temporally incoherent animation.

---

**Cursor**


Implementing sliver removal: excluding bunny triangles that map to slivers from the red region, and collapsing sliver faces on the sphere mesh.



Adding sliver exclusion to Dijkstra and applying sliver removal to the sphere mesh.



Summary of the sliver handling:

## 1. Pre-filter: exclude slivers from the flood-fill

- Compute spherical area for each bunny triangle (Gauss map at layer 0).
- Mark slivers as `area < min_area_ratio × median_area`.
- In Dijkstra, slivers are traversed but never added to `tri_order`.
- They never appear in the red region on the bunny or on the sphere.
- This keeps the animation consistent over time.

## 2. Post-process: edge collapse on the sphere mesh

- After subdivision, run iterative edge collapse on the sphere mesh.
- For each sliver (area below threshold), collapse its shortest edge.
- Merge the two edge vertices to the midpoint and remove degenerate faces.
- Deterministic: always collapse the first sliver in index order.
- Same input mesh yields the same output.

## New option

- **`--min-area-ratio 1e-4`**: Triangles with area below this fraction of the median are treated as slivers (excluded from the flood-fill and collapsed on the sphere).

