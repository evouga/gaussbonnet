# Gauss-Bonnet Theorem Animation

A 10-second animation illustrating the Gauss-Bonnet theorem: a red region flood-fills the Stanford bunny (left) while its Gauss map grows on a unit sphere (right).

## Setup

```bash
pip install -r requirements.txt
```

## Workflow

### 1. Precompute OBJ sequences

```bash
python precompute_sequences.py
```

Options:
- `--frames 120` — Number of frames (default 120 for 10s at 12fps)
- `--outdir frames` — Output directory
- `--displacement 0.12` — Normal displacement scale for multiply-covered regions on the sphere
- `--max-edge 0.12` — Max edge length on Gauss sphere before subdivision (reduces cutting/self-intersection)
- `--layer-jump 0.08` — Discrete displacement jump between layers at orientation flips (reduces clipping)
- `--orientation-penalty 0.3` — Dijkstra penalty when crossing to opposite Gauss map orientation (reduces curvature sign flips)
- `--min-area-ratio 1e-4` — Exclude/collapse sliver triangles (area < ratio × median) to reduce visual artifacts

The flood-fill uses Dijkstra: cost = geodesic distance change + orientation penalty when crossing curvature boundaries. Time increases roughly proportionally to Dijkstra cost.

Output:
- `frames/bunny/bunny_XXXX.obj` — Full bunny with red (flood-filled) and gray regions
- `frames/sphere/sphere_XXXX.obj` — Gauss map patches on the sphere (with displacement)

### 2. Render in Blender

Open Blender, go to **Scripting**, open `blender_render_animation.py`, and run it. Or:

```bash
blender --python blender_render_animation.py
```

The script will:
- Preload all frame meshes
- Create bunny (left) and sphere (right) objects
- Add a wireframe sphere backdrop for the Gauss map
- Set up camera and lights
- Register a frame-change handler to swap meshes per frame

Scrub the timeline to preview; use **Render > Render Animation** (Ctrl+F12) to render.

## Customization

- **Camera**: Adjust `cam.location` and `cam.rotation_euler` in `blender_render_animation.py`
- **Positions**: `BUNNY_OFFSET`, `SPHERE_OFFSET`, `SPHERE_SCALE`
- **Start vertex**: Edit `startvert.txt` (0-based vertex index)
