# TDAI AlpaSim Bridge

This tool serves an AlpaSim-compatible `sensorsim` gRPC service and forwards RGB camera render requests to the TDAI render API.

It is intended for integrations where AlpaSim owns the closed-loop simulation, map evaluation, physics, and driver loop, while TDAI renders the ego camera image from a Gaussian-splat scene.

## What It Does

- Implements the AlpaSim `SensorsimService` surface needed by runtime RGB rendering.
- Advertises TDAI scene cameras as AlpaSim cameras.
- Converts AlpaSim `render_rgb` requests into TDAI `/render` API calls.
- Supports optional AlpaSim camera calibration overrides.
- Supports pose-frame mapping modes:
  - `global`: pass AlpaSim camera poses directly to TDAI.
  - `reference-local`: fit incoming poses onto the recorded TDAI source camera path.
  - `reference-origin`: align once on the first render request, then preserve AlpaSim map-frame deltas. This is the recommended mode for closed-loop comparison against AlpaSim's map.

This bridge currently renders ego camera imagery only. It intentionally ignores `dynamic_objects` in the render request.

## AlpaSim Requirement

Use this with the AlpaSim branch/PR that adds:

```yaml
simulation_config:
  render_dynamic_objects: false
```

That keeps the RGB request camera pose/intrinsics intact while omitting dynamic object tracks that this bridge does not consume.

## Install

From the AlpaSim checkout:

```bash
python3 -m venv .venv-tdai-bridge
source .venv-tdai-bridge/bin/activate
pip install -e tools/tdai_alpasim_bridge
```

The bridge imports AlpaSim protobufs from the AlpaSim source tree. Pass `--alpasim-grpc-root` or set `ALPASIM_GRPC_ROOT`:

```bash
export ALPASIM_GRPC_ROOT=/path/to/alpasim/src/grpc
```

## Run

Start the bridge alongside AlpaSim. The example below maps AlpaSim `camera_front` to TDAI camera sensor `1`, accepts AlpaSim scene id `scene-00000167`, and starts the TDAI API Docker container for the scene:

```bash
tdai-alpasim-bridge serve /path/to/tdai_scene \
  --run-docker \
  --docker-image <tdai-api-image> \
  --docker-api-port 5500 \
  --api-base-url http://127.0.0.1:5500 \
  --grpc-host 0.0.0.0 \
  --grpc-port 6101 \
  --camera-map camera_front=1 \
  --scene-id scene-00000167 \
  --alpasim-grpc-root /path/to/alpasim/src/grpc \
  --input-pose-frame reference-origin
```

Point AlpaSim's sensorsim endpoint at the bridge, for example:

```yaml
runtime:
  endpoints:
    sensorsim:
      skip: false
      instances:
        - address: 172.17.0.1:6101

simulation_config:
  render_dynamic_objects: false
```

Use the bridge host address that is reachable from the AlpaSim runtime container. On Linux Docker, `172.17.0.1:6101` is commonly the host bridge address.

## Camera Overrides

If AlpaSim's native camera calibration should be advertised to the driver instead of the TDAI source camera calibration, pass:

```bash
--camera-override-path /path/to/camera_overrides.json
```

Schema:

```json
{
  "camera_front": {
    "resolution_w": 1920,
    "resolution_h": 1080,
    "shutter_type": "ROLLING_TOP_TO_BOTTOM",
    "focal_length_x": 555.0,
    "focal_length_y": 898.0,
    "principal_point_x": 947.5,
    "principal_point_y": 748.2,
    "radial_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "tangential_coeffs": [0.0, 0.0],
    "thin_prism_coeffs": [0.0, 0.0, 0.0, 0.0],
    "rig_to_camera": {
      "translation_m": [1.79, 0.11, 1.78],
      "rotation_wxyz": [-0.50, 0.50, -0.49, 0.48]
    }
  }
}
```

The key (`camera_front` above) must match the AlpaSim logical camera id used in `--camera-map`.

## Notes

- The bridge does not alter AlpaSim map evaluation, physics, route following, or metrics.
- Missing skybox coverage in the TDAI scene will appear as unrendered/gray regions in RGB, but does not affect AlpaSim map state.
- If the TDAI RGB appears visually plausible but the AlpaSim map overlay diverges, inspect the pose-frame mode first. For closed-loop runs, prefer `reference-origin`.
