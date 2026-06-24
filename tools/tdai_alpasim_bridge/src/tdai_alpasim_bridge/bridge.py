from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import sys
from threading import Lock
from typing import Any, Callable

import grpc
import numpy as np

from .api import DockerContainer, TdaiApiClient, TdaiApiError, start_docker_container, stop_docker_container
from .discovery import FramePose, SceneLayout, SensorPoses, discover_scene_layout, to_container_path


DEFAULT_ALPASIM_LOGICAL_CAMERA = "camera_front_wide_120fov"
POSE_ALIGNMENT_MIN_SAMPLES = 3
POSE_ALIGNMENT_MAX_SAMPLES = 12


@dataclass(frozen=True)
class BridgeOptions:
    scene_dir: Path
    api_base_url: str
    grpc_host: str
    grpc_port: int
    config_path: Path | None
    container_data_dir: str
    container_scene_root: Path | None
    startup_timeout_sec: float
    alpasim_grpc_root: Path | None
    scene_ids: list[str]
    camera_mappings: list[str]
    reference_sensor: str | None
    run_docker: bool
    docker_image: str | None
    docker_api_port: int
    docker_viewer_port: int
    input_pose_frame: str
    input_time_frame: str
    camera_override_path: Path | None
    quiet: bool = False


@dataclass
class _ProtoModules:
    common_pb2: Any
    sensorsim_pb2: Any
    sensorsim_pb2_grpc: Any
    api_version_message: Any


@dataclass
class _CameraBinding:
    logical_id: str
    sensor: SensorPoses
    camera_idx: int | None
    rig_to_camera_matrix: np.ndarray


@dataclass(frozen=True)
class _CameraOverride:
    logical_id: str
    resolution_w: int
    resolution_h: int
    shutter_type: str
    focal_length_x: float
    focal_length_y: float
    principal_point_x: float
    principal_point_y: float
    radial_coeffs: list[float]
    tangential_coeffs: list[float]
    thin_prism_coeffs: list[float]
    rig_to_camera_matrix: np.ndarray


@dataclass(frozen=True)
class _PoseAlignment:
    position_rotation: np.ndarray
    position_translation: np.ndarray
    orientation_rotation: np.ndarray


class _BridgeState:
    def __init__(
        self,
        *,
        client: TdaiApiClient,
        proto: _ProtoModules,
        layout: SceneLayout,
        scene_ids: list[str],
        camera_bindings: dict[str, _CameraBinding],
        camera_overrides: dict[str, _CameraOverride],
        reference_camera_matrix: np.ndarray,
        input_pose_frame: str,
        reference_timestamp_us: int,
        input_time_frame: str,
        quiet: bool,
    ) -> None:
        self.client = client
        self.proto = proto
        self.layout = layout
        self.scene_ids = list(scene_ids)
        self.camera_bindings = camera_bindings
        self.camera_overrides = camera_overrides
        self.reference_camera_matrix = reference_camera_matrix
        self.input_pose_frame = input_pose_frame
        self.reference_timestamp_us = reference_timestamp_us
        self.input_time_frame = input_time_frame
        self.quiet = quiet
        self._shutdown_server: Callable[[], Any] | None = None
        self._log_lock = Lock()
        self._pose_lock = Lock()
        self._pose_alignment_samples: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._pose_origin_transforms: dict[str, np.ndarray] = {}

    def set_shutdown_server(self, callback: Callable[[], Any]) -> None:
        self._shutdown_server = callback

    def log(self, message: str) -> None:
        if self.quiet:
            return
        with self._log_lock:
            print(f"[tdai-alpasim-bridge] {message}")


def serve_alpasim_bridge(options: BridgeOptions) -> int:
    proto = _load_alpasim_proto_modules(options.alpasim_grpc_root)
    layout = discover_scene_layout(options.scene_dir, options.config_path)
    scene_ids = _resolve_scene_ids(layout, options.scene_ids)
    bindings = _resolve_camera_bindings(layout, proto, options.camera_mappings, options.reference_sensor)
    camera_overrides = _load_camera_overrides(options.camera_override_path)
    reference_binding = _resolve_reference_binding(bindings, options.reference_sensor)
    reference_camera_matrix = _c2w_from_payload(reference_binding.sensor.frame_poses[0].payload)
    reference_timestamp_us = int(reference_binding.sensor.frame_poses[0].payload.get("timestamp_usec") or 0)

    client = TdaiApiClient(options.api_base_url)
    container: DockerContainer | None = None
    try:
        if options.run_docker:
            if not options.docker_image:
                raise ValueError("--docker-image is required when --run-docker is used.")
            container = start_docker_container(
                scene_dir=layout.scene_dir,
                image=options.docker_image,
                host_api_port=options.docker_api_port,
                host_viewer_port=options.docker_viewer_port,
                container_data_dir=options.container_data_dir,
            )

        client.wait_until_ready(timeout_sec=options.startup_timeout_sec)

        container_scene_root = (
            options.container_scene_root.expanduser().resolve()
            if options.container_scene_root is not None
            else layout.scene_dir
        )
        config_path_for_api = to_container_path(
            container_scene_root,
            layout.config_path,
            options.container_data_dir,
        )
        client.load_model(config_path_for_api)

        state = _BridgeState(
            client=client,
            proto=proto,
            layout=layout,
            scene_ids=scene_ids,
            camera_bindings=bindings,
            camera_overrides=camera_overrides,
            reference_camera_matrix=reference_camera_matrix,
            input_pose_frame=options.input_pose_frame,
            reference_timestamp_us=reference_timestamp_us,
            input_time_frame=options.input_time_frame,
            quiet=options.quiet,
        )
        state.log(
            "Loaded TDAI scene "
            f"{layout.scene_dir.name} with cameras "
            f"{', '.join(f'{logical_id}->{binding.sensor.sensor_name}' for logical_id, binding in bindings.items())}"
        )
        if camera_overrides:
            state.log(
                "Using AlpaSim camera overrides for "
                f"{', '.join(sorted(camera_overrides))}"
            )
        state.log(f"Input pose frame: {options.input_pose_frame}")
        state.log(f"Input time frame: {options.input_time_frame}")

        servicer_class = _build_servicer_class(proto)
        servicer = servicer_class(state)
        server = grpc.server(ThreadPoolExecutor(max_workers=8))
        proto.sensorsim_pb2_grpc.add_SensorsimServiceServicer_to_server(servicer, server)
        bind_addr = f"{options.grpc_host}:{options.grpc_port}"
        server.add_insecure_port(bind_addr)
        state.set_shutdown_server(lambda: server.stop(grace=0))
        server.start()
        state.log(f"Serving AlpaSim-compatible sensorsim bridge on {bind_addr}")
        state.log(f"Accepted scene_ids: {', '.join(scene_ids)}")
        state.log("Press Ctrl+C to stop the bridge.")
        try:
            server.wait_for_termination()
        except KeyboardInterrupt:
            state.log("Stopping bridge.")
            server.stop(grace=0)
        return 0
    finally:
        if container is not None:
            stop_docker_container(container)


def _load_alpasim_proto_modules(alpasim_grpc_root: Path | None) -> _ProtoModules:
    candidate_roots: list[Path] = []
    if alpasim_grpc_root is not None:
        candidate_roots.append(alpasim_grpc_root.expanduser().resolve())

    env_root = os.environ.get("ALPASIM_GRPC_ROOT")
    if env_root:
        candidate_roots.append(Path(env_root).expanduser().resolve())

    candidate_roots.extend(
        [
            Path.cwd() / "alpasim" / "src" / "grpc",
            Path.cwd() / "src" / "grpc",
        ]
    )

    for root in candidate_roots:
        if root.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            common_pb2 = importlib.import_module("alpasim_grpc.v0.common_pb2")
            sensorsim_pb2 = importlib.import_module("alpasim_grpc.v0.sensorsim_pb2")
            sensorsim_pb2_grpc = importlib.import_module("alpasim_grpc.v0.sensorsim_pb2_grpc")
            api_version_message = importlib.import_module("alpasim_grpc").API_VERSION_MESSAGE
            return _ProtoModules(
                common_pb2=common_pb2,
                sensorsim_pb2=sensorsim_pb2,
                sensorsim_pb2_grpc=sensorsim_pb2_grpc,
                api_version_message=api_version_message,
            )
        except Exception:
            continue

    searched = ", ".join(str(path) for path in candidate_roots)
    raise RuntimeError(
        "Could not import alpasim gRPC protobuf modules. "
        "Pass --alpasim-grpc-root or set ALPASIM_GRPC_ROOT to the directory containing "
        "`alpasim_grpc/` (for example `/path/to/alpasim/src/grpc`). "
        f"Searched: {searched}"
    )


def _resolve_scene_ids(layout: SceneLayout, requested_scene_ids: list[str]) -> list[str]:
    scene_ids = [scene_id for scene_id in requested_scene_ids if scene_id]
    if not scene_ids:
        scene_ids = [layout.scene_dir.name]
    if "*" not in scene_ids:
        scene_ids.append("*")
    return scene_ids


def _resolve_camera_bindings(
    layout: SceneLayout,
    proto: _ProtoModules,
    mapping_entries: list[str],
    reference_sensor: str | None,
) -> dict[str, _CameraBinding]:
    available_sensors = {sensor.sensor_name: sensor for sensor in layout.cameras}
    if not available_sensors:
        raise RuntimeError("No camera sensors were discovered in the TDAI scene.")

    mapping = _parse_camera_mapping_entries(mapping_entries)
    if not mapping:
        fallback_sensor = reference_sensor or layout.cameras[0].sensor_name
        mapping = {DEFAULT_ALPASIM_LOGICAL_CAMERA: fallback_sensor}

    for logical_id, sensor_name in mapping.items():
        if sensor_name not in available_sensors:
            available = ", ".join(sorted(available_sensors))
            raise RuntimeError(
                f"Camera mapping {logical_id}={sensor_name} references an unknown TDAI sensor. "
                f"Available sensors: {available}"
            )

    if reference_sensor is None:
        reference_sensor = next(iter(mapping.values()))
    if reference_sensor not in available_sensors:
        available = ", ".join(sorted(available_sensors))
        raise RuntimeError(
            f"Reference sensor '{reference_sensor}' was not found. Available sensors: {available}"
        )

    reference_matrix = _c2w_from_payload(available_sensors[reference_sensor].frame_poses[0].payload)
    reference_inverse = np.linalg.inv(reference_matrix)

    bindings: dict[str, _CameraBinding] = {}
    for logical_id, sensor_name in mapping.items():
        sensor = available_sensors[sensor_name]
        sensor_matrix = _c2w_from_payload(sensor.frame_poses[0].payload)
        rig_to_camera_matrix = reference_inverse @ sensor_matrix
        bindings[logical_id] = _CameraBinding(
            logical_id=logical_id,
            sensor=sensor,
            camera_idx=_canonical_camera_idx(sensor),
            rig_to_camera_matrix=rig_to_camera_matrix,
        )

        # Validate we can construct a camera spec from this payload now.
        _camera_proto_from_binding(proto, bindings[logical_id])

    return bindings


def _resolve_reference_binding(
    bindings: dict[str, _CameraBinding],
    reference_sensor: str | None,
) -> _CameraBinding:
    if reference_sensor is not None:
        for binding in bindings.values():
            if binding.sensor.sensor_name == reference_sensor:
                return binding
    return next(iter(bindings.values()))


def _parse_camera_mapping_entries(entries: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"Invalid --camera-map value '{entry}'. Expected format logical_id=sensor_name."
            )
        logical_id, sensor_name = entry.split("=", 1)
        logical_id = logical_id.strip()
        sensor_name = sensor_name.strip()
        if not logical_id or not sensor_name:
            raise ValueError(
                f"Invalid --camera-map value '{entry}'. Expected format logical_id=sensor_name."
            )
        mapping[logical_id] = sensor_name
    return mapping


def _build_servicer_class(proto: _ProtoModules):
    sensorsim_pb2 = proto.sensorsim_pb2
    common_pb2 = proto.common_pb2
    api_version_message = proto.api_version_message

    class TdaiSensorsimBridge(proto.sensorsim_pb2_grpc.SensorsimServiceServicer):
        def __init__(self, state: _BridgeState) -> None:
            self.state = state

        def get_version(self, request: Any, context: grpc.ServicerContext) -> Any:
            return common_pb2.VersionId(
                version_id="tdai-scene-runner-bridge",
                git_hash="",
                grpc_api_version=api_version_message,
            )

        def get_available_scenes(self, request: Any, context: grpc.ServicerContext) -> Any:
            return common_pb2.AvailableScenesReturn(scene_ids=self.state.scene_ids)

        def get_available_cameras(self, request: Any, context: grpc.ServicerContext) -> Any:
            cameras = [
                _camera_proto_from_binding(
                    self.state.proto,
                    binding,
                    self.state.camera_overrides.get(binding.logical_id),
                )
                for binding in self.state.camera_bindings.values()
            ]
            return sensorsim_pb2.AvailableCamerasReturn(available_cameras=cameras)

        def get_available_trajectories(self, request: Any, context: grpc.ServicerContext) -> Any:
            return sensorsim_pb2.AvailableTrajectoriesReturn()

        def get_available_ego_masks(self, request: Any, context: grpc.ServicerContext) -> Any:
            return sensorsim_pb2.AvailableEgoMasksReturn()

        def render_rgb(self, request: Any, context: grpc.ServicerContext) -> Any:
            image_bytes = _render_rgb_request(self.state, request)
            return sensorsim_pb2.RGBRenderReturn(image_bytes=image_bytes)

        def render_aggregated(self, request: Any, context: grpc.ServicerContext) -> Any:
            response = sensorsim_pb2.AggregatedRenderReturn()
            for rgb_request in request.rgb_requests:
                response.rgb_returns.append(self.render_rgb(rgb_request, context))
            return response

        def render_lidar(self, request: Any, context: grpc.ServicerContext) -> Any:
            context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "The TDAI AlpaSim bridge currently supports render_rgb only.",
            )

        def shut_down(self, request: Any, context: grpc.ServicerContext) -> Any:
            if self.state._shutdown_server is not None:
                self.state._shutdown_server()
            return common_pb2.Empty()

    return TdaiSensorsimBridge


def _camera_proto_from_binding(
    proto: _ProtoModules,
    binding: _CameraBinding,
    override: _CameraOverride | None = None,
) -> Any:
    if override is not None:
        camera_spec = proto.sensorsim_pb2.CameraSpec(
            logical_id=override.logical_id,
            resolution_h=override.resolution_h,
            resolution_w=override.resolution_w,
            shutter_type=_map_shutter_type(proto, override.shutter_type),
        )
        pinhole = camera_spec.opencv_pinhole_param
        pinhole.principal_point_x = override.principal_point_x
        pinhole.principal_point_y = override.principal_point_y
        pinhole.focal_length_x = override.focal_length_x
        pinhole.focal_length_y = override.focal_length_y
        pinhole.radial_coeffs.extend(override.radial_coeffs)
        pinhole.tangential_coeffs.extend(override.tangential_coeffs)
        pinhole.thin_prism_coeffs.extend(override.thin_prism_coeffs)
        rig_to_camera = _matrix_to_pose_proto(proto.common_pb2, override.rig_to_camera_matrix)
        return proto.sensorsim_pb2.AvailableCamerasReturn.AvailableCamera(
            intrinsics=camera_spec,
            rig_to_camera=rig_to_camera,
            logical_id=override.logical_id,
        )

    payload = binding.sensor.frame_poses[0].payload
    width = int(payload.get("width"))
    height = int(payload.get("height"))
    k_matrix = _extract_k_matrix(payload)
    distortion = list(payload.get("distortion") or [])
    radial = _pad_coefficients(distortion[:6], 6)
    tangential = _pad_coefficients(distortion[6:8], 2)
    thin_prism = _pad_coefficients(distortion[8:12], 4)

    camera_spec = proto.sensorsim_pb2.CameraSpec(
        logical_id=binding.logical_id,
        resolution_h=height,
        resolution_w=width,
        shutter_type=_map_shutter_type(proto, payload.get("shutter_type")),
    )
    pinhole = camera_spec.opencv_pinhole_param
    pinhole.principal_point_x = float(k_matrix[0, 2])
    pinhole.principal_point_y = float(k_matrix[1, 2])
    pinhole.focal_length_x = float(k_matrix[0, 0])
    pinhole.focal_length_y = float(k_matrix[1, 1])
    pinhole.radial_coeffs.extend(radial)
    pinhole.tangential_coeffs.extend(tangential)
    pinhole.thin_prism_coeffs.extend(thin_prism)

    rig_to_camera = _matrix_to_pose_proto(proto.common_pb2, binding.rig_to_camera_matrix)
    return proto.sensorsim_pb2.AvailableCamerasReturn.AvailableCamera(
        intrinsics=camera_spec,
        rig_to_camera=rig_to_camera,
        logical_id=binding.logical_id,
    )


def _render_rgb_request(state: _BridgeState, request: Any) -> bytes:
    logical_id = str(request.camera_intrinsics.logical_id or "").strip()
    if logical_id not in state.camera_bindings:
        available = ", ".join(sorted(state.camera_bindings))
        raise RuntimeError(
            f"Unknown camera logical_id '{logical_id}' in render_rgb request. "
            f"Available bridge cameras: {available}"
        )

    binding = state.camera_bindings[logical_id]
    timestamp_us = int(request.frame_end_us or request.frame_start_us)
    if state.input_time_frame == "reference-relative":
        timestamp_us = state.reference_timestamp_us + timestamp_us
    template_frame = _nearest_frame_pose(binding.sensor, timestamp_us)
    payload = dict(template_frame.payload)
    pose_matrix = _pose_proto_to_matrix(request.sensor_pose.end_pose)
    pose_matrix = _transform_input_pose(
        state,
        logical_id,
        binding,
        pose_matrix,
        timestamp_us,
    )
    payload["c2w"] = pose_matrix.tolist()
    payload["timestamp_usec"] = timestamp_us
    payload["width"] = int(request.resolution_w)
    payload["height"] = int(request.resolution_h)
    payload["K"] = _request_k_matrix(request, payload).tolist()

    if request.dynamic_objects:
        state.log(
            f"Ignoring {len(request.dynamic_objects)} dynamic_objects for camera {logical_id}; "
            "the current bridge is camera-pose-only."
        )

    selected_strategy: tuple[str, int | None] | None = None
    for strategy in _camera_strategy_candidates(payload, binding.camera_idx):
        try:
            image_bytes = state.client.render_camera(_apply_camera_strategy(payload, strategy))
            if strategy != selected_strategy and strategy != ("original", None):
                state.log(
                    f"Camera {logical_id} is using payload strategy {_describe_camera_strategy(strategy)}"
                )
            return image_bytes
        except TdaiApiError as error:
            if not _is_invalid_camera_idx_error(error):
                raise
            selected_strategy = strategy

    raise RuntimeError(f"No viable TDAI camera payload strategy was available for {logical_id}.")


def _extract_k_matrix(payload: dict[str, Any]) -> np.ndarray:
    k_matrix = np.asarray(payload.get("K"), dtype=np.float64)
    if k_matrix.shape != (3, 3):
        raise RuntimeError(f"Expected TDAI pose payload K to be 3x3. Got shape {k_matrix.shape}.")
    return k_matrix


def _request_k_matrix(request: Any, template_payload: dict[str, Any]) -> np.ndarray:
    request_intrinsics = getattr(request, "camera_intrinsics", None)
    opencv = getattr(request_intrinsics, "opencv_pinhole_param", None)
    if opencv is None:
        return _scaled_template_k_matrix(request, template_payload)

    request_k = np.array(
        [
            [float(opencv.focal_length_x), 0.0, float(opencv.principal_point_x)],
            [0.0, float(opencv.focal_length_y), float(opencv.principal_point_y)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    if request_k[0, 0] <= 0 or request_k[1, 1] <= 0:
        return _scaled_template_k_matrix(request, template_payload)

    source_height = int(request.camera_intrinsics.resolution_h or template_payload.get("height"))
    source_width = int(request.camera_intrinsics.resolution_w or template_payload.get("width"))
    target_height = int(request.resolution_h or source_height)
    target_width = int(request.resolution_w or source_width)
    if source_height <= 0 or source_width <= 0:
        return request_k

    scaled = request_k.copy()
    scaled[0, 0] *= target_width / source_width
    scaled[1, 1] *= target_height / source_height
    scaled[0, 2] *= target_width / source_width
    scaled[1, 2] *= target_height / source_height
    return scaled


def _scaled_template_k_matrix(request: Any, template_payload: dict[str, Any]) -> np.ndarray:
    template_k = _extract_k_matrix(template_payload)
    source_height = int(request.camera_intrinsics.resolution_h or template_payload.get("height"))
    source_width = int(request.camera_intrinsics.resolution_w or template_payload.get("width"))
    target_height = int(request.resolution_h or source_height)
    target_width = int(request.resolution_w or source_width)

    if source_height <= 0 or source_width <= 0:
        return template_k

    scaled = template_k.copy()
    scaled[0, 0] *= target_width / source_width
    scaled[1, 1] *= target_height / source_height
    scaled[0, 2] *= target_width / source_width
    scaled[1, 2] *= target_height / source_height
    return scaled


def _advertised_rig_to_camera_matrix(
    state: _BridgeState, logical_id: str
) -> np.ndarray:
    override = state.camera_overrides.get(logical_id)
    if override is not None:
        return override.rig_to_camera_matrix
    return state.camera_bindings[logical_id].rig_to_camera_matrix


def _nearest_frame_pose(sensor: SensorPoses, timestamp_us: int) -> FramePose:
    best_frame = sensor.frame_poses[0]
    best_dt = abs(_frame_timestamp_us(best_frame.payload) - timestamp_us)
    for frame_pose in sensor.frame_poses[1:]:
        dt = abs(_frame_timestamp_us(frame_pose.payload) - timestamp_us)
        if dt < best_dt:
            best_frame = frame_pose
            best_dt = dt
    return best_frame


def _frame_timestamp_us(payload: dict[str, Any]) -> int:
    return int(payload.get("timestamp_usec") or 0)


def _transform_input_pose(
    state: _BridgeState,
    logical_id: str,
    binding: _CameraBinding,
    pose_matrix: np.ndarray,
    timestamp_us: int,
) -> np.ndarray:
    if state.input_pose_frame == "reference-origin":
        return _transform_reference_origin_pose(
            state,
            logical_id,
            binding,
            pose_matrix,
            timestamp_us,
        )

    if state.input_pose_frame != "reference-local":
        return pose_matrix

    source_frame = _nearest_frame_pose(binding.sensor, timestamp_us)
    source_matrix = _c2w_from_payload(source_frame.payload)
    with state._pose_lock:
        samples = state._pose_alignment_samples.setdefault(logical_id, [])
        if len(samples) < POSE_ALIGNMENT_MAX_SAMPLES:
            samples.append((pose_matrix.copy(), source_matrix.copy()))
            if len(samples) == POSE_ALIGNMENT_MIN_SAMPLES:
                state.log(
                    "Calibrated reference-local pose alignment for "
                    f"{logical_id} with {len(samples)} source samples."
                )
            elif len(samples) == POSE_ALIGNMENT_MAX_SAMPLES:
                state.log(
                    "Finalized reference-local pose alignment for "
                    f"{logical_id} with {len(samples)} source samples."
                )

        if len(samples) < POSE_ALIGNMENT_MIN_SAMPLES:
            state.log(
                "Using source pose directly while collecting reference-local "
                f"pose alignment samples for {logical_id}."
            )
            return source_matrix
        alignment = _estimate_pose_alignment(samples)

    output = np.eye(4, dtype=np.float64)
    output[:3, :3] = alignment.orientation_rotation @ pose_matrix[:3, :3]
    output[:3, 3] = (
        alignment.position_rotation @ pose_matrix[:3, 3]
        + alignment.position_translation
    )
    return output


def _transform_reference_origin_pose(
    state: _BridgeState,
    logical_id: str,
    binding: _CameraBinding,
    pose_matrix: np.ndarray,
    timestamp_us: int,
) -> np.ndarray:
    source_frame = _nearest_frame_pose(binding.sensor, timestamp_us)
    source_matrix = _c2w_from_payload(source_frame.payload)
    with state._pose_lock:
        origin_transform = state._pose_origin_transforms.get(logical_id)
        if origin_transform is None:
            origin_transform = source_matrix @ np.linalg.inv(pose_matrix)
            state._pose_origin_transforms[logical_id] = origin_transform
            state.log(
                "Calibrated reference-origin pose transform for "
                f"{logical_id} from the first render request."
            )

    return origin_transform @ pose_matrix


def _estimate_pose_alignment(
    samples: list[tuple[np.ndarray, np.ndarray]]
) -> _PoseAlignment:
    input_positions = np.asarray([input_pose[:3, 3] for input_pose, _ in samples])
    source_positions = np.asarray([source_pose[:3, 3] for _, source_pose in samples])
    position_rotation, position_translation = _estimate_position_alignment(
        input_positions,
        source_positions,
    )
    orientation_rotation = _average_rotation(
        [
            source_pose[:3, :3] @ input_pose[:3, :3].T
            for input_pose, source_pose in samples
        ]
    )
    return _PoseAlignment(
        position_rotation=position_rotation,
        position_translation=position_translation,
        orientation_rotation=orientation_rotation,
    )


def _estimate_position_alignment(
    input_positions: np.ndarray,
    source_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    input_centroid = input_positions.mean(axis=0)
    source_centroid = source_positions.mean(axis=0)
    covariance = (input_positions - input_centroid).T @ (
        source_positions - source_centroid
    )
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = source_centroid - rotation @ input_centroid
    return rotation, translation


def _average_rotation(rotations: list[np.ndarray]) -> np.ndarray:
    accumulator = np.zeros((3, 3), dtype=np.float64)
    for rotation in rotations:
        accumulator += rotation
    u, _, vt = np.linalg.svd(accumulator)
    averaged = u @ vt
    if np.linalg.det(averaged) < 0:
        u[:, -1] *= -1
        averaged = u @ vt
    return averaged


def _map_shutter_type(proto: _ProtoModules, shutter_type: object) -> int:
    name = str(shutter_type or "GLOBAL").upper()
    try:
        return proto.sensorsim_pb2.ShutterType.Value(name)
    except ValueError:
        return proto.sensorsim_pb2.ShutterType.GLOBAL


def _pad_coefficients(values: list[float], size: int) -> list[float]:
    padded = [float(value) for value in values[:size]]
    if len(padded) < size:
        padded.extend([0.0] * (size - len(padded)))
    return padded


def _load_camera_overrides(path: Path | None) -> dict[str, _CameraOverride]:
    if path is None:
        return {}

    data = json.loads(path.expanduser().resolve().read_text())
    overrides: dict[str, _CameraOverride] = {}
    for logical_id, spec in data.items():
        rig_to_camera = spec.get("rig_to_camera") or {}
        translation = rig_to_camera.get("translation_m") or [0.0, 0.0, 0.0]
        rotation = rig_to_camera.get("rotation_wxyz") or [1.0, 0.0, 0.0, 0.0]
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = _quaternion_wxyz_to_rotation_matrix(rotation)
        matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
        overrides[logical_id] = _CameraOverride(
            logical_id=logical_id,
            resolution_w=int(spec["resolution_w"]),
            resolution_h=int(spec["resolution_h"]),
            shutter_type=str(spec.get("shutter_type", "GLOBAL")),
            focal_length_x=float(spec["focal_length_x"]),
            focal_length_y=float(spec["focal_length_y"]),
            principal_point_x=float(spec["principal_point_x"]),
            principal_point_y=float(spec["principal_point_y"]),
            radial_coeffs=_pad_coefficients(list(spec.get("radial_coeffs") or []), 6),
            tangential_coeffs=_pad_coefficients(list(spec.get("tangential_coeffs") or []), 2),
            thin_prism_coeffs=_pad_coefficients(list(spec.get("thin_prism_coeffs") or []), 4),
            rig_to_camera_matrix=matrix,
        )
    return overrides


def _quaternion_wxyz_to_rotation_matrix(values: list[float]) -> np.ndarray:
    quat = np.asarray(values, dtype=np.float64)
    quat /= np.linalg.norm(quat)
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _c2w_from_payload(payload: dict[str, Any]) -> np.ndarray:
    c2w = np.asarray(payload.get("c2w"), dtype=np.float64)
    if c2w.shape != (4, 4):
        raise RuntimeError(f"Expected TDAI pose payload c2w to be 4x4. Got shape {c2w.shape}.")
    return c2w


def _pose_proto_to_matrix(pose_proto: Any) -> np.ndarray:
    quat = np.array(
        [pose_proto.quat.w, pose_proto.quat.x, pose_proto.quat.y, pose_proto.quat.z],
        dtype=np.float64,
    )
    quat /= np.linalg.norm(quat)
    w, x, y, z = quat

    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.array(
        [pose_proto.vec.x, pose_proto.vec.y, pose_proto.vec.z],
        dtype=np.float64,
    )
    return matrix


def _matrix_to_pose_proto(common_pb2: Any, matrix: np.ndarray) -> Any:
    rotation = np.asarray(matrix[:3, :3], dtype=np.float64)
    translation = np.asarray(matrix[:3, 3], dtype=np.float64)
    quat_wxyz = _rotation_matrix_to_quaternion_wxyz(rotation)
    return common_pb2.Pose(
        vec=common_pb2.Vec3(
            x=float(translation[0]),
            y=float(translation[1]),
            z=float(translation[2]),
        ),
        quat=common_pb2.Quat(
            w=float(quat_wxyz[0]),
            x=float(quat_wxyz[1]),
            y=float(quat_wxyz[2]),
            z=float(quat_wxyz[3]),
        ),
    )


def _rotation_matrix_to_quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (rotation[2, 1] - rotation[1, 2]) * s
        y = (rotation[0, 2] - rotation[2, 0]) * s
        z = (rotation[1, 0] - rotation[0, 1]) * s
    else:
        if rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
            s = 2.0 * np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])
            w = (rotation[2, 1] - rotation[1, 2]) / s
            x = 0.25 * s
            y = (rotation[0, 1] + rotation[1, 0]) / s
            z = (rotation[0, 2] + rotation[2, 0]) / s
        elif rotation[1, 1] > rotation[2, 2]:
            s = 2.0 * np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])
            w = (rotation[0, 2] - rotation[2, 0]) / s
            x = (rotation[0, 1] + rotation[1, 0]) / s
            y = 0.25 * s
            z = (rotation[1, 2] + rotation[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])
            w = (rotation[1, 0] - rotation[0, 1]) / s
            x = (rotation[0, 2] + rotation[2, 0]) / s
            y = (rotation[1, 2] + rotation[2, 1]) / s
            z = 0.25 * s

    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return quat


def _canonical_camera_idx(sensor: SensorPoses) -> int | None:
    if sensor.sensor_name.isdigit():
        return int(sensor.sensor_name)
    if not sensor.frame_poses:
        return None
    camera_idx = sensor.frame_poses[0].payload.get("camera_idx")
    if isinstance(camera_idx, int):
        return camera_idx
    return None


def _camera_strategy_candidates(
    payload: dict[str, Any],
    canonical_camera_idx: int | None,
) -> list[tuple[str, int | None]]:
    strategies: list[tuple[str, int | None]] = []
    original_camera_idx = payload.get("camera_idx")
    if isinstance(original_camera_idx, int):
        strategies.append(("original", None))
    strategies.append(("omit", None))
    if canonical_camera_idx is not None:
        strategies.append(("set", canonical_camera_idx))
        if canonical_camera_idx > 0:
            strategies.append(("set", canonical_camera_idx - 1))

    deduped: list[tuple[str, int | None]] = []
    seen: set[tuple[str, int | None]] = set()
    for strategy in strategies:
        if strategy not in seen:
            deduped.append(strategy)
            seen.add(strategy)
    return deduped


def _apply_camera_strategy(
    payload: dict[str, Any],
    strategy: tuple[str, int | None],
) -> dict[str, Any]:
    mode, value = strategy
    adapted = dict(payload)
    if mode == "original":
        return adapted
    if mode == "omit":
        adapted.pop("camera_idx", None)
        return adapted
    if mode == "set":
        adapted["camera_idx"] = value
        return adapted
    raise RuntimeError(f"Unsupported camera strategy: {strategy}")


def _describe_camera_strategy(strategy: tuple[str, int | None]) -> str:
    mode, value = strategy
    if mode == "original":
        return "original payload"
    if mode == "omit":
        return "camera_idx omitted"
    if mode == "set":
        return f"camera_idx={value}"
    return str(strategy)


def _is_invalid_camera_idx_error(error: TdaiApiError) -> bool:
    return "invalid camera_idx" in str(error).lower()
