from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any


POSE_PREFIXES = ("source_poses_", "nerf_poses_")
POSE_FILE_RE = re.compile(r"pose_(\d+)\.json$")
TRAJECTORY_ROOTS = ("source_trajectory", "nerf_trajectory")
TRAJECTORY_FILE_RE = re.compile(r"(source|nerf)_trajectory_(.+)\.json$")
TRAIN_TRANSFORMATION_NAMES = {
    "TRAIN_TO_RDF",
    "TRAIN_GRAVITY_TRANSFORM",
    "TRAIN_CENTER_TRANSFORM",
    "TRAIN_APPLIED_SCALE",
}


@dataclass(frozen=True)
class FramePose:
    index: int
    path: Path
    payload: dict[str, Any]


@dataclass(frozen=True)
class SensorPoses:
    sensor_name: str
    kind: str
    directory: Path
    frame_poses: list[FramePose]
    exact_api_payload: bool = False


@dataclass(frozen=True)
class SceneLayout:
    scene_dir: Path
    config_path: Path
    cameras: list[SensorPoses]
    lidars: list[SensorPoses]


def discover_dataset_directories(root_dir: Path, dataset_names: list[str] | None = None) -> list[Path]:
    root_dir = root_dir.expanduser().resolve()
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root_dir}")

    if dataset_names:
        dataset_dirs: list[Path] = []
        seen: set[Path] = set()
        for dataset_name in dataset_names:
            candidate = (root_dir / dataset_name).expanduser().resolve()
            if candidate in seen:
                continue
            if not candidate.is_dir():
                raise FileNotFoundError(f"Dataset directory does not exist: {candidate}")
            if not _looks_like_dataset_directory(candidate):
                raise RuntimeError(
                    f"Dataset directory does not appear to contain scene folders: {candidate}. "
                    "Expected one level of child scene directories under the dataset folder."
                )
            dataset_dirs.append(candidate)
            seen.add(candidate)
        return dataset_dirs

    dataset_dirs = [candidate.resolve() for candidate in sorted(root_dir.iterdir()) if _looks_like_dataset_directory(candidate)]
    return dataset_dirs


def discover_scene_directories(root_dir: Path, config_path: Path | None = None) -> list[Path]:
    root_dir = root_dir.expanduser().resolve()
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Scene directory does not exist: {root_dir}")

    if config_path is not None:
        return [root_dir]

    direct_config = root_dir / "model_data_config.json"
    if direct_config.is_file():
        return [root_dir]

    candidate_scene_dirs: list[Path] = []
    seen: set[Path] = set()
    for config_file in sorted(root_dir.rglob("model_data_config.json")):
        candidate = config_file.parent.resolve()
        if candidate in seen:
            continue
        if _looks_like_scene_directory(candidate, config_file):
            candidate_scene_dirs.append(candidate)
            seen.add(candidate)

    if candidate_scene_dirs:
        return candidate_scene_dirs

    return [root_dir]


def discover_scene_layout(scene_dir: Path, config_path: Path | None = None) -> SceneLayout:
    scene_dir = scene_dir.expanduser().resolve()
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"Scene directory does not exist: {scene_dir}")

    resolved_config = (config_path.expanduser().resolve() if config_path else _discover_config_path(scene_dir))
    sensors = _discover_pose_directories(scene_dir, max_camera_count=_discover_num_cameras(resolved_config))
    cameras = [sensor for sensor in sensors if sensor.kind == "camera"]
    lidars = [sensor for sensor in sensors if sensor.kind == "lidar"]

    if not cameras:
        raise RuntimeError(
            "No camera pose directories were found. Expected folders like "
            "'source_poses_front_camera' or 'nerf_poses_front_camera'."
        )

    return SceneLayout(
        scene_dir=scene_dir,
        config_path=resolved_config,
        cameras=cameras,
        lidars=lidars,
    )


def to_container_path(scene_dir: Path, local_path: Path, container_root: str) -> str:
    scene_dir = scene_dir.expanduser().resolve()
    local_path = local_path.expanduser().resolve()
    try:
        relative_path = local_path.relative_to(scene_dir)
    except ValueError as error:
        raise RuntimeError(
            f"Config path must live inside the scene directory so it can be mounted into the container. "
            f"Scene: {scene_dir} | Config: {local_path}"
        ) from error
    return f"{container_root.rstrip('/')}/{relative_path.as_posix()}"


def _discover_config_path(scene_dir: Path) -> Path:
    direct = scene_dir / "model_data_config.json"
    if direct.is_file():
        return direct

    matches = sorted(scene_dir.rglob("model_data_config.json"))
    if not matches:
        raise RuntimeError(
            f"Could not find 'model_data_config.json' under {scene_dir}. "
            "Pass --config-path explicitly if your config file has a different name."
        )
    return matches[0]


def _discover_num_cameras(config_path: Path) -> int | None:
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return None

    color_matcher = payload.get("color_matcher_config")
    if not isinstance(color_matcher, dict):
        return None

    num_cameras = color_matcher.get("num_cameras")
    if isinstance(num_cameras, int) and num_cameras > 0:
        return num_cameras
    return None


def _looks_like_scene_directory(candidate: Path, config_path: Path | None = None) -> bool:
    try:
        resolved_config = config_path if config_path is not None else _discover_config_path(candidate)
        sensors = _discover_pose_directories(candidate, max_camera_count=_discover_num_cameras(resolved_config))
        if not sensors:
            return False
        config_dir = resolved_config.parent.resolve()
        if candidate.resolve() != config_dir:
            return False
    except RuntimeError:
        return False
    return True


def _looks_like_dataset_directory(candidate: Path) -> bool:
    if not candidate.is_dir():
        return False
    if _looks_like_scene_directory(candidate):
        return False
    try:
        scene_dirs = discover_scene_directories(candidate)
    except RuntimeError:
        return False
    return bool(scene_dirs) and not (len(scene_dirs) == 1 and scene_dirs[0] == candidate.resolve())


def _discover_pose_directories(scene_dir: Path, max_camera_count: int | None = None) -> list[SensorPoses]:
    trajectory_sensors = _discover_trajectory_files(scene_dir)
    if trajectory_sensors:
        return trajectory_sensors

    sensors: list[SensorPoses] = []
    for search_root in _pose_search_roots(scene_dir):
        for candidate in sorted(search_root.rglob("*")):
            if not candidate.is_dir():
                continue
            if "pose" not in candidate.name.lower():
                continue

            frame_paths = sorted(
                path for path in candidate.glob("pose_*.json") if path.is_file() and POSE_FILE_RE.match(path.name)
            )
            if not frame_paths:
                continue

            frame_poses = [_load_frame_pose(path) for path in frame_paths]
            sensor_name = _normalize_sensor_name(candidate.name)
            kind = _infer_sensor_kind(sensor_name, frame_poses, max_camera_count=max_camera_count)
            sensors.append(
                SensorPoses(
                    sensor_name=sensor_name,
                    kind=kind,
                    directory=candidate,
                    frame_poses=frame_poses,
                )
            )

    if not sensors:
        raise RuntimeError(
            f"No pose directories were found under {scene_dir}. "
            "Expected folders containing pose_XXXX.json files."
        )

    return sensors


def _discover_trajectory_files(scene_dir: Path) -> list[SensorPoses]:
    sensors: list[SensorPoses] = []
    for trajectory_path in sorted(scene_dir.glob("*trajectory_*.json")):
        if not trajectory_path.is_file():
            continue
        match = TRAJECTORY_FILE_RE.match(trajectory_path.name)
        if not match:
            continue

        trajectory_payload = _load_json(trajectory_path)
        if not isinstance(trajectory_payload, dict):
            continue
        camera_path = trajectory_payload.get("camera_path")
        if not isinstance(camera_path, list) or not camera_path:
            continue

        default_fov = float(trajectory_payload.get("default_fov", 60.0))
        render_height = int(trajectory_payload.get("render_height", 480))
        render_width = int(trajectory_payload.get("render_width", 640))
        coordinate_frame = _trajectory_coordinate_frame(trajectory_payload)
        sensor_name = _trajectory_sensor_name(trajectory_path, trajectory_payload, camera_path)
        frame_poses: list[FramePose] = []
        for index, camera_payload in enumerate(camera_path):
            if not isinstance(camera_payload, dict):
                continue
            normalized_payload = _normalize_trajectory_camera_payload(
                camera_payload,
                coordinate_frame,
                default_fov=default_fov,
                render_height=render_height,
                render_width=render_width,
            )
            frame_poses.append(
                FramePose(
                    index=index,
                    path=trajectory_path,
                    payload=normalized_payload,
                )
            )

        if not frame_poses:
            continue

        sensors.append(
            SensorPoses(
                sensor_name=sensor_name,
                kind=_infer_sensor_kind(sensor_name, frame_poses),
                directory=trajectory_path.parent,
                frame_poses=frame_poses,
                exact_api_payload=True,
            )
        )

    return sensors


def _pose_search_roots(scene_dir: Path) -> list[Path]:
    source_trajectory = scene_dir / "source_trajectory"
    if source_trajectory.is_dir():
        return [source_trajectory]

    nerf_trajectory = scene_dir / "nerf_trajectory"
    if nerf_trajectory.is_dir():
        return [nerf_trajectory]

    return [scene_dir]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_frame_pose(path: Path) -> FramePose:
    match = POSE_FILE_RE.match(path.name)
    if not match:
        raise ValueError(f"Unsupported pose filename: {path.name}")
    payload = _load_json(path)
    return FramePose(index=int(match.group(1)), path=path, payload=payload)


def _trajectory_coordinate_frame(trajectory_payload: dict[str, Any]) -> str:
    scene_transformations = trajectory_payload.get("scene_transformations")

    names: set[str] = set()
    if isinstance(scene_transformations, list):
        names = {
            item.get("name")
            for item in scene_transformations
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
    elif isinstance(scene_transformations, dict):
        candidate_lists = []
        for key in ("transformations", "items", "names"):
            value = scene_transformations.get(key)
            if isinstance(value, list):
                candidate_lists.append(value)
        for candidate in candidate_lists:
            for item in candidate:
                if isinstance(item, str):
                    names.add(item)
                elif isinstance(item, dict) and isinstance(item.get("name"), str):
                    names.add(item["name"])

    return "NERF" if names & TRAIN_TRANSFORMATION_NAMES else "SOURCE"


def _trajectory_sensor_name(
    trajectory_path: Path,
    trajectory_payload: dict[str, Any],
    camera_path: list[Any],
) -> str:
    first_payload = next((item for item in camera_path if isinstance(item, dict)), None)
    if isinstance(first_payload, dict):
        camera_name = first_payload.get("camera_name")
        if camera_name is not None:
            return str(camera_name)
        camera_idx = first_payload.get("camera_idx")
        if isinstance(camera_idx, int):
            return str(camera_idx + 1)

    match = TRAJECTORY_FILE_RE.match(trajectory_path.name)
    if match:
        return _normalize_sensor_name(match.group(2))
    return _normalize_sensor_name(trajectory_path.stem)


def _normalize_trajectory_camera_payload(
    camera_payload: dict[str, Any],
    coordinate_frame: str,
    *,
    default_fov: float,
    render_height: int,
    render_width: int,
) -> dict[str, Any]:
    width = int(camera_payload.get("width", render_width))
    height = int(camera_payload.get("height", render_height))
    cx = float(camera_payload.get("cx", width / 2.0))
    cy = float(camera_payload.get("cy", height / 2.0))

    if "K" in camera_payload:
        K = camera_payload["K"]
    else:
        fov_x = float(camera_payload.get("fov_x", camera_payload.get("fov", default_fov)))
        fov_y = float(camera_payload.get("fov_y", fov_x))
        fx = _focal_length_from_fov(width, fov_x)
        fy = _focal_length_from_fov(height, fov_y)
        K = [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ]

    payload = {
        "K": K,
        "c2w": camera_payload["camera_to_world"],
        "width": width,
        "height": height,
        "distortion_model": camera_payload.get("distortion_model"),
        "distortion": camera_payload.get("distortion_coeffs"),
        "shutter_type": camera_payload.get("shutter_type", "GLOBAL"),
        "timestamp_usec": camera_payload.get("timestamp_usec"),
        "coordinate_frame": coordinate_frame,
        "post_process": False,
        "lidar_azimuth": camera_payload.get("lidar_azimuth"),
        "lidar_elevation": camera_payload.get("lidar_elevation"),
    }

    return payload


def _focal_length_from_fov(length_px: int, fov_deg: float) -> float:
    return 0.5 * float(length_px) / math.tan(math.radians(fov_deg) / 2.0)


def _normalize_sensor_name(directory_name: str) -> str:
    lower = directory_name.lower()
    for prefix in POSE_PREFIXES:
        if lower.startswith(prefix):
            directory_name = directory_name[len(prefix) :]
            break

    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", directory_name.strip())
    return cleaned or "sensor"


def _infer_sensor_kind(sensor_name: str, frame_poses: list[FramePose], max_camera_count: int | None = None) -> str:
    if "lidar" in sensor_name.lower():
        return "lidar"

    if not frame_poses:
        return "camera"

    sample_payload = frame_poses[0].payload
    lidar_azimuth = sample_payload.get("lidar_azimuth")
    lidar_elevation = sample_payload.get("lidar_elevation")
    if lidar_azimuth is not None or lidar_elevation is not None:
        return "lidar"

    distortion_model = str(sample_payload.get("distortion_model", "")).upper()
    if distortion_model == "CYLINDRICAL":
        return "lidar"

    if max_camera_count is not None:
        camera_idx = sample_payload.get("camera_idx")
        if isinstance(camera_idx, int) and camera_idx >= max_camera_count:
            return "lidar"

        if camera_idx is None and sensor_name.isdigit() and int(sensor_name) >= max_camera_count:
            return "lidar"

    return "camera"
