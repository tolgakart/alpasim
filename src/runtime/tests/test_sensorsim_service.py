from __future__ import annotations

import numpy as np
import pytest
from alpasim_grpc.v0 import sensorsim_pb2
from alpasim_runtime.camera_catalog import CameraCatalog
from alpasim_runtime.config import (
    CameraDefinitionConfig,
    CameraIntrinsicsConfig,
    OpenCVPinholeConfig,
    PoseConfig,
)
from alpasim_runtime.services.sensorsim_service import SensorsimService
from alpasim_runtime.types import Clock, RuntimeCamera
from alpasim_utils.geometry import Pose, Trajectory


def _make_local_camera_definition(logical_id: str) -> CameraDefinitionConfig:
    return CameraDefinitionConfig(
        logical_id=logical_id,
        rig_to_camera=PoseConfig(
            translation_m=(0.0, 0.0, 0.0),
            rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
        ),
        intrinsics=CameraIntrinsicsConfig(
            model="opencv_pinhole",
            opencv_pinhole=OpenCVPinholeConfig(
                focal_length=(800.0, 800.0),
                principal_point=(400.0, 200.0),
                radial=(0.0,) * 6,
                tangential=(0.0,) * 2,
                thin_prism=(0.0,) * 4,
            ),
        ),
        resolution_hw=(720, 1280),
        shutter_type="GLOBAL",
    )


def _make_trajectory(
    timestamps_us: list[int], positions_xyz: list[tuple[float, float, float]]
) -> Trajectory:
    poses = [
        Pose(
            np.array(position, dtype=np.float32),
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        )
        for position in positions_xyz
    ]
    return Trajectory.from_poses(
        timestamps=np.array(timestamps_us, dtype=np.uint64),
        poses=poses,
    )


@pytest.mark.asyncio
async def test_construct_rgb_render_request_includes_dynamic_objects_by_default():
    logical_id = "cam_front"
    catalog = CameraCatalog([_make_local_camera_definition(logical_id)])

    available_camera = sensorsim_pb2.AvailableCamerasReturn.AvailableCamera(
        logical_id=logical_id,
        intrinsics=sensorsim_pb2.CameraSpec(
            logical_id=logical_id,
            shutter_type=sensorsim_pb2.ShutterType.GLOBAL,
        ),
    )
    available_camera.rig_to_camera.quat.w = 1.0
    await catalog.merge_local_and_sensorsim_cameras("scene-a", [available_camera])

    service = SensorsimService(
        address="localhost:0",
        skip=False,
        camera_catalog=catalog,
    )
    camera = RuntimeCamera(
        logical_id=logical_id,
        render_resolution_hw=(720, 1280),
        clock=Clock(interval_us=100_000, duration_us=33_000, start_us=0),
    )
    trigger = camera.clock.ith_trigger(0)
    ego_trajectory = _make_trajectory(
        [0, 32_999],
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
    )
    traffic_trajectory = _make_trajectory(
        [0, 32_999],
        [(5.0, 1.0, 0.0), (6.0, 1.0, 0.0)],
    )

    request = service.construct_rgb_render_request(
        ego_trajectory=ego_trajectory,
        traffic_trajectories={"car-1": traffic_trajectory},
        camera=camera,
        trigger=trigger,
        scene_id="scene-a",
        image_format=sensorsim_pb2.ImageFormat.JPEG,
        ego_mask_id=None,
    )

    assert len(request.dynamic_objects) == 1
    assert request.dynamic_objects[0].track_id == "car-1"
    assert request.sensor_pose.start_pose.quat.w == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_construct_rgb_render_request_can_omit_dynamic_objects():
    logical_id = "cam_front"
    catalog = CameraCatalog([_make_local_camera_definition(logical_id)])

    available_camera = sensorsim_pb2.AvailableCamerasReturn.AvailableCamera(
        logical_id=logical_id,
        intrinsics=sensorsim_pb2.CameraSpec(
            logical_id=logical_id,
            shutter_type=sensorsim_pb2.ShutterType.GLOBAL,
        ),
    )
    available_camera.rig_to_camera.quat.w = 1.0
    await catalog.merge_local_and_sensorsim_cameras("scene-a", [available_camera])

    service = SensorsimService(
        address="localhost:0",
        skip=False,
        camera_catalog=catalog,
        render_dynamic_objects=False,
    )
    camera = RuntimeCamera(
        logical_id=logical_id,
        render_resolution_hw=(720, 1280),
        clock=Clock(interval_us=100_000, duration_us=33_000, start_us=0),
    )
    trigger = camera.clock.ith_trigger(0)
    ego_trajectory = _make_trajectory(
        [0, 32_999],
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
    )
    traffic_trajectory = _make_trajectory(
        [0, 32_999],
        [(5.0, 1.0, 0.0), (6.0, 1.0, 0.0)],
    )

    request = service.construct_rgb_render_request(
        ego_trajectory=ego_trajectory,
        traffic_trajectories={"car-1": traffic_trajectory},
        camera=camera,
        trigger=trigger,
        scene_id="scene-a",
        image_format=sensorsim_pb2.ImageFormat.JPEG,
        ego_mask_id=None,
    )

    assert len(request.dynamic_objects) == 0
    assert request.sensor_pose.start_pose.quat.w == pytest.approx(1.0)
