from __future__ import annotations

import argparse
from pathlib import Path

from .bridge import BridgeOptions, serve_alpasim_bridge


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tdai-alpasim-bridge",
        description="Serve an AlpaSim-compatible sensorsim bridge backed by the TDAI render API.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser(
        "serve",
        help="Forward AlpaSim RGB render requests to the TDAI render API.",
    )
    serve_parser.add_argument("scene_dir", type=Path, help="Path to the TDAI scene directory.")
    serve_parser.add_argument("--config-path", type=Path, help="Optional explicit path to model_data_config.json.")
    serve_parser.add_argument("--api-base-url", default="http://127.0.0.1:5000")
    serve_parser.add_argument("--grpc-host", default="0.0.0.0")
    serve_parser.add_argument("--grpc-port", type=int, default=6101)
    serve_parser.add_argument(
        "--camera-map",
        action="append",
        default=[],
        help="Map an AlpaSim logical camera id to a TDAI sensor name, e.g. camera_front=1.",
    )
    serve_parser.add_argument(
        "--reference-sensor",
        help=(
            "Sensor name to treat as the ego/reference rig when deriving rig-to-camera extrinsics. "
            "Defaults to the mapped sensor for the first camera."
        ),
    )
    serve_parser.add_argument(
        "--scene-id",
        action="append",
        dest="scene_ids",
        default=[],
        help="Optional AlpaSim scene id alias accepted by the bridge. Repeat to add aliases.",
    )
    serve_parser.add_argument("--container-data-dir", default="/tdai-api/data")
    serve_parser.add_argument(
        "--container-scene-root",
        type=Path,
        help="Optional host path corresponding to the API container mount root. Defaults to scene_dir.",
    )
    serve_parser.add_argument("--startup-timeout-sec", type=float, default=180.0)
    serve_parser.add_argument(
        "--alpasim-grpc-root",
        type=Path,
        help="Path to the directory containing alpasim_grpc/, e.g. /path/to/alpasim/src/grpc.",
    )
    serve_parser.add_argument("--run-docker", action="store_true")
    serve_parser.add_argument("--docker-image", help="TDAI API Docker image to run when --run-docker is set.")
    serve_parser.add_argument("--docker-api-port", type=int, default=5000)
    serve_parser.add_argument("--docker-viewer-port", type=int, default=8080)
    serve_parser.add_argument(
        "--camera-override-path",
        type=Path,
        help="Optional JSON file overriding the advertised AlpaSim camera calibration.",
    )
    serve_parser.add_argument(
        "--input-pose-frame",
        choices=("global", "reference-local", "reference-origin"),
        default="reference-origin",
        help=(
            "How to map incoming AlpaSim sensor poses into the TDAI scene. "
            "'reference-origin' aligns the first render pose to the source pose, then preserves "
            "AlpaSim map-frame deltas."
        ),
    )
    serve_parser.add_argument(
        "--input-time-frame",
        choices=("absolute", "reference-relative"),
        default="absolute",
        help="How to interpret incoming AlpaSim frame timestamps.",
    )
    serve_parser.add_argument("--quiet", action="store_true", help="Suppress bridge logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        return serve_alpasim_bridge(
            BridgeOptions(
                scene_dir=args.scene_dir,
                api_base_url=args.api_base_url,
                grpc_host=args.grpc_host,
                grpc_port=args.grpc_port,
                config_path=args.config_path,
                container_data_dir=args.container_data_dir,
                container_scene_root=args.container_scene_root,
                startup_timeout_sec=args.startup_timeout_sec,
                alpasim_grpc_root=args.alpasim_grpc_root,
                scene_ids=list(args.scene_ids or []),
                camera_mappings=list(args.camera_map or []),
                reference_sensor=args.reference_sensor,
                run_docker=args.run_docker,
                docker_image=args.docker_image,
                docker_api_port=args.docker_api_port,
                docker_viewer_port=args.docker_viewer_port,
                input_pose_frame=args.input_pose_frame,
                input_time_frame=args.input_time_frame,
                camera_override_path=args.camera_override_path,
                quiet=args.quiet,
            )
        )

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
