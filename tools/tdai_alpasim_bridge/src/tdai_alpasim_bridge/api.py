from __future__ import annotations

from dataclasses import dataclass
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

import requests


class TdaiApiError(RuntimeError):
    """Raised when the TDAI API returns an unexpected response."""


@dataclass(frozen=True)
class DockerContainer:
    container_id: str
    image: str


class TdaiApiClient:
    def __init__(self, base_url: str, request_timeout_sec: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_timeout_sec = request_timeout_sec

    def wait_until_ready(self, timeout_sec: float = 180.0, poll_interval_sec: float = 2.0) -> None:
        deadline = time.time() + timeout_sec
        last_error: Exception | None = None
        while time.time() < deadline:
            try:
                response = requests.get(self.base_url, timeout=2.0)
                if response.status_code < 500:
                    return
            except requests.RequestException as error:
                last_error = error
            time.sleep(poll_interval_sec)

        raise TimeoutError(f"TDAI API at {self.base_url} was not ready within {timeout_sec:.0f}s. {last_error}")

    def load_model(self, config_path: str) -> None:
        response = self._post_json("/load", {"config_path": config_path})
        self._raise_for_status(response, "load")

    def render_camera(self, payload: dict[str, Any]) -> bytes:
        response = self._post_json("/render", payload)
        self._raise_for_status(response, "render")
        return response.content

    def render_lidar(self, payload: dict[str, Any], requested_keys: list[str] | None) -> tuple[bytes, list[str]]:
        payload_to_send = dict(payload)
        if requested_keys:
            payload_to_send["keys"] = requested_keys

        response = self._post_json("/render_lidar", payload_to_send)
        if response.ok:
            return response.content, requested_keys or ["lidar_range"]

        if requested_keys and response.status_code in {400, 422} and "key" in response.text.lower():
            fallback_payload = dict(payload)
            response = self._post_json("/render_lidar", fallback_payload)
            self._raise_for_status(response, "render_lidar")
            return response.content, ["lidar_range"]

        self._raise_for_status(response, "render_lidar")
        return response.content, requested_keys or ["lidar_range"]

    def _post_json(self, endpoint: str, payload: dict[str, Any]) -> requests.Response:
        return requests.post(
            f"{self.base_url}{endpoint}",
            json=payload,
            timeout=self.request_timeout_sec,
        )

    @staticmethod
    def _raise_for_status(response: requests.Response, route_name: str) -> None:
        if response.ok:
            return
        raise TdaiApiError(
            f"{route_name} failed with status {response.status_code}: {response.text.strip() or '<no response body>'}"
        )


def start_docker_container(
    scene_dir: Path,
    image: str,
    host_api_port: int,
    host_viewer_port: int,
    container_data_dir: str = "/tdai-api/data",
) -> DockerContainer:
    scene_dir = scene_dir.expanduser().resolve()
    command = [
        "docker",
        "run",
        "-d",
        "--rm",
        "--gpus=all",
        "--mount",
        f"type=bind,src={scene_dir},dst={container_data_dir}",
        "-p",
        f"{host_api_port}:5000",
        "-p",
        f"{host_viewer_port}:8080",
        image,
    ]
    _assert_nvidia_runtime_ready()
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        stdout = error.stdout.strip()
        stderr = error.stderr.strip()
        details = stderr or stdout or "<no process output>"
        raise RuntimeError(
            "Failed to start the TDAI Docker container.\n"
            f"Command: {shlex.join(command)}\n"
            f"Docker output: {details}"
        ) from error
    return DockerContainer(container_id=completed.stdout.strip(), image=image)


def stop_docker_container(container: DockerContainer) -> None:
    subprocess.run(
        ["docker", "stop", container.container_id],
        check=False,
        capture_output=True,
        text=True,
    )


def _assert_nvidia_runtime_ready() -> None:
    command = ["nvidia-smi"]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        stdout = error.stdout.strip()
        stderr = error.stderr.strip()
        details = stderr or stdout or "<no process output>"
        hint = ""
        if "Driver/library version mismatch" in details:
            hint = (
                "\nHint: the host NVIDIA kernel module and userspace libraries are out of sync. "
                "A host reboot or driver service repair is usually required before GPU containers can start."
            )
        raise RuntimeError(
            "GPU runtime preflight failed before Docker startup.\n"
            f"Command: {shlex.join(command)}\n"
            f"nvidia-smi output: {details}{hint}"
        ) from error
