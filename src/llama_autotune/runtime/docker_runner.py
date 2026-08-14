from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.schema import StudyConfig
from ..errors import CleanupError, CommandError, UnsupportedError
from ..search_space.schema import SearchSpace
from ..types import Candidate, CommandResult, RuntimeCapabilities
from ..util import (
    atomic_write_json,
    atomic_write_text,
    redact_mapping,
    run_command,
    slugify,
    utc_now,
)
from .ports import PortReservation, port_is_available

_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")


def _docker_inspect_reports_not_found(result: CommandResult, container_id: str) -> bool:
    if not result.returncode or result.timed_out:
        return False
    lines = [line.strip().lower() for line in result.stderr.splitlines() if line.strip()]
    reference = container_id.lower()
    definitive_messages = {
        f"error: no such object: {reference}",
        f"error: no such container: {reference}",
        f"error response from daemon: no such object: {reference}",
        f"error response from daemon: no such container: {reference}",
    }
    return (
        bool(lines)
        and all(line in definitive_messages for line in lines)
        and result.stdout.strip() in {"", "[]"}
    )


def _container_name(study_id: str, trial_id: str) -> str:
    return f"llama-autotune-{slugify(study_id, maximum=24)}-trial-{trial_id}"


class DockerClient:
    def command(
        self, args: list[str], *, timeout: float = 120, check: bool = False
    ) -> CommandResult:
        return run_command(["docker", *args], timeout=timeout, check=check)

    def inspect(self, container_id: str) -> dict[str, Any] | None:
        """Return None only when Docker definitively reports that the object is absent."""

        result = self.command(["inspect", container_id], timeout=30)
        if result.returncode:
            if _docker_inspect_reports_not_found(result, container_id):
                return None
            suffix = " (timed out)" if result.timed_out else ""
            raise CommandError(
                "docker inspect failed"
                f"{suffix} for {container_id!r}: {result.stderr[-500:]}",
                exit_code=result.returncode,
            )
        try:
            payload = json.loads(result.stdout)
        except (json.JSONDecodeError, TypeError) as exc:
            raise CommandError(
                f"docker inspect returned malformed JSON for {container_id!r}"
            ) from exc
        if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
            raise CommandError(
                f"docker inspect returned an invalid payload for {container_id!r}"
            )
        return dict(payload[0])

    def logs(self, container_id: str) -> str:
        result = self.command(["logs", "--timestamps", container_id], timeout=30)
        return result.stdout + result.stderr

    def logs_tail(self, container_id: str, *, lines: int = 200) -> str:
        bounded_lines = max(1, min(int(lines), 5000))
        result = self.command(
            ["logs", "--timestamps", "--tail", str(bounded_lines), container_id],
            timeout=30,
        )
        return result.stdout + result.stderr

    def state(self, container_id: str) -> dict[str, Any] | None:
        inspected = self.inspect(container_id)
        if not inspected:
            return None
        state = inspected.get("State")
        return dict(state) if isinstance(state, dict) else None

    def verify_ownership(self, container_id: str, *, study_id: str, trial_id: str) -> bool:
        inspected = self.inspect(container_id)
        return _inspection_is_owned(
            inspected,
            container_id=container_id,
            study_id=study_id,
            trial_id=trial_id,
        )

    def list_owned(self, study_id: str) -> list[str]:
        result = self.command(
            [
                "ps",
                "-aq",
                "--no-trunc",
                "--filter",
                "label=ai.llama-autotune.managed=true",
                "--filter",
                f"label=ai.llama-autotune.study={study_id}",
            ],
            timeout=30,
            check=True,
        )
        container_ids = [item.strip() for item in result.stdout.split() if item.strip()]
        if any(not re.fullmatch(r"[0-9a-f]{12,64}", item) for item in container_ids):
            raise CommandError("docker returned an invalid managed container ID")
        return container_ids

    def stop_and_remove(
        self,
        container_id: str,
        *,
        study_id: str,
        trial_id: str,
        grace_seconds: int,
    ) -> None:
        inspected = self.inspect(container_id)
        if inspected is None:
            return
        if not _inspection_is_owned(
            inspected,
            container_id=container_id,
            study_id=study_id,
            trial_id=trial_id,
        ):
            raise CleanupError(
                "refusing to remove a container without exact ID and ownership labels"
            )
        stop = self.command(
            ["stop", "--time", str(grace_seconds), container_id],
            timeout=grace_seconds + 30,
        )
        if stop.returncode:
            # A grace timeout permits killing this exact, still-owned container.
            inspected = self.inspect(container_id)
            if inspected is None:
                return
            if not _inspection_is_owned(
                inspected,
                container_id=container_id,
                study_id=study_id,
                trial_id=trial_id,
            ):
                raise CleanupError("container ownership changed before kill")
            killed = self.command(["kill", container_id], timeout=30)
            if killed.returncode and self.inspect(container_id) is not None:
                raise CleanupError(f"cannot kill owned container: {killed.stderr[-500:]}")
        if not self.verify_ownership(container_id, study_id=study_id, trial_id=trial_id):
            if self.inspect(container_id) is None:
                return
            raise CleanupError("container ownership changed before removal")
        removed = self.command(["rm", "--force", container_id], timeout=60)
        remaining = self.inspect(container_id)
        if remaining is None:
            return
        if not _inspection_is_owned(
            remaining,
            container_id=container_id,
            study_id=study_id,
            trial_id=trial_id,
        ):
            raise CleanupError("container ownership changed during removal")
        if removed.returncode:
            raise CleanupError(f"cannot remove owned container: {removed.stderr[-500:]}")
        raise CleanupError("owned container still exists after successful docker rm")


@dataclass
class DockerTrial:
    client: DockerClient
    config: StudyConfig
    capabilities: RuntimeCapabilities
    search_space: SearchSpace
    study_id: str
    trial_id: str
    candidate: Candidate
    reservation: PortReservation
    artifact_dir: Path
    dry_run: bool = False
    container_id: str | None = None
    _ambiguous_container_name: str | None = field(default=None, init=False, repr=False)

    @property
    def endpoint(self) -> str:
        return f"http://{self.config.container.bind_host}:{self.reservation.port}"

    def start(self) -> str | None:
        container_name = _container_name(self.study_id, self.trial_id)
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            self.search_space,
            self.candidate,
            study_id=self.study_id,
            trial_id=self.trial_id,
            port=self.reservation.port,
        )
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            self.artifact_dir / "docker-command.json",
            {
                "args": _redact_docker_args(args),
                "environment": redact_mapping(
                    _candidate_environment(self.config, self.candidate.parameters)
                ),
            },
        )
        if self.dry_run:
            return None
        self._ambiguous_container_name = container_name
        try:
            result = self.client.command(args[1:], timeout=180)
        except Exception as exc:
            self._recover_after_ambiguous_start(exc)
            raise
        try:
            atomic_write_json(self.artifact_dir / "docker-start.json", result.to_dict())
        except Exception as exc:
            self._recover_after_ambiguous_start(exc)
            raise
        if result.returncode:
            failure = CommandError(
                "docker run failed"
                f"{' (timed out)' if result.timed_out else ''}: {result.stderr[-1000:]}",
                exit_code=result.returncode,
            )
            self._recover_after_ambiguous_start(failure)
            raise failure
        container_id = result.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{12,64}", container_id):
            failure = CommandError(f"docker returned an invalid container ID: {container_id!r}")
            self._recover_after_ambiguous_start(failure)
            raise failure
        self.container_id = container_id
        try:
            inspected = self.client.inspect(container_id)
            if not _inspection_is_owned(
                inspected,
                container_id=container_id,
                study_id=self.study_id,
                trial_id=self.trial_id,
            ):
                raise CommandError("started container failed ownership verification")
            atomic_write_json(self.artifact_dir / "docker-inspect.json", inspected)
        except Exception as exc:
            self._recover_after_ambiguous_start(exc)
            raise
        self._ambiguous_container_name = None
        return container_id

    def _resolve_ambiguous_container(self) -> str | None:
        container_name = self._ambiguous_container_name
        if container_name is None:
            return self.container_id
        inspected = self.client.inspect(container_name)
        if inspected is None:
            self._ambiguous_container_name = None
            return None
        container_id = inspected.get("Id")
        if not isinstance(container_id, str) or not re.fullmatch(r"[0-9a-f]{12,64}", container_id):
            raise CleanupError("ambiguous docker run produced an invalid container identity")
        if not _inspection_is_owned(
            inspected,
            container_id=container_id,
            study_id=self.study_id,
            trial_id=self.trial_id,
        ):
            raise CleanupError(
                "refusing to recover a deterministic container name without exact ownership labels"
            )
        self.container_id = container_id
        self._ambiguous_container_name = None
        atomic_write_json(self.artifact_dir / "docker-ambiguous-start-inspect.json", inspected)
        return container_id

    def _recover_after_ambiguous_start(self, original_error: Exception) -> None:
        try:
            container_id = self._resolve_ambiguous_container()
            if container_id is None:
                atomic_write_json(
                    self.artifact_dir / "docker-ambiguous-start-recovery.json",
                    {
                        "captured_at": utc_now(),
                        "state": "container-not-found",
                        "container_id": None,
                        "container_name": _container_name(self.study_id, self.trial_id),
                        "container_removed": True,
                    },
                )
                return
            self.client.stop_and_remove(
                container_id,
                study_id=self.study_id,
                trial_id=self.trial_id,
                grace_seconds=min(30, self.config.safety.cleanup_timeout_seconds),
            )
            if self.client.inspect(container_id) is not None:
                raise CleanupError("owned container still exists after ambiguous-start recovery")
            atomic_write_json(
                self.artifact_dir / "docker-ambiguous-start-recovery.json",
                {
                    "captured_at": utc_now(),
                    "state": "owned-container-removed",
                    "container_id": container_id,
                    "container_name": _container_name(self.study_id, self.trial_id),
                    "container_removed": True,
                },
            )
        except Exception as recovery_error:
            original_error.add_note(f"ambiguous docker-start recovery failed: {recovery_error}")
            try:
                atomic_write_json(
                    self.artifact_dir / "docker-ambiguous-start-recovery.json",
                    {
                        "captured_at": utc_now(),
                        "state": "recovery-failed",
                        "container_id": self.container_id,
                        "container_name": self._ambiguous_container_name,
                        "container_removed": False,
                        "error": f"{type(recovery_error).__name__}: {recovery_error}",
                    },
                )
            except Exception as evidence_error:
                original_error.add_note(
                    f"cannot persist ambiguous-start recovery evidence: {evidence_error}"
                )

    def capture_logs(self) -> str:
        if not self.container_id:
            return ""
        logs = self.client.logs(self.container_id)
        atomic_write_text(self.artifact_dir / "server.log", logs)
        return logs

    def assert_running(self) -> None:
        """Fail readiness immediately when llama-server has already exited."""
        if not self.container_id:
            raise CommandError("trial container was not started")
        state = self.client.state(self.container_id)
        if state is None:
            raise CommandError("trial container disappeared during startup")
        if bool(state.get("Running")):
            return
        exit_code = int(state.get("ExitCode") or 0)
        oom_killed = bool(state.get("OOMKilled"))
        error = str(state.get("Error") or "").strip()
        details = [f"exit code {exit_code}"]
        if oom_killed:
            details.append("Docker OOMKilled=true")
        if error:
            details.append(error)
        raise CommandError(
            "llama-server exited before readiness (" + "; ".join(details) + ")",
            exit_code=exit_code,
        )

    def cleanup(self) -> None:
        error: Exception | None = None
        removed = self.container_id is None and self._ambiguous_container_name is None
        released = False
        cleanup_path = self.artifact_dir / "cleanup.json"
        try:
            atomic_write_json(
                cleanup_path,
                {
                    "captured_at": utc_now(),
                    "state": "cleanup-started",
                    "container_id": self.container_id,
                    "container_reference": (
                        self.container_id or self._ambiguous_container_name
                    ),
                    "container_removed": removed,
                    "host_port": self.reservation.port,
                    "port_released": False,
                    "error": None,
                },
            )
        except Exception as exc:
            error = CleanupError(f"cannot persist cleanup-start evidence: {exc}")
        try:
            if self.container_id is None and self._ambiguous_container_name is not None:
                self._resolve_ambiguous_container()
            if self.container_id:
                self.client.stop_and_remove(
                    self.container_id,
                    study_id=self.study_id,
                    trial_id=self.trial_id,
                    grace_seconds=min(30, self.config.safety.cleanup_timeout_seconds),
                )
                removed = self.client.inspect(self.container_id) is None
                if not removed:
                    raise CleanupError("owned container still exists after removal")
        except Exception as exc:  # cleanup must still release the local reservation
            container_error = (
                exc
                if isinstance(exc, CleanupError)
                else CleanupError(f"container cleanup failed: {exc}")
            )
            if error is None:
                error = container_error
            else:
                error.add_note(f"container cleanup also failed: {container_error}")
        finally:
            try:
                self.reservation.release()
            except Exception as exc:
                if error is None:
                    error = CleanupError(f"cannot release port reservation: {exc}")
                else:
                    error.add_note(f"port reservation release also failed: {exc}")
            deadline = time.monotonic() + min(
                5.0,
                float(self.config.safety.cleanup_timeout_seconds),
            )
            while True:
                released = port_is_available(
                    self.config.container.bind_host,
                    self.reservation.port,
                )
                if released or time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
            if not released and error is None:
                error = CleanupError(
                    f"host port {self.reservation.port} was not released after cleanup"
                )
            try:
                atomic_write_json(
                    cleanup_path,
                    {
                        "captured_at": utc_now(),
                        "state": "cleanup-complete" if error is None else "cleanup-failed",
                        "container_id": self.container_id,
                        "container_reference": (
                            self.container_id or self._ambiguous_container_name
                        ),
                        "container_removed": removed,
                        "host_port": self.reservation.port,
                        "port_released": released,
                        "error": (
                            f"{type(error).__name__}: {error}" if error is not None else None
                        ),
                    },
                )
            except Exception as exc:
                if error is None:
                    error = CleanupError(f"cannot persist cleanup evidence: {exc}")
                else:
                    error.add_note(f"cleanup evidence persistence also failed: {exc}")
        if error:
            raise error

    def __enter__(self) -> DockerTrial:
        try:
            self.start()
        except Exception as exc:
            try:
                self.cleanup()
            except Exception as cleanup_exc:
                exc.add_note(f"startup cleanup also failed: {cleanup_exc}")
            raise
        return self

    def __exit__(self, *_: object) -> None:
        try:
            self.capture_logs()
        finally:
            self.cleanup()


def build_docker_run_args(
    config: StudyConfig,
    capabilities: RuntimeCapabilities,
    search_space: SearchSpace,
    candidate: Candidate,
    *,
    study_id: str,
    trial_id: str,
    port: int,
) -> list[str]:
    base = {} if candidate.parameters.get("_runtime_defaults_control") else config.baseline
    p = search_space.normalize({**base, **candidate.parameters})
    name = _container_name(study_id, trial_id)
    args = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--restart",
        "no",
        "--label",
        "ai.llama-autotune.managed=true",
        "--label",
        f"ai.llama-autotune.study={study_id}",
        "--label",
        f"ai.llama-autotune.trial={trial_id}",
        "--memory",
        config.container.memory_limit,
        "--memory-swap",
        config.container.memory_swap_limit,
        "-p",
        f"{config.container.bind_host}:{port}:{config.container.server_port}",
    ]
    for device in config.container.devices:
        args.extend(["--device", device])
    for group in config.container.groups:
        args.extend(["--group-add", group])
    for mount in config.container.mounts:
        mode = ":ro" if mount.read_only else ""
        args.extend(["-v", f"{mount.source}:{mount.target}{mode}"])
    cpuset = p.get("cpuset_cpus")
    if cpuset:
        args.extend(["--cpuset-cpus", str(cpuset)])
    for key, value in _candidate_environment(config, p).items():
        args.extend(["-e", f"{key}={value}"])
    args.extend(
        [
            "--entrypoint",
            config.llama_cpp.server_binary,
            config.llama_cpp.image,
            "--model",
            config.model.container_path,
            "--alias",
            config.model.alias,
            _require_flag(capabilities, "--host"),
            "0.0.0.0",
            _require_flag(capabilities, "--port"),
            str(config.container.server_port),
            _require_flag(capabilities, "--ctx-size"),
            str(config.immutable.ctx_size),
            _require_flag(capabilities, "--parallel"),
            str(config.immutable.parallel),
        ]
    )
    immutable_runtime_arguments: tuple[tuple[str, Any], ...] = (
        ("--cache-ram", config.immutable.cache_ram_mib),
        ("--ctx-checkpoints", config.immutable.ctx_checkpoints),
        ("--slot-prompt-similarity", config.immutable.slot_prompt_similarity),
        ("--sleep-idle-seconds", config.immutable.sleep_idle_seconds),
        ("--fit", config.immutable.fit),
    )
    for flag, value in immutable_runtime_arguments:
        if capabilities.supports(flag):
            args.extend([flag, str(value)])
    mappings: tuple[tuple[str, tuple[str, ...], Any], ...] = (
        ("llama_devices", ("--device",), _comma),
        ("gpu_layers", ("--gpu-layers", "--n-gpu-layers"), str),
        ("split_mode", ("--split-mode",), str),
        ("tensor_split", ("--tensor-split",), _comma),
        ("batch_size", ("--batch-size",), str),
        ("ubatch_size", ("--ubatch-size",), str),
        ("threads", ("--threads",), str),
        ("threads_batch", ("--threads-batch",), str),
        ("cache_type_k", ("--cache-type-k",), str),
        ("cache_type_v", ("--cache-type-v",), str),
        ("flash_attention", ("--flash-attn",), str),
        ("poll", ("--poll",), str),
        ("poll_batch", ("--poll-batch",), str),
        ("main_gpu", ("--main-gpu",), str),
        ("numa", ("--numa",), str),
    )
    for key, flags, formatter in mappings:
        if key in p and p[key] is not None:
            args.extend([_require_flag(capabilities, *flags), formatter(p[key])])
    for spec in search_space.parameters:
        if (
            spec.runtime_flag
            and spec.name in p
            and spec.name not in {item[0] for item in mappings}
            and spec.name not in {
                "mtp_enabled", "backend_sampling", "repack", "kv_unified", "swa_full",
                "mtp_backend_sampling",
            }
        ):
            args.extend([_require_flag(capabilities, spec.runtime_flag), str(p[spec.name])])
    if p.get("mtp_enabled") is False:
        # A no-MTP control must be explicit; omitting the flag is ambiguous
        # because build defaults and environment variables can change.
        args.extend([_require_flag(capabilities, "--spec-type"), "none"])
    elif (
        config.mtp.policy in {"required", "required_if_supported"}
        and capabilities.supports("--spec-type")
        and p.get("spec_type") is None
    ):
        # Old study files may predate an explicit baseline spec_type. Required
        # MTP must never silently degrade into llama.cpp's non-speculative
        # runtime defaults.
        args.extend(["--spec-type", "draft-mtp"])
    if p.get("mmap") is True:
        args.append(_require_flag(capabilities, "--mmap"))
    elif p.get("mmap") is False:
        args.append(_require_flag(capabilities, "--no-mmap"))
    if p.get("mlock") is True:
        args.append(_require_flag(capabilities, "--mlock"))
    elif p.get("mlock") is False and capabilities.supports("--no-mlock"):
        args.append("--no-mlock")
    if p.get("kv_offload") is False:
        args.append(_require_flag(capabilities, "--no-kv-offload"))
    if p.get("op_offload") is False:
        args.append(_require_flag(capabilities, "--no-op-offload"))
    if p.get("backend_sampling") is True:
        args.append(_require_flag(capabilities, "--backend-sampling"))
    if "repack" in p:
        args.append(_require_flag(capabilities, "--repack" if p["repack"] else "--no-repack"))
    if "kv_unified" in p:
        args.append(
            _require_flag(
                capabilities,
                "--kv-unified" if p["kv_unified"] else "--no-kv-unified",
            )
        )
    if p.get("swa_full") is True:
        args.append(_require_flag(capabilities, "--swa-full"))
    if "mtp_backend_sampling" in p:
        args.append(
            _require_flag(
                capabilities,
                (
                    "--spec-draft-backend-sampling"
                    if p["mtp_backend_sampling"]
                    else "--no-spec-draft-backend-sampling"
                ),
            )
        )
    template = config.model.chat_template
    if template.mode == "external":
        if not template.external_container_path:
            raise UnsupportedError("external chat-template mode needs a path")
        args.extend(
            [
                _require_flag(capabilities, "--chat-template-file"),
                template.external_container_path,
            ]
        )
    elif template.mode not in {"embedded", "inspect_and_preserve"}:
        raise UnsupportedError(f"unresolved chat-template mode: {template.mode}")
    return args


def _candidate_environment(config: StudyConfig, p: dict[str, Any]) -> dict[str, str]:
    # CUDA runtime enumeration is otherwise allowed to differ from nvidia-smi's
    # physical PCI ordering.  Setting this is harmless on non-CUDA containers and
    # makes NVIDIA multi-GPU attribution deterministic when CUDA is present.
    values: dict[str, Any] = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    candidate_env = p.get("environment", {})
    if isinstance(candidate_env, dict):
        values.update(candidate_env)
    if p.get("hip_visible_devices") is not None:
        values["HIP_VISIBLE_DEVICES"] = p["hip_visible_devices"]
    if p.get("gpu_max_hw_queues") is not None:
        values["GPU_MAX_HW_QUEUES"] = p["gpu_max_hw_queues"]
    visibility_env = p.get("device_visibility_env")
    if visibility_env and p.get("visible_device_indices") is not None:
        values[str(visibility_env)] = p["visible_device_indices"]
    result: dict[str, str] = {}
    for key, value in values.items():
        if not _ENV_NAME.fullmatch(str(key)):
            raise ValueError(f"invalid environment name: {key!r}")
        rendered = str(value)
        if "\x00" in rendered or "\n" in rendered or "\r" in rendered:
            raise ValueError(f"invalid environment value for {key}")
        result[str(key)] = rendered
    return result


def _redact_docker_args(args: list[str]) -> list[str]:
    redacted = list(args)
    for index, value in enumerate(args[:-1]):
        if value not in {"-e", "--env"}:
            continue
        assignment = args[index + 1]
        key, separator, raw_value = assignment.partition("=")
        if not separator:
            continue
        safe_value = redact_mapping({key: raw_value})[key]
        redacted[index + 1] = f"{key}={safe_value}"
    return redacted


def _require_flag(capabilities: RuntimeCapabilities, *names: str) -> str:
    for name in names:
        if capabilities.supports(name):
            return name
    raise UnsupportedError(f"exact llama-server build lacks required flag: {' / '.join(names)}")


def _comma(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    raise ValueError(
        f"expected string/list for comma-separated argument, got {type(value).__name__}"
    )


def _inspection_is_owned(
    inspected: dict[str, Any] | None,
    *,
    container_id: str,
    study_id: str,
    trial_id: str,
) -> bool:
    if not inspected or inspected.get("Id") != container_id:
        return False
    labels = inspected.get("Config", {}).get("Labels") or {}
    return (
        labels.get("ai.llama-autotune.managed") == "true"
        and labels.get("ai.llama-autotune.study") == study_id
        and labels.get("ai.llama-autotune.trial") == trial_id
    )
