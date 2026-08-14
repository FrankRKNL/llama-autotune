from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config.schema import StudyConfig
from ..errors import DiscoveryError
from ..types import RuntimeCapabilities
from ..util import run_command

_FLAG = re.compile(r"(?<![\w-])(--[a-zA-Z0-9][a-zA-Z0-9-]*)")
_SHORT_FLAG = re.compile(r"(?<![\w-])(-[a-zA-Z][a-zA-Z0-9]*)")
_ENUM = re.compile(r"\{([a-zA-Z0-9_|,.-]+)\}|\[([a-zA-Z0-9_|,.-]+)\]")


@dataclass(frozen=True)
class HelpOptionBlock:
    declaration: str
    text: str
    long_flags: tuple[str, ...]
    short_flags: tuple[str, ...]

    @property
    def canonical(self) -> str:
        return self.long_flags[0]


def parse_help_option_blocks(help_text: str) -> tuple[HelpOptionBlock, ...]:
    """Parse llama.cpp help without treating flags mentioned in descriptions as aliases."""
    blocks: list[HelpOptionBlock] = []
    declaration: str | None = None
    lines: list[str] = []

    def flush() -> None:
        nonlocal declaration, lines
        if declaration is None:
            return
        longs = tuple(dict.fromkeys(_FLAG.findall(declaration)))
        shorts = tuple(dict.fromkeys(_SHORT_FLAG.findall(declaration)))
        if longs:
            blocks.append(
                HelpOptionBlock(
                    declaration=declaration.strip(),
                    text="\n".join(lines).strip(),
                    long_flags=longs,
                    short_flags=shorts,
                )
            )
        declaration = None
        lines = []

    for raw in help_text.splitlines():
        stripped = raw.strip()
        # A real option declaration begins at the left help column with '-'.
        is_decl = bool(stripped.startswith('-') and _FLAG.search(stripped))
        if is_decl:
            flush()
            declaration = stripped
            lines = [stripped]
        elif declaration is not None:
            if stripped.startswith('-----'):
                flush()
            elif stripped:
                lines.append(stripped)
            else:
                # Preserve a block across cosmetic wrapping but don't need blanks.
                pass
    flush()
    return tuple(blocks)


def _allowed_values(block: HelpOptionBlock) -> tuple[str, ...]:
    text = block.text
    match = re.search(r"allowed values:\s*(.*?)(?:\(default:|\(env:|$)", text, re.I | re.S)
    if match:
        values = tuple(
            token.strip()
            for token in match.group(1).replace('\n', ' ').split(',')
            if re.fullmatch(r"[A-Za-z0-9_.+-]+", token.strip())
        )
        if values:
            return values
    enum_match = _ENUM.search(block.declaration)
    if enum_match:
        raw = enum_match.group(1) or enum_match.group(2)
        values = tuple(v for v in re.split(r"[|,]", raw) if v)
        if values:
            return values
    if block.canonical == '--spec-type':
        m = re.search(r"--spec-type\s+([A-Za-z0-9-]+(?:,[A-Za-z0-9-]+)+)", block.declaration)
        if m:
            return tuple(m.group(1).split(','))
    return ()


def _default_value(block: HelpOptionBlock) -> Any:
    match = re.search(r"\(default:\s*([^\)]+)\)", block.text, re.I)
    if not match:
        return None
    raw = match.group(1).strip().strip('"')
    lowered = raw.lower()
    if lowered in {'true','enabled','on'}:
        return True
    if lowered in {'false','disabled','off'}:
        return False
    if lowered in {'auto','all','none'}:
        return lowered
    try:
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return raw


def parse_server_help(
    help_text: str,
    *,
    version_text: str = "",
    device_text: str = "",
    binary_sha256: str | None = None,
    image_id: str | None = None,
    image_digests: tuple[str, ...] = (),
) -> RuntimeCapabilities:
    flags: set[str] = set()
    aliases: dict[str, str] = {}
    enum_values: dict[str, tuple[str, ...]] = {}
    defaults: dict[str, Any] = {}
    option_help: dict[str, str] = {}
    for block in parse_help_option_blocks(help_text):
        canonical = block.canonical
        values = _allowed_values(block)
        default = _default_value(block)
        for name in (*block.long_flags, *block.short_flags):
            flags.add(name) if name.startswith('--') else None
            aliases[name] = canonical
        for name in block.long_flags:
            option_help[name] = block.text
            if values:
                enum_values[name] = values
            if default is not None:
                defaults[name] = default
    return RuntimeCapabilities(
        version_text=version_text,
        help_text=help_text,
        device_text=device_text,
        flags=frozenset(flags),
        aliases=aliases,
        enum_values=enum_values,
        defaults=defaults,
        option_help=option_help,
        binary_sha256=binary_sha256,
        image_id=image_id,
        image_digests=image_digests,
    )

def inspect_llama_image(config: StudyConfig, artifact_dir: Path | None = None) -> dict[str, Any]:
    image = config.llama_cpp.image
    binary = config.llama_cpp.server_binary
    inspect = run_command(["docker", "image", "inspect", image], timeout=60, check=True)
    try:
        inspected = json.loads(inspect.stdout)
        image_data = inspected[0]
    except (json.JSONDecodeError, IndexError, TypeError) as exc:
        raise DiscoveryError(f"cannot parse docker image inspect output: {exc}") from exc

    base = _docker_discovery_prefix(config)
    version = run_command([*base, "--entrypoint", binary, image, "--version"], timeout=120)
    help_result = run_command([*base, "--entrypoint", binary, image, "--help"], timeout=120)
    devices = run_command(
        [
            *_docker_discovery_prefix(config, include_devices=True),
            "--entrypoint",
            binary,
            image,
            "--list-devices",
        ],
        timeout=120,
    )
    sha = run_command([*base, "--entrypoint", "/usr/bin/sha256sum", image, binary], timeout=120)
    libraries = run_command([*base, "--entrypoint", "/usr/bin/ldd", image, binary], timeout=120)
    if help_result.returncode:
        raise DiscoveryError(f"llama-server --help failed in image: {help_result.stderr[-1000:]}")
    digest = _first_sha256(sha.stdout)
    capabilities = parse_server_help(
        help_result.stdout + "\n" + help_result.stderr,
        version_text=version.stdout + version.stderr,
        device_text=devices.stdout + devices.stderr,
        binary_sha256=digest,
        image_id=image_data.get("Id"),
        image_digests=tuple(image_data.get("RepoDigests") or ()),
    )
    result: dict[str, Any] = {
        "image": image,
        "image_id": capabilities.image_id,
        "repo_digests": list(capabilities.image_digests),
        "binary": binary,
        "binary_sha256": digest,
        "version": capabilities.version_text,
        "flags": sorted(capabilities.flags),
        "aliases": capabilities.aliases,
        "enum_values": {key: list(value) for key, value in capabilities.enum_values.items()},
        "devices": capabilities.device_text,
        "linked_libraries": libraries.stdout,
        "raw": {
            "image_inspect": image_data,
            "version": version.to_dict(),
            "help": help_result.to_dict(),
            "devices": devices.to_dict(),
            "sha256": sha.to_dict(),
            "ldd": libraries.to_dict(),
        },
    }
    if artifact_dir:
        from ..util import atomic_write_json, atomic_write_text

        artifact_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(artifact_dir / "image-inspection.json", result)
        atomic_write_text(artifact_dir / "llama-server-help.txt", capabilities.help_text)
        atomic_write_text(artifact_dir / "llama-server-version.txt", capabilities.version_text)
        atomic_write_text(artifact_dir / "llama-server-devices.txt", capabilities.device_text)
    return result


def capabilities_from_inspection(data: dict[str, Any]) -> RuntimeCapabilities:
    raw = data.get("raw", {})
    help_command = raw.get("help", {})
    return parse_server_help(
        str(help_command.get("stdout", "")) + "\n" + str(help_command.get("stderr", "")),
        version_text=str(data.get("version", "")),
        device_text=str(data.get("devices", "")),
        binary_sha256=data.get("binary_sha256"),
        image_id=data.get("image_id"),
        image_digests=tuple(data.get("repo_digests", [])),
    )


def _logical_help_lines(text: str) -> list[str]:
    result: list[str] = []
    current = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if current:
                result.append(current)
                current = ""
            continue
        if _FLAG.search(stripped):
            if current:
                result.append(current)
            current = stripped
        elif current and (
            stripped.startswith(("allowed values:", "-", "one of:", "choices:"))
            or "(default:" in stripped
        ):
            current += " " + stripped
        elif current:
            result.append(current)
            current = ""
    if current:
        result.append(current)
    return result


def _docker_discovery_prefix(config: StudyConfig, *, include_devices: bool = False) -> list[str]:
    # `--rm` containers have Docker's default no-restart behavior. Supplying
    # both flags is rejected by some Docker releases as a contradictory policy.
    args = ["docker", "run", "--rm", "--network", "none"]
    if include_devices:
        for device in config.container.devices:
            args.extend(["--device", device])
        for group in config.container.groups:
            args.extend(["--group-add", group])
    return args


def _first_sha256(text: str) -> str | None:
    match = re.search(r"\b([0-9a-fA-F]{64})\b", text)
    return match.group(1).lower() if match else None
