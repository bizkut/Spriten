from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_NAME = "spriten.toml"
DEFAULT_DATA_DIR = Path("var")
DEFAULT_MODELS_DIR = Path("models")


# Engines that leave this computer, and those billed per use.
REMOTE_ENGINES = ("codex-cli", "codex-sound", "agy-cli", "claude-api", "claude-cli", "fm", "openai-api", "opencode-api")
METERED_ENGINES = ("claude-api", "openai-api", "opencode-api")
AUDIO_ENGINES = {
    "sound": ("codex-sound", "local-audio"),
    "ambience": ("codex-sound", "local-audio"),
    "music": ("codex-sound", "local-audio", "procedural-synth"),
}


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class KeysConfig:
    """API keys; left out of `repr` so they cannot end up in a log."""

    anthropic: str = field(default="", repr=False)
    openai: str = field(default="", repr=False)
    opencode: str = field(default="", repr=False)


@dataclass(frozen=True)
class OpenAIConfig:
    image_model: str = "gpt-image-2.6-flare"
    quality: str = "medium"


@dataclass(frozen=True)
class OpenCodeConfig:
    image_model: str = "seedream-5.5"
    quality: str = "medium"
    plan: str = "balance"  # balance | go; images always bill the balance


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    allowed_hosts: tuple[str, ...] = ()  # names a browser may use, besides localhost and IP addresses
    max_active_jobs: int = 5


@dataclass(frozen=True)
class CodexConfig:
    binary: str = "codex"
    model: str = "gpt-6.1-terra"
    structure_model: str = "gpt-6.1-sol"
    timeout_s: float = 300.0
    max_concurrency: int = 2
    sandbox: str = "workspace-write"
    daybreak: bool = False


@dataclass(frozen=True)
class AgyConfig:
    binary: str = "agy"
    model: str = ""  # the agent's text model; the image model cannot be chosen
    timeout_s: float = 240.0
    max_concurrency: int = 2


@dataclass(frozen=True)
class ClaudeConfig:
    model: str = ""
    provider: str = "api"  # api (Anthropic key) | opencode (OpenCode key) | cli (Claude Code sign-in)
    binary: str = "claude"


@dataclass(frozen=True)
class EnginesConfig:
    image: tuple[str, ...] = ("codex-cli",)
    fallback: tuple[str, ...] = ("codex-cli", "local-mlx")
    # Tried in this order.
    sound: tuple[str, ...] = ()
    ambience: tuple[str, ...] = ()  # looping sounds; empty: same as sound
    music: tuple[str, ...] = ("procedural-synth",)
    allow_metered: bool = False
    remote_engines: tuple[str, ...] = REMOTE_ENGINES
    paid_images_per_day: int = 20
    paid_texts_per_day: int = 200


@dataclass(frozen=True)
class LocalConfig:
    enabled: bool = True
    model: str = "q8"  # q8 | q4 (mflux-community Z-Image Turbo quantized repos)
    model_repo_q8: str = "mflux-community/z-image-turbo-mflux-q8"
    model_repo_q4: str = "mflux-community/z-image-turbo-mflux-q4"
    lora_repo: str = "tarn59/pixel_art_style_lora_z_image_turbo"
    lora_file: str = "pixel_art_style_z_image_turbo.safetensors"
    lora_scale: float = 0.8
    bake_lora: bool = True
    steps: int = 9
    width: int = 768
    height: int = 768
    idle_unload_minutes: float = 10.0
    max_working_set_gb: float = 18.0
    min_free_gb: float = 1.5
    matte_backend: str = "border"  # border | birefnet | auto
    matte_repo: str = "onnx-community/BiRefNet_lite-ONNX"
    matte_file: str = "onnx/model.onnx"
    matte_input_size: int = 1024
    offline: bool = False
    small_text_encoder: bool = False


@dataclass(frozen=True)
class AudioConfig:
    local_model: str = "mlx-community/stable-audio-3-medium"


@dataclass(frozen=True)
class Config:
    port: int = 8787
    data_dir: Path = DEFAULT_DATA_DIR
    models_dir: Path = DEFAULT_MODELS_DIR
    server: ServerConfig = field(default_factory=ServerConfig)
    engines: EnginesConfig = field(default_factory=EnginesConfig)
    codex: CodexConfig = field(default_factory=CodexConfig)
    claude: ClaudeConfig = field(default_factory=ClaudeConfig)
    local: LocalConfig = field(default_factory=LocalConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    agy: AgyConfig = field(default_factory=AgyConfig)
    keys: KeysConfig = field(default_factory=KeysConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    opencode: OpenCodeConfig = field(default_factory=OpenCodeConfig)
    source: Path | None = None

    def api_key(self, provider: str) -> str:
        """The key from [keys], else from ANTHROPIC_API_KEY, OPENAI_API_KEY or OPENCODE_API_KEY."""
        return getattr(self.keys, provider) or os.environ.get(f"{provider.upper()}_API_KEY", "")

    @property
    def base_url(self) -> str:
        host = os.environ.get("SPRITEN_HOST", self.server.host)
        port = int(os.environ.get("SPRITEN_PORT", self.port))
        return f"http://{host}:{port}"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


def find_config(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("SPRITEN_CONFIG")
    if env:
        return Path(env).expanduser()
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        cand = base / DEFAULT_CONFIG_NAME
        if cand.exists():
            return cand
    return cwd / DEFAULT_CONFIG_NAME


def _path(value: object, default: Path, base: Path) -> Path:
    """Resolve a configured path; relative paths start at the config file's folder."""
    return (base / Path(str(value or default)).expanduser()).resolve()


def _limit(raw: dict[str, Any], name: str) -> int:
    value = raw.get(name, getattr(EnginesConfig, name))
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"[engines] {name} must be a whole number, 0 or higher")
    return value


def _audio_engines(raw: dict[str, Any], role: str) -> tuple[str, ...]:
    names = tuple(raw.get(role, getattr(EnginesConfig, role)))
    for name in names:
        if name not in AUDIO_ENGINES[role]:
            raise ConfigError(f'[engines] {role}: unknown engine "{name}" (use {", ".join(AUDIO_ENGINES[role])})')
    return names


def _read_toml(p: Path) -> dict[str, Any]:
    try:
        with p.open("rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {p}: {exc}") from exc


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        old = out.get(key)
        out[key] = _merge(old, value) if isinstance(old, dict) and isinstance(value, dict) else value
    return out


def _parse_keys(raw: dict[str, Any], source: Path) -> KeysConfig:
    """Messages name the entry, never its value."""
    keys: dict[str, str] = {}
    for name, value in raw.items():
        if name not in KeysConfig.__dataclass_fields__:
            raise ConfigError(f"unknown entry [keys] {name} in {source} (use anthropic, openai or opencode)")
        text = value.strip() if isinstance(value, str) else None
        if text is None or not re.fullmatch(r"[!-~]*", text):
            raise ConfigError(f"[keys] {name} in {source} is not a valid API key")
        keys[name] = text
    return KeysConfig(**keys)


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    p = find_config(path)
    if not p.exists():
        raise ConfigError(f"config not found: {p} (set SPRITEN_CONFIG or run from the repo root)")
    raw = _read_toml(p)
    # Personal settings next to the shared file, e.g. spriten.local.toml.
    personal = p.with_name(f"{p.stem}.local{p.suffix}")
    if raw.get("keys"):
        raise ConfigError(f"API keys do not belong in {p}, which is shared; move [keys] to {personal.name}")
    if personal.is_file():
        raw = _merge(raw, _read_toml(personal))
    keys = _parse_keys(raw.get("keys") or {}, personal)

    srv_raw = raw.get("server", {}) or {}
    sd = ServerConfig()
    server = ServerConfig(
        host=str(srv_raw.get("host", sd.host)),
        allowed_hosts=tuple(str(h).lower() for h in srv_raw.get("allowed_hosts", sd.allowed_hosts)),
        max_active_jobs=int(srv_raw.get("max_active_jobs", sd.max_active_jobs)),
    )

    eng_raw = raw.get("engines", {}) or {}
    defaults = EnginesConfig()
    engines = EnginesConfig(
        image=tuple(eng_raw.get("image", defaults.image)),
        fallback=tuple(eng_raw.get("fallback", defaults.fallback)),
        sound=_audio_engines(eng_raw, "sound"),
        ambience=_audio_engines(eng_raw, "ambience"),
        music=_audio_engines(eng_raw, "music"),
        allow_metered=bool(eng_raw.get("allow_metered", defaults.allow_metered)),
        # The built-in ones stay remote whatever the file says.
        remote_engines=tuple(dict.fromkeys((*REMOTE_ENGINES, *eng_raw.get("remote_engines", ())))),
        paid_images_per_day=_limit(eng_raw, "paid_images_per_day"),
        paid_texts_per_day=_limit(eng_raw, "paid_texts_per_day"),
    )
    cd = CodexConfig()
    codex_raw = raw.get("codex", {}) or {}
    codex = CodexConfig(
        binary=str(codex_raw.get("binary", cd.binary)),
        model=str(codex_raw.get("model", cd.model)),
        structure_model=str(codex_raw.get("structure_model", cd.structure_model)),
        timeout_s=float(codex_raw.get("timeout_s", cd.timeout_s)),
        max_concurrency=int(codex_raw.get("max_concurrency", cd.max_concurrency)),
        sandbox=str(codex_raw.get("sandbox", cd.sandbox)),
        daybreak=bool(codex_raw.get("daybreak", cd.daybreak)),
    )
    claude_raw = raw.get("claude", {}) or {}
    claude = ClaudeConfig(
        model=str(claude_raw.get("model", ClaudeConfig.model)),
        provider=str(claude_raw.get("provider", ClaudeConfig.provider)),
        binary=str(claude_raw.get("binary", ClaudeConfig.binary)),
    )
    if claude.provider not in ("api", "opencode", "cli"):
        raise ConfigError(f'[claude] provider must be "api", "opencode" or "cli", got "{claude.provider}"')
    agy_raw = raw.get("agy", {}) or {}
    agy = AgyConfig(
        binary=str(agy_raw.get("binary", AgyConfig.binary)),
        model=str(agy_raw.get("model", AgyConfig.model)),
        timeout_s=float(agy_raw.get("timeout_s", AgyConfig.timeout_s)),
        max_concurrency=int(agy_raw.get("max_concurrency", AgyConfig.max_concurrency)),
    )
    oa_raw, oc_raw = raw.get("openai", {}) or {}, raw.get("opencode", {}) or {}
    openai = OpenAIConfig(
        image_model=str(oa_raw.get("image_model", OpenAIConfig.image_model)),
        quality=str(oa_raw.get("quality", OpenAIConfig.quality)),
    )
    opencode = OpenCodeConfig(
        image_model=str(oc_raw.get("image_model", OpenCodeConfig.image_model)),
        quality=str(oc_raw.get("quality", OpenCodeConfig.quality)),
        plan=str(oc_raw.get("plan", OpenCodeConfig.plan)),
    )
    if opencode.plan not in ("balance", "go"):
        raise ConfigError(f'[opencode] plan must be "balance" or "go", got "{opencode.plan}"')
    loc_raw = raw.get("local", {}) or {}
    ld = LocalConfig()
    local = LocalConfig(
        enabled=bool(loc_raw.get("enabled", ld.enabled)),
        model=str(loc_raw.get("model", ld.model)),
        model_repo_q8=str(loc_raw.get("model_repo_q8", ld.model_repo_q8)),
        model_repo_q4=str(loc_raw.get("model_repo_q4", ld.model_repo_q4)),
        lora_repo=str(loc_raw.get("lora_repo", ld.lora_repo)),
        lora_file=str(loc_raw.get("lora_file", ld.lora_file)),
        lora_scale=float(loc_raw.get("lora_scale", ld.lora_scale)),
        bake_lora=bool(loc_raw.get("bake_lora", ld.bake_lora)),
        steps=int(loc_raw.get("steps", ld.steps)),
        width=int(loc_raw.get("width", ld.width)),
        height=int(loc_raw.get("height", ld.height)),
        idle_unload_minutes=float(loc_raw.get("idle_unload_minutes", ld.idle_unload_minutes)),
        max_working_set_gb=float(loc_raw.get("max_working_set_gb", ld.max_working_set_gb)),
        min_free_gb=float(loc_raw.get("min_free_gb", ld.min_free_gb)),
        matte_backend=str(loc_raw.get("matte_backend", ld.matte_backend)),
        matte_repo=str(loc_raw.get("matte_repo", ld.matte_repo)),
        matte_file=str(loc_raw.get("matte_file", ld.matte_file)),
        matte_input_size=int(loc_raw.get("matte_input_size", ld.matte_input_size)),
        offline=bool(loc_raw.get("offline", ld.offline)),
        small_text_encoder=bool(loc_raw.get("small_text_encoder", ld.small_text_encoder)),
    )
    audio_raw = raw.get("audio", {}) or {}
    return Config(
        audio=AudioConfig(local_model=str(audio_raw.get("local_model", AudioConfig.local_model))),
        port=int(os.environ.get("SPRITEN_PORT", raw.get("port", Config.port))),
        data_dir=_path(raw.get("data_dir"), DEFAULT_DATA_DIR, p.resolve().parent),
        models_dir=_path(raw.get("models_dir"), DEFAULT_MODELS_DIR, p.resolve().parent),
        server=server,
        engines=engines,
        codex=codex,
        claude=claude,
        agy=agy,
        keys=keys,
        openai=openai,
        opencode=opencode,
        local=local,
        source=p.resolve(),
    )
