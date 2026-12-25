#!/usr/bin/env python3
"""Phase 4 acceptance gate: local MLX path, offline/localOnly, bench, fallback, audit.

Flow (spawns temporary daemons on dedicated ports + MCP stdio clients):
1. Create a project pinned to `codex-cli` (daemon 0; both engines configured).
2. Offline daemon 1 (engines.image=["local-mlx"], offline env + blackhole proxy):
   - list_models (health ok, cached q4 + LoRA + BiRefNet matte, offline)
   - bench 768²: warm <= 60 s, peak working set <= 18 GB
   - localOnly project pinned local-mlx: Phase 1 MCP demo (3 chest variants,
     palette/alpha/anchor/raw, idempotent requestId, invalid enum, select, usage,
     get_sprite matteMethod=birefnet, audit remoteEngineCalls == 0)
3. Offline daemon 2 with codex-cli disabled (engines.image=["local-mlx"]):
   - generate on the project pinned to codex-cli -> router falls back to local-mlx
   - audit shows router_fallback requested=codex-cli used=local-mlx, zero remote calls.

Writes var/phase4-gate.json. Requires models cached under models/ (pull_model).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

PALETTE = [
    "#1A1C2C", "#5D275D", "#B13E53", "#EF7D57", "#FFCD75", "#A7F070", "#38B764",
    "#257179", "#29366F", "#3B5DC9", "#41A6F6", "#73EFF7", "#F4F4F4", "#94B0C2",
    "#566C86", "#333C57",
]
PAL_RGB = {tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)) for h in PALETTE}
MODELS_DIR = ROOT / "models"


def _text(res):
    texts = [c.text for c in res.content if getattr(c, "type", None) == "text"]
    if not texts:
        return None
    try:
        return json.loads(texts[-1])
    except ValueError:
        return {"raw": texts[-1]}


def _has_image(res) -> bool:
    return any(getattr(c, "type", None) == "image" for c in res.content)


def _write_config(
    path: Path,
    *,
    port: int,
    data_dir: Path,
    image: list[str],
    fallback: list[str],
    offline: bool,
    width: int = 512,
    height: int = 512,
) -> None:
    path.write_text(
        f"""port = {port}
data_dir = "{data_dir}"
models_dir = "{MODELS_DIR}"

[server]
host = "127.0.0.1"
max_active_jobs = 5

[engines]
image = {json.dumps(image)}
fallback = {json.dumps(fallback)}
allow_metered = false
remote_engines = ["codex-cli", "claude-api", "claude-cli", "fm"]

[local]
enabled = true
model = "q4"
model_repo_q8 = "mflux-community/z-image-turbo-mflux-q8"
model_repo_q4 = "mflux-community/z-image-turbo-mflux-q4"
lora_repo = "tarn59/pixel_art_style_lora_z_image_turbo"
lora_file = "pixel_art_style_z_image_turbo.safetensors"
lora_scale = 0.8
bake_lora = true
steps = 8
width = {width}
height = {height}
idle_unload_minutes = 10
max_working_set_gb = 18.0
min_free_gb = 1.5
matte_backend = "auto"
matte_repo = "onnx-community/BiRefNet_lite-ONNX"
matte_file = "onnx/model.onnx"
matte_input_size = 1024
offline = {"true" if offline else "false"}

[codex]
binary = "codex"
model = "gpt-6.1-terra"
structure_model = "gpt-6.1-sol"
timeout_s = 300
max_concurrency = 2
sandbox = "workspace-write"
daybreak = false
""",
        encoding="utf-8",
    )


def _offline_env(cfg_path: Path, port: int) -> dict[str, str]:
    return {
        **os.environ,
        "SPRITEN_CONFIG": str(cfg_path),
        "SPRITEN_PORT": str(port),
        "SPRITEN_OFFLINE": "1",
        "HF_HOME": str(MODELS_DIR / "hf"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        # Blackhole proxy: any accidental outbound HTTP fails fast; localhost bypassed.
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "ALL_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "127.0.0.1,localhost",
    }


class Daemon:
    def __init__(self, cfg_path: Path, port: int, log_path: Path, env: dict[str, str]):
        self.cfg_path = cfg_path
        self.port = port
        self.log_path = log_path
        self.env = env
        self.proc: subprocess.Popen | None = None
        self._log = None

    def start(self) -> None:
        self._log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            [str(ROOT / ".venv" / "bin" / "spriten"), "serve"],
            cwd=str(ROOT),
            env=self.env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 40
        last = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"daemon exited early ({self.proc.returncode}): {self._tail()}")
            try:
                r = httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=1.0)
                if r.status_code == 200:
                    return
            except Exception as exc:
                last = exc
            time.sleep(0.2)
        raise RuntimeError(f"daemon did not become healthy on :{self.port}: {last}; log: {self._tail()}")

    def _tail(self, n: int = 2000) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-n:]
        except Exception:
            return ""

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self._log is not None:
            self._log.close()
            self._log = None


class AsyncMCP:
    def __init__(self, cfg_path: Path, port: int):
        self.cfg_path = cfg_path
        self.port = port
        self._stack = None
        self.session: ClientSession | None = None

    async def __aenter__(self):
        from contextlib import AsyncExitStack

        self._stack = AsyncExitStack()
        command = str(ROOT / ".venv" / "bin" / "spriten-mcp")
        env = {**os.environ, "SPRITEN_CONFIG": str(self.cfg_path), "SPRITEN_PORT": str(self.port)}
        params = StdioServerParameters(command=command, args=[], env=env)
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        return self.session

    async def __aexit__(self, *exc):
        if self._stack is not None:
            await self._stack.aclose()
        return False


def _verify_variant(path: Path) -> dict:
    with Image.open(path) as im:
        assert im.size == (64, 64), (path, im.size)
        arr = np.asarray(im.convert("RGBA"))
    alphas = set(np.unique(arr[:, :, 3]).tolist())
    assert alphas <= {0, 255} and 0 in alphas, (path, alphas)
    opaque = arr[:, :, 3] > 0
    assert opaque.any()
    colors = {tuple(int(v) for v in px) for px in arr[:, :, :3][opaque]}
    assert colors <= PAL_RGB, colors - PAL_RGB
    ys, xs = np.nonzero(opaque)
    assert int(ys.max()) == 63, (path, "not bottom anchored")
    center = (int(xs.min()) + int(xs.max()) + 1) // 2
    assert abs(center - 32) <= 1, (path, center)
    return {"colors": len(colors), "opaquePixels": int(opaque.sum())}


async def run(args: argparse.Namespace) -> int:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    gate_root = ROOT / "var" / "phase4-gate" / stamp
    data_dir = gate_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"gate": "phase4", "startedAt": stamp, "dataDir": str(data_dir), "modelsDir": str(MODELS_DIR)}

    cfg0 = gate_root / "daemon0.toml"
    cfg1 = gate_root / "daemon1-offline.toml"
    cfg2 = gate_root / "daemon2-fallback.toml"
    _write_config(cfg0, port=8791, data_dir=data_dir, image=["codex-cli", "local-mlx"], fallback=["codex-cli", "local-mlx"], offline=False)
    _write_config(cfg1, port=8792, data_dir=data_dir, image=["local-mlx"], fallback=["local-mlx"], offline=True, width=512, height=512)
    _write_config(cfg2, port=8793, data_dir=data_dir, image=["local-mlx"], fallback=["codex-cli", "local-mlx"], offline=True, width=512, height=512)

    # ---- daemon 0: create a project pinned to codex-cli ----------------
    d0 = Daemon(cfg0, 8791, gate_root / "daemon0.log", {**os.environ, "SPRITEN_CONFIG": str(cfg0), "SPRITEN_PORT": "8791", "HF_HOME": str(MODELS_DIR / "hf")})
    d0.start()
    try:
        async with AsyncMCP(cfg0, 8791) as session:
            async def call(name, arguments=None):
                res = await session.call_tool(name, arguments or {})
                return _text(res), res

            pinned, _ = await call(
                "create_project",
                {
                    "name": "Phase4 Fallback Pinned",
                    "artStyle": "pixel_art",
                    "resolution": "64x64",
                    "viewAngle": "side_scroll",
                    "palette": PALETTE,
                    "engine": "codex-cli",
                    "localOnly": False,
                    "seed": 43,
                },
            )
            assert pinned["engineId"] == "codex-cli", pinned
            pinned_id = pinned["id"]
            print("daemon0: pinned project", pinned_id, "engine=codex-cli", flush=True)
    finally:
        d0.stop()

    # ---- daemon 1: offline localOnly path + bench + Phase 1 demo ------
    env1 = _offline_env(cfg1, 8792)
    d1 = Daemon(cfg1, 8792, gate_root / "daemon1.log", env1)
    d1.start()
    try:
        async with AsyncMCP(cfg1, 8792) as session:
            async def call(name, arguments=None):
                res = await session.call_tool(name, arguments or {})
                return _text(res), res

            tools = sorted(t.name for t in (await session.list_tools()).tools)
            required = {"list_models", "pull_model", "bench", "get_audit_log", "create_project", "generate_sprite",
                        "get_generation", "get_sprite", "select_sprite_variant", "get_usage", "get_status", "list_engines"}
            missing = required - set(tools)
            assert not missing, f"missing tools: {sorted(missing)}"
            print(f"tools ok ({len(tools)}): phase4 tools present", flush=True)

            models, _ = await call("list_models")
            h = models["health"]
            assert h["ok"] is True and h["offline"] is True and h["networkUsed"] is False
            assert h["modelCached"] is True and h["loraCached"] is True and h["quant"] == "q4"
            assert models["offline"] is True and models["matte"]["available"]["birefnet"] is True
            assert models["matte"]["backend"] == "birefnet"
            print("list_models: offline local-mlx q4 + LoRA + BiRefNet cached, health ok", flush=True)

            # ---- local bench: warm 768² <= 60 s and peak <= 18 GB -------
            # Run first in a clean process state (fresh model load + 512 warmup + 768 warm).
            t0 = time.time()
            bench, _ = await call("bench", {"size": 768})
            bench_wall = round(time.time() - t0, 1)
            assert bench.get("pass") is True, bench
            assert bench["warmUnder60"] is True and bench["warmSeconds"] <= 60.0, bench
            assert bench["memoryOk"] is True and bench["peakWorkingSetGb"] <= 18.0, bench
            assert bench["offline"] is True and bench["networkUsed"] is False
            print(
                f"bench: q4 {bench['size']}² steps={bench['steps']} warm={bench['warmSeconds']}s (<=60) "
                f"peak={bench['peakWorkingSetGb']}GB (<=18) load={bench['loadSeconds']}s wall={bench_wall}s",
                flush=True,
            )

            # ---- localOnly project + Phase 1 MCP demo ------------------
            proj, _ = await call(
                "create_project",
                {
                    "name": "Phase4 Gate Local",
                    "description": "phase 4 localOnly MCP demo",
                    "artStyle": "pixel_art",
                    "resolution": "64x64",
                    "viewAngle": "side_scroll",
                    "pixelPerfect": "auto",
                    "palette": PALETTE,
                    "engine": "local-mlx",
                    "localOnly": True,
                    "seed": 42,
                },
            )
            pid = proj["id"]
            assert proj["engineId"] == "local-mlx" and proj["localOnly"] is True, proj
            print("project:", pid, "engine=local-mlx localOnly=true", flush=True)

            bad, _ = await call("generate_sprite", {"projectId": pid, "prompt": "chest", "resolution": "99x99"})
            assert bad.get("code") == "VALIDATION_FAILED", bad

            req_id = str(uuid.uuid4())
            gbody = {
                "projectId": pid,
                "prompt": "a closed wooden treasure chest with iron bands, side view",
                "variantCount": 3,
                "seed": 42,
                "requestId": req_id,
            }
            created, _ = await call("generate_sprite", gbody)
            assert created["status"] == "queued", created
            replay, _ = await call("generate_sprite", gbody)
            assert replay.get("idempotentReplay") is True and replay["generationId"] == created["generationId"], replay
            gid = created["generationId"]

            deadline = time.time() + args.sprite_timeout
            gen = None
            while time.time() < deadline:
                gen, gres = await call("get_generation", {"generationId": gid})
                if gen.get("status") in ("succeeded", "failed"):
                    break
                await asyncio.sleep(2.0)
            assert gen and gen["status"] == "succeeded", gen
            assert gen["engine"] == "local-mlx" and _has_image(gres)
            variants = gen["variants"]
            assert len(variants) == 3, variants
            variant_checks = []
            for v in variants:
                assert v["engine"] == "local-mlx", v
                assert v["width"] == 64 and v["height"] == 64
                assert Path(v["rawPath"]).is_file()
                variant_checks.append(_verify_variant(Path(v["path"])))
            sprite_id = gen["spriteId"]

            spr, _ = await call("get_sprite", {"spriteId": sprite_id})
            matte_methods = [v.get("matteMethod") for v in spr["variants"]]
            assert all(m == "birefnet" for m in matte_methods), matte_methods
            selected, _ = await call("select_sprite_variant", {"spriteId": sprite_id, "index": 2})
            assert selected["selectedVariantId"] == variants[1]["id"], selected
            usage, _ = await call("get_usage", {"since": "1h"})
            assert usage["byEngine"].get("local-mlx", {}).get("runs", 0) >= 3, usage
            assert usage["byEngine"].get("local-mlx", {}).get("meteredRuns", 1) == 0
            status, _ = await call("get_status")
            assert status["offline"] is True
            assert status["engines"]["local-mlx"]["ok"] is True
            assert status["engines"]["local-mlx"]["remote"] is False
            engs, _ = await call("list_engines")
            assert [e["name"] for e in engs["engines"]] == ["local-mlx"], engs

            audit, _ = await call("get_audit_log", {"projectId": pid})
            a_sum = audit["summary"]
            assert audit["offline"] is True
            assert a_sum["remoteEngineCalls"] == 0, a_sum
            assert a_sum["localEngineCalls"] >= 3, a_sum
            assert set(a_sum["byEngine"].keys()) == {"local-mlx"}, a_sum
            assert all(
                e["engine"] == "local-mlx" and e["detail"].get("remote") is False and e["detail"].get("networkUsed") is False
                for e in audit["events"] if e["kind"] == "engine_call"
            )
            global_audit, _ = await call("get_audit_log", {"limit": 1000})
            assert global_audit["summary"]["remoteEngineCalls"] == 0, global_audit["summary"]
            print(
                "localOnly demo: 3 variants 64x64 palette/alpha/anchor/raw ok, matte=birefnet, "
                "audit remoteEngineCalls=0 localEngineCalls=" + str(a_sum["localEngineCalls"]),
                flush=True,
            )

            result.update(
                {
                    "offline": {
                        "daemonEnv": ["SPRITEN_OFFLINE=1", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
                                      "HTTP(S)_PROXY=127.0.0.1:9 (blackhole)", "NO_PROXY=127.0.0.1,localhost"],
                        "configuredEngines": ["local-mlx"],
                        "auditRemoteEngineCalls": global_audit["summary"]["remoteEngineCalls"],
                        "auditLocalEngineCalls": a_sum["localEngineCalls"],
                    },
                    "models": {
                        "quant": h["quant"], "modelCached": h["modelCached"], "loraCached": h["loraCached"],
                        "loraScale": h["loraScale"], "steps": h["steps"], "mflux": h["mflux"],
                        "matteBackend": models["matte"]["backend"], "matteModel": models["matte"]["model"]["path"],
                    },
                    "bench": {
                        "quant": bench["quant"], "size": bench["size"], "steps": bench["steps"],
                        "loadSeconds": bench["loadSeconds"], "warmupSeconds": bench["warmupSeconds"],
                        "warmSeconds": bench["warmSeconds"], "warmUnder60": bench["warmUnder60"],
                        "peakWorkingSetGb": bench["peakWorkingSetGb"], "memoryOk": bench["memoryOk"],
                        "pass": bench["pass"], "wallSeconds": bench_wall,
                        "images": bench.get("images"),
                    },
                    "localOnlyDemo": {
                        "projectId": pid, "spriteId": sprite_id, "generationId": gid,
                        "variants": [v["path"] for v in variants],
                        "variantChecks": variant_checks,
                        "matteMethods": matte_methods,
                        "selectedVariantId": selected["selectedVariantId"],
                        "idempotentReplay": True,
                        "invalidEnum": bad.get("code"),
                        "usageByEngine": usage["byEngine"],
                        "audit": a_sum,
                    },
                }
            )
    finally:
        d1.stop()

    # ---- daemon 2: codex-cli disabled -> pinned project falls back -----
    env2 = _offline_env(cfg2, 8793)
    d2 = Daemon(cfg2, 8793, gate_root / "daemon2.log", env2)
    d2.start()
    try:
        async with AsyncMCP(cfg2, 8793) as session:
            async def call(name, arguments=None):
                res = await session.call_tool(name, arguments or {})
                return _text(res), res

            engs, _ = await call("list_engines")
            assert [e["name"] for e in engs["engines"]] == ["local-mlx"], engs
            created, _ = await call(
                "generate_sprite",
                {
                    "projectId": pinned_id,
                    "prompt": "a round red health potion bottle, side view, game item",
                    "variantCount": 1,
                    "seed": 43,
                },
            )
            assert created["status"] == "queued", created
            gid2 = created["generationId"]
            deadline = time.time() + args.sprite_timeout
            gen2 = None
            while time.time() < deadline:
                gen2, gres2 = await call("get_generation", {"generationId": gid2})
                if gen2.get("status") in ("succeeded", "failed"):
                    break
                await asyncio.sleep(2.0)
            assert gen2 and gen2["status"] == "succeeded", gen2
            assert gen2["engine"] == "local-mlx", gen2
            assert gen2["variants"][0]["engine"] == "local-mlx"
            _verify_variant(Path(gen2["variants"][0]["path"]))
            audit2, _ = await call("get_audit_log", {"projectId": pinned_id})
            s2 = audit2["summary"]
            assert s2["routerFallbacks"] == 1 and s2["remoteEngineCalls"] == 0 and s2["localEngineCalls"] == 1, s2
            fb = [e for e in audit2["events"] if e["kind"] == "router_fallback"]
            assert fb and fb[0]["detail"]["requested"] == "codex-cli" and fb[0]["detail"]["used"] == "local-mlx", fb
            assert audit2["offline"] is True
            print(
                "fallback: codex-cli disabled -> project pinned codex-cli generated with local-mlx; "
                "audit routerFallback requested=codex-cli used=local-mlx, remoteEngineCalls=0",
                flush=True,
            )
            result["fallback"] = {
                "projectId": pinned_id,
                "generationId": gid2,
                "engineUsed": gen2["engine"],
                "variant": gen2["variants"][0]["path"],
                "audit": s2,
                "routerFallback": fb[0]["detail"],
                "configuredEngines": ["local-mlx"],
            }
    finally:
        d2.stop()

    out_path = ROOT / "var" / "phase4-gate.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("PASS phase4 gate")
    print(json.dumps({
        "result": str(out_path),
        "benchWarmSeconds": result["bench"]["warmSeconds"],
        "benchPeakGb": result["bench"]["peakWorkingSetGb"],
        "localOnlyProject": result["localOnlyDemo"]["projectId"],
        "fallbackProject": result["fallback"]["projectId"],
        "remoteEngineCalls": result["offline"]["auditRemoteEngineCalls"],
    }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sprite-timeout", type=float, default=600.0)
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
