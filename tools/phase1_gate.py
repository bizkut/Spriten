#!/usr/bin/env python3
"""Phase 1 acceptance gate, driven only through the MCP stdio server.

Requires the daemon (`uv run spriten serve`) to be running. Uses the real
codex-cli engine, so it takes a few minutes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

PALETTE = [
    "#1A1C2C", "#5D275D", "#B13E53", "#EF7D57", "#FFCD75", "#A7F070", "#38B764",
    "#257179", "#29366F", "#3B5DC9", "#41A6F6", "#73EFF7", "#F4F4F4", "#94B0C2",
    "#566C86", "#333C57",
]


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


async def run(args: argparse.Namespace) -> int:
    command = args.mcp_command or str(ROOT / ".venv" / "bin" / "spriten-mcp")
    env = {**os.environ, "SPRITEN_CONFIG": str(ROOT / "spriten.toml")}
    params = StdioServerParameters(command=command, args=[], env=env)
    check_numbers = False
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = sorted(t.name for t in (await session.list_tools()).tools)
            required = {
                "get_credits", "get_status", "list_engines", "get_usage", "list_projects",
                "get_project", "create_project", "generate_sprite", "get_generation",
                "list_sprites", "select_sprite_variant", "list_api_operations",
                "describe_api_operation", "call_api",
            }
            missing = required - set(tools)
            assert not missing, f"missing tools: {sorted(missing)}"
            print("tools ok:", ", ".join(tools))

            async def call(name: str, arguments: dict | None = None):
                res = await session.call_tool(name, arguments or {})
                return _text(res), res

            # 0. status
            status, _ = await call("get_credits")
            assert status["ok"] is True, status
            assert status["engines"]["codex-cli"]["ok"] is True, status
            print("status ok:", json.dumps(status["engines"]))

            # 1. invalid enum -> VALIDATION_FAILED
            bad, _ = await call("create_project", {"name": "Bad", "artStyle": "oil_painting"})
            assert bad["code"] == "VALIDATION_FAILED", bad
            assert bad["hint"]["details"]["field"] == "artStyle", bad
            print("invalid enum ok:", bad["code"])

            # 2. create project
            proj, _ = await call(
                "create_project",
                {
                    "name": "Phase1 Gate",
                    "description": "phase 1 MCP gate",
                    "artStyle": "pixel_art",
                    "resolution": "64x64",
                    "viewAngle": "side_scroll",
                    "pixelPerfect": "auto",
                    "palette": PALETTE,
                },
            )
            assert proj["id"].startswith("prj_"), proj
            pid = proj["id"]
            print("project ok:", pid, proj["engineId"])

            # 3. generate 3 variants with a requestId, verify idempotent replay
            req_id = str(uuid.uuid4())
            body = {
                "projectId": pid,
                "prompt": "wooden treasure chest with iron bands",
                "variantCount": 3,
                "requestId": req_id,
            }
            created, _ = await call("generate_sprite", body)
            assert created["status"] == "queued" and created["generationId"].startswith("gen_"), created
            gid = created["generationId"]
            replay, _ = await call("generate_sprite", body)
            assert replay["generationId"] == gid and replay.get("idempotentReplay") is True, replay
            print("generation ok:", gid, "(idempotent replay ok)")

            # 4. poll to completion
            deadline = time.time() + args.timeout
            last = None
            while True:
                res = await session.call_tool("get_generation", {"generationId": gid})
                gen = _text(res)
                cur = (gen["status"], gen.get("stage"))
                if cur != last:
                    print(f"  [{gen['status']}] {gen.get('stage')} progress={gen.get('progress')}", flush=True)
                    last = cur
                if gen["status"] in ("succeeded", "failed", "cancelled"):
                    break
                if time.time() > deadline:
                    raise AssertionError(f"timed out polling {gid}: {gen}")
                await asyncio.sleep(3)
            assert gen["status"] == "succeeded", gen
            assert gen["error"] is None, gen
            assert gen["spriteId"].startswith("spr_"), gen
            assert len(gen["variants"]) == 3, gen
            assert _has_image(res), "get_generation should include an inline contact sheet image"
            print("poll ok:", gen["spriteId"], "variants:", len(gen["variants"]), "inline image: yes")

            # 5. verify outputs: exact grid, palette, transparency, bottom-center anchor, raw retained
            pal_rgb = {tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)) for h in PALETTE}
            for var in gen["variants"]:
                p = Path(var["path"])
                assert p.is_file(), p
                assert Path(var["rawPath"]).is_file(), var["rawPath"]
                with Image.open(p) as im:
                    assert im.size == (64, 64), im.size
                    arr = np.array(im.convert("RGBA"))
                alphas = set(np.unique(arr[:, :, 3]).tolist())
                assert alphas <= {0, 255}, alphas
                assert 0 in alphas and 255 in alphas
                opaque = arr[:, :, 3] > 0
                colors = {tuple(int(v) for v in px) for px in arr[:, :, :3][opaque]}
                assert colors <= pal_rgb, f"colors outside palette: {colors - pal_rgb}"
                assert len(colors) > 1, "flat/empty sprite"
                ys, xs = np.nonzero(opaque)
                assert int(ys.max()) == 63, "sprite must touch bottom (bottom-center anchor)"
                center = (int(xs.min()) + int(xs.max()) + 1) // 2
                assert abs(center - 32) <= 1, f"horizontal center {center} not near 32"
                assert var["palette"] == PALETTE or set(var["palette"]) <= set(PALETTE)
            assert Path(gen["contactSheet"]["path"]).is_file()
            print("asset checks ok: 64x64, palette subset, alpha {0,255}, bottom-center anchor, raw retained")

            # 6. duplicate requestId after completion still returns the same generation
            again, _ = await call("generate_sprite", body)
            assert again["generationId"] == gid and again["idempotentReplay"] is True, again

            # 7. list + select variant 2
            sprites, _ = await call("list_sprites", {"projectId": pid})
            assert any(s["id"] == gen["spriteId"] for s in sprites["sprites"]), sprites
            sel, _ = await call("select_sprite_variant", {"spriteId": gen["spriteId"], "index": 2})
            assert sel["selectedVariantId"] == gen["variants"][1]["id"], sel
            assert [v["selected"] for v in sel["variants"]] == [False, True, False]
            print("select ok:", sel["selectedVariantId"])

            # 8. usage ledger
            usage, _ = await call("get_usage", {"since": "24h"})
            assert usage["byEngine"]["codex-cli"]["images"] >= 3, usage
            print("usage ok:", json.dumps(usage["byEngine"]))

            # 9. generic bridge
            ops, _ = await call("list_api_operations", {"search": "status"})
            assert any(o["operationId"] == "getStatus" for o in ops["operations"]), ops
            desc, _ = await call("describe_api_operation", {"operationId": "getStatus"})
            assert desc["method"] == "GET" and desc["path"] == "/v1/status", desc
            via, _ = await call("api_call" if False else "call_api", {"operationId": "listProjects"})
            assert any(p["id"] == pid for p in via["projects"]), via
            print("api bridge ok")

    summary = {
        "projectId": pid,
        "generationId": gid,
        "spriteId": gen["spriteId"],
        "variants": [v["path"] for v in gen["variants"]],
        "contactSheet": gen["contactSheet"],
    }
    print("PASS phase1 gate")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=420.0)
    parser.add_argument("--mcp-command", default=None)
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
