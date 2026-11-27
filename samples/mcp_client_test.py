"""End-to-end MCP check: spawn the MCP server over stdio, list tools, call a few, save the rendered image."""
import asyncio
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = sys.argv[1] if len(sys.argv) > 1 else "out/mcp"
os.makedirs(OUT, exist_ok=True)


async def main():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-m", "i4c.mcp_server"], cwd=ROOT, env=dict(os.environ))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", [t.name for t in tools.tools], flush=True)

            async def call(tool, /, **kw):
                t = time.time()
                res = await s.call_tool(tool, kw)
                ms = (time.time() - t) * 1000
                kinds = [c.type for c in res.content]
                text = next((c.text for c in res.content if c.type == "text"), "")
                err = getattr(res, "is_error", None) or getattr(res, "isError", None)
                print(f"  {tool:<14s} {ms:8.1f} ms  error={bool(err)} content={kinds}  {text[:200]}", flush=True)
                return res, text

            await call("list_scenes")
            _, t = await call("load_scene", dataset="cremi3d", name="A")
            _, t = await call("list_neurons", limit=3)
            ids = [n["id"] for n in json.loads(t)["neurons"]]
            await call("neuron_info", id=ids[0])
            await call("contacts", id=ids[0], top=3)
            await call("synapses", top=3)
            res, _ = await call("render", ids=ids, slices=True, synapses=False, accum=8)
            import base64

            for c in res.content:
                if c.type == "image":
                    with open(os.path.join(OUT, "mcp_render.png"), "wb") as f:
                        f.write(base64.b64decode(c.data))
                    print("  saved image", len(c.data), "b64 chars", flush=True)
            res, _ = await call("render_volume", ids=ids, slices=True, synapses=True)
            for c in res.content:
                if c.type == "image":
                    with open(os.path.join(OUT, "mcp_volume.jpg"), "wb") as f:
                        f.write(base64.b64decode(c.data))
            for i in range(5):
                await call("render_volume", view=["iso", "top", "front", "side", "iso2"][i])
            await call("skeleton", id=ids[0])                       # need shapes.npz in the scene cache (python -m i4c.shapes)
            await call("blobs", id=ids[0], top=2)
            for rep in ("skeleton", "blobs"):
                res, _ = await call("render_volume", ids=ids, slices=True, rep=rep)
                for c in res.content:
                    if c.type == "image":
                        with open(os.path.join(OUT, f"mcp_{rep}.jpg"), "wb") as f:
                            f.write(base64.b64decode(c.data))
            for i in range(3):
                await call("render", view=["iso", "top", "front"][i], accum=1)
    print("MCP OK", flush=True)


asyncio.run(main())
