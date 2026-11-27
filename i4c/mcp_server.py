"""MCP server for connectomics agents. A thin wrapper: every tool forwards to the Isaac Sim render server
(python -m i4c.server) over HTTP, so this process needs only `mcp` and can run on any machine.

    I4C_URL=http://127.0.0.1:8765 python -m i4c.mcp_server            # stdio (for an MCP client to spawn)
    python -m i4c.mcp_server --http --port 8770                        # streamable HTTP

Written for mcp >= 2 (MCPServer); falls back to the v1 FastMCP import.
"""
from __future__ import annotations

import argparse
import json

try:
    from mcp.server.mcpserver import Image, MCPServer
except ImportError:                                                   # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.server.fastmcp import Image

from .client import Client

mcp = MCPServer(
    "isaac4connectome",
    instructions=(
        "3D connectomics environment rendered with NVIDIA Isaac Sim. Call list_scenes then load_scene first. "
        "Coordinates are micrometres in scene space (x, y, z = voxel axes). Neuron ids are segment ids from the "
        "dataset. Use contacts for physical adjacency (any dataset) and synapses for annotated synapses (CREMI3D). "
        "render_volume(mode='seg') is the fast view (about 10 ms): use it to explore and pass ids to isolate neurons. "
        "render is the detailed RTX view (meshes, EM slice planes, synapse markers; 0.2-0.6 s)."),
)
_c = Client()


def _j(x) -> str:
    return json.dumps(x, separators=(",", ":"))


@mcp.tool()
def list_scenes() -> str:
    """Cached scenes and the datasets that can be loaded (SNEMI3D and CREMI3D on-prem, MICrONS from the cloud)."""
    return _j(_c.call("list_scenes"))


@mcp.tool()
def load_scene(dataset: str, name: str, force: bool = False, max_neurons: int = 0) -> str:
    """Open a scene, ingesting it first if needed. dataset: snemi3d | cremi3d | microns.
    name: AC3/AC4/train (snemi3d), A/B/C (cremi3d), '<x>_<y>_<z>' mip-0 voxel centre (microns; append
    '_<sx>x<sy>x<sz>um' for a cutout size other than 8.192x8.192x5.12 um)."""
    return _j(_c.call("load_scene", dataset=dataset, name=name, force=force, max_neurons=max_neurons))


@mcp.tool()
def scene_info() -> str:
    """Shape, voxel size, physical size and counts for the open scene."""
    return _j(_c.call("scene_info"))


@mcp.tool()
def list_neurons(limit: int = 20, offset: int = 0, sort: str = "volume") -> str:
    """Neurons in the open scene, largest first (sort='volume') or by id (sort='id')."""
    return _j(_c.call("list_neurons", limit=limit, offset=offset, sort=sort))


@mcp.tool()
def neuron_info(id: int) -> str:
    """Volume, bounding box, centroid, mesh size, contact and synapse counts for one neuron."""
    return _j(_c.call("neuron_info", id=id))


@mcp.tool()
def contacts(id: int, top: int = 10) -> str:
    """Neurons physically touching this one, ranked by shared membrane area (um^2)."""
    return _j(_c.call("contacts", id=id, top=top))


@mcp.tool()
def synapses(id: int | None = None, top: int = 20) -> str:
    """Annotated synapses. With id: this neuron's partners with input/output counts. Without: strongest pairs."""
    return _j(_c.call("synapses", id=id, top=top))


@mcp.tool()
def build_shapes(const_nm: float = 300.0, beta: float = 2.0, force: bool = False, blob_const_nm: float = 100.0) -> str:
    """Compute and cache the medial skeleton and the Gaussian blobs of every neuron of the scene (minutes the first
    time). const_nm: skeleton pruning constant; blob_const_nm: that of the finer skeleton the blobs are cut along;
    beta: spacing of atoms and blobs along their skeleton in local radii."""
    return _j(_c.call("build_shapes", const_nm=const_nm, beta=beta, force=force, blob_const_nm=blob_const_nm))


@mcp.tool()
def skeleton(id: int) -> str:
    """Medial skeleton of a neuron: branch and end points, radius, lengths (relative only), and a point guaranteed
    to lie inside the neuron. Needs build_shapes."""
    return _j(_c.call("skeleton", id=id))


@mcp.tool()
def blobs(id: int, top: int = 5) -> str:
    """Gaussian-blob description of a neuron: number of blobs, needle / sheet / ball counts, the largest blobs with
    centre and semi-axes. Needs build_shapes."""
    return _j(_c.call("blobs", id=id, top=top))


@mcp.tool()
def segment_at(x_um: float, y_um: float, z_um: float) -> str:
    """Segment id at a point in scene coordinates (micrometres)."""
    return _j(_c.call("segment_at", x_um=x_um, y_um=y_um, z_um=z_um))


@mcp.tool()
def set_slice(axis: str, index: int) -> str:
    """Move the EM slice plane on axis x, y or z to a voxel index."""
    return _j(_c.call("set_slice", axis=axis, index=index))


@mcp.tool()
def render(ids: list[int] | None = None, view: str = "iso", direction: list[float] | None = None,
           slices: bool | None = None, synapses: bool | None = None, accum: int = 4):
    """Render the scene and return the image. ids: show only these neurons and frame them (omit for all).
    view: iso | iso2 | top | front | side | back, or direction=[x, y, z] from the target towards the camera.
    slices / synapses: show or hide EM slice planes / synapse markers. accum: frames averaged, 1 = fastest."""
    data, r = _c.call_image("render", ids=ids, view=view, direction=direction, slices=slices, synapses=synapses,
                            accum=accum, name="mcp")
    return [Image(data=data, format="png"), _j({k: r[k] for k in ("ms", "width", "height", "shown", "path")})]


@mcp.tool()
def render_volume(mode: str = "seg", ids: list[int] | None = None, view: str = "iso",
                  direction: list[float] | None = None, slices: bool = False, synapses: bool = False,
                  steps: int = 400, sigma: float | None = None, rep: str = "voxel"):
    """Fast view: direct volume rendering of the raw data (GPU ray marching), same camera conventions as render.
    rep 'voxel' (default) draws the voxels; 'skeleton', 'blobs' or 'skeleton+blobs' draw the neurons' medial
    skeleton (tubes) or Gaussian blobs (ellipsoids) instead, after build_shapes.
    mode 'seg': segments in their colours textured by EM; ids isolates and frames neurons. mode 'em': raw EM
    membranes (only readable on sparse data). slices: draw EM slice planes. synapses: draw synapse markers,
    limited to the selected neurons when ids is given. steps: samples along the scene diagonal."""
    data, r = _c.call_image("render_volume", mode=mode, ids=ids, view=view, direction=direction, slices=slices,
                            synapses=synapses, steps=steps, sigma=sigma, name="mcp_vol", save=False, rep=rep)
    return [Image(data=data, format="png" if r.get("format") == "png" else "jpeg"),
            _j({k: r[k] for k in ("ms", "render_ms", "encode_ms", "width", "height", "mode", "markers")})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    if a.http:
        mcp.run(transport="streamable-http", host=a.host, port=a.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
