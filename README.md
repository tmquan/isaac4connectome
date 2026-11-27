# isaac4connectome

A fast rendering and analytics environment for 3D connectomics agents, built on NVIDIA Isaac Sim.
Segmented EM volumes become USD scenes (one mesh per neuron, EM slice planes, synapse markers); an Isaac Sim
process renders them with RTX and answers queries; an MCP server exposes it all as agent tools.

```
EM + segmentation ──ingest──▶ scene cache ──▶ Isaac Sim render server ──HTTP──▶ MCP server ──▶ agent
(HDF5 / cloud)      zmesh       USD + tables     (GPU host, i4c.server)          (i4c.mcp_server)
```

## Samples

| Dataset | Where | Load with |
|---|---|---|
| SNEMI3D (Kasthuri, 30×6×6 nm) | on-prem HDF5 | `load_scene("snemi3d", "AC4")` |
| CREMI3D (Drosophila, 40×4×4 nm, synapse annotations) | on-prem HDF5 | `load_scene("cremi3d", "A")` |
| MICrONS minnie65 (v1300) | public cloud bucket, streamed | `load_scene("microns", "105000_80000_16500")` |

A MICrONS name is the cutout centre in mip-0 voxels; append the size in micrometres for another cutout,
e.g. `105000_80000_16500_16x16x10um` (default 8.192 × 8.192 × 5.12 µm).

## Layout

- `i4c/datasets.py` loaders · `i4c/ingest.py` meshing, USD, contact and synapse tables
- `i4c/sim.py` Isaac Sim session (camera, visibility, slices, fast capture) · `i4c/env.py` command set
- `i4c/server.py` render server (HTTP, localhost) · `i4c/client.py` · `i4c/mcp_server.py` MCP tools
- `jobs/` scripts run on a server · `scripts/remote.sh` runs a job from the Mac and pulls logs/images back
- `samples/` agent demo, MCP client test, benchmarks (`bench_fast.py`: per-call time of the fast view by transport
  and pacing; `bench_encode.py`: image encoders; `bench_scene.py`: load and view times of one scene;
  `slice_check.py`: slice planes from both sides and after `set_slice`)
- `i4c/viewer.html` browser viewer served by the render server at `/` · `samples/viewer_check.py` the calls the
  page makes, without a browser · `samples/local_data_check.py` the data the page keeps locally (`GET /data`) ·
  `samples/viewer_local_check.py` the page in headless Chromium (Playwright): local drawing, mouse, cache · `smoke/probe_livestream.py` does Kit's WebRTC livestream start (it does not)
- `smoke/probe_volume_real*.py` native RTX volume experiments on real data (`...real8.py` is the one that works)
- `i4c/shapes.py` medial skeletons and Gaussian blobs of every neuron of a scene → `shapes.npz` in the scene cache
  (`python -m i4c.shapes <scene dir>`, CPU only) · `samples/shapes_check.py` exactness against the voxels ·
  `samples/shapes_geometry_check.py` tessellation · `samples/shapes_decode_check.py` voxels back from blobs
- `docs/representations.md` definitions of the four representations of a segmentation (voxel, mesh, medial,
  Gaussian blob), the maps between them and what was measured · `samples/registration_check.py` mesh-to-voxel
  registration test · `samples/silhouette_check.py` overlap of a mesh render and a volume render of one view ·
  `smoke/representations_pilot.py` pilot of the medial and Gaussian representations (CPU only)

## Run

On the GPU host (conda env `i4c`, Python 3.12, Isaac Sim 6.2.0; created by `jobs/00_make_env.sh isaac`):

```bash
bash scripts/remote.sh render jobs/10_serve.sh 1280x720 cremi3d:A     # from the Mac: start the render server
bash scripts/mcp_local.sh                                               # Mac: SSH tunnel + MCP server (stdio)
```

### Browser viewer

The render server also serves a small viewer page at `/` (`i4c/viewer.html`, no dependencies). From the Mac:

```bash
bash scripts/remote.sh render jobs/10_serve.sh 1280x720 cremi3d:A     # start the render server (tmux session i4c)
ssh -N -L 18765:127.0.0.1:8765 pmgb300ws-0236                          # keep this tunnel open
open http://127.0.0.1:18765/                                           # stop later: ssh pmgb300ws-0236 tmux kill-session -t i4c
```

The server listens on port 8765 of the GPU host. On the Mac that port belongs to Claude Science, so the tunnel
ends on local port 18765 (any free port works: the page only uses relative addresses). `scripts/mcp_local.sh`
uses the same local port; set `I4C_PORT` for another one.

The page has a dark and a light theme: the button at the top of the sidebar switches, the choice is remembered in
the browser, the first visit follows the system setting, and `?theme=light` or `?theme=dark` in the address forces
one. Drag orbits, the wheel zooms, the list selects neurons, the sliders move the EM slice planes, a click on an
id shows its size and contact partners.

"View" chooses what is drawn: **mesh (RTX)** (the default), the neurons' voxels, the raw EM volume, their medial
skeleton (tubes with the inscribed radius, or thin lines) or their Gaussian blobs (ellipsoids); the last two need
the scene's `shapes.npz`, and the page offers a Build button when it is missing.

**Local preview (on by default).** A frame is 60–230 kB as JPEG, so over a slow link a view streamed frame by
frame stutters however fast the server is (the link from the Mac was measured at about 0.6 MB/s on 2026-11-27:
16 MB in 27.0 s through the Claude Science sandbox's copy channel, not through the browser's tunnel). The page
therefore draws the moving view itself with WebGL 2:

- on a new selection it downloads, once, what it needs (`GET /data`, gzip): meshes simplified by vertex clustering
  to about 150,000 triangles for the selection, or the skeleton / the blobs in parametric form (a blob is 13
  numbers), and one JPEG per EM slice plane. The address carries the scene version and the reply is marked
  cacheable for a week, so the browser's own cache keeps it: a reload asks the server for nothing;
- while the view moves (drag, wheel, auto-rotate) no request is made at all;
- 0.35 s after the view comes to rest the server sends one full-quality frame of exactly that view, which replaces
  the local drawing: an RTX render in the mesh mode, the fast view in the others ("server frame when still").

Without WebGL 2, with "local preview" off, or in the EM volume mode (no local version) every frame comes from the
server as before, but at half size and JPEG quality 70 while the view moves (`scale` in `render` and
`render_volume`), then one full frame at rest. Synapse markers appear only in the server's frame.

Checked on the render host with headless Chromium through Playwright (`jobs/28_local_view.sh`; GPU at 0 %; the
browser and the server on the same machine, so no link is involved; logs
`logs/pmgb300ws-0236.28_local_view.log` for CREMI3D A, `..._snemi3d.log`, `..._microns.log`):

| | CREMI3D A | SNEMI3D AC4 | MICrONS cutout |
|---|---|---|---|
| Local drawing against the server's frame of the same view, silhouette IoU (5 largest neurons): mesh / voxels / blobs / skeleton / thin skeleton | 0.976 / 0.977 / 0.987 / 0.963 / 0.938 | 0.988 / 0.987 / 0.992 / 0.989 / 0.911 | 0.976 / 0.968 / 0.988 / 0.973 / 0.938 |
| Download for the 5 largest neurons: meshes / blobs / skeleton | 1.44 / 0.35 / 0.07 MB | 1.08 / 0.05 / 0.01 MB | 1.38 MB / 291 kB / 82 kB |
| Download for all neurons: meshes / blobs / skeleton | 1.68 / 1.75 / 0.42 MB | 1.52 / 0.71 / 0.34 MB | 2.33 / 2.25 / 0.92 MB |
| One EM section (z plane) | 104 kB | 259 kB | 60 kB |
| Real mouse drag: frames drawn locally, server frames requested meanwhile | 60, 0 | 60, 0 | 60, 0 |
| Server frame after releasing the mouse (RTX) | 0.30 s | 0.30 s | 0.29 s |
| Reload: data replies from the server | 0 | 0 | 0 |
| Local preview off: frame while moving / at rest, mesh mode | 16 / 84 kB | 13 / 67 kB | 11 / 61 kB |

At 0.6 MB/s these downloads take about 2–4 s for meshes and under 1 s for the skeleton or the blobs of a few
neurons (computed from the sizes, not timed over the link). The frame rate of the local drawing depends on the
viewing computer and was not measured on the Mac. In the test browser, which draws WebGL on the CPU, the 60 mouse
events of the drag gave 60 frames in 5–6 s; the same page drawing through the host's GPU held Chromium's cap of 60
frames per second for every case tried, up to 4.8 million triangles (all blobs of SNEMI3D AC4). The simplified meshes are a
stand-in for the moving view only: facets are visible and details below the cluster size are merged.

Earlier checks of the frame-by-frame path (headless Firefox, `jobs/23_viewer.sh`, GPU shared and at 100 %
utilisation): from the job log (`samples/viewer_check.py`, the page's calls made from Python) fast view 5.1 ms per
call (median of 120), RTX render 290 and 343 ms (two calls). From the status line in the two screenshots
(`out/pmgb300ws-0236/viewer/viewer_rotate.png`, `viewer_idle.png`; not in the log): in auto-rotate mode a peak
of 61 frames arrived in one second, and the RTX render took 144 and 164 ms in the server. A second run for the theme screenshots (`logs/pmgb300ws-0236.23_viewer_themes.log`,
GPU at 0 % and 4 MiB when the job started, not monitored after that): fast view 3.1 ms median, RTX render 145 and
258 ms. Not checked: the page on the Mac through the SSH tunnel (the page reports what it measures there to
`out/server/client_stats.txt` on the host every 5 s: local frames per second, round trip and size of the last
server frame).

Isaac Sim's own WebRTC livestream does not work on this host: the kernel uses 64 KB pages and the bundled
`libNvStreamServer.so` has a segment aligned to 4 KB, so the `omni.kit.livestream.webrtc` plugin cannot be loaded
(`smoke/probe_livestream.py`).

MCP tools: `list_scenes`, `load_scene`, `scene_info`, `list_neurons`, `neuron_info`, `contacts`, `synapses`,
`build_shapes`, `skeleton`, `blobs`,
`segment_at`, `set_slice`, `render` (RTX meshes, EM slices, synapse markers), `render_volume` (Warp GPU ray marching).

Two renderers share one camera convention: `render_volume(mode="seg")` is the fast view (3–5 ms per call), `render`
is the detailed one (70–210 ms single frame, 0.15–0.6 s with 8 frames averaged, depending on GPU load). Both draw
the EM slice planes and the synapse markers; markers are limited to the selected neurons when `ids` is given.

From Python, `i4c.client.Client` keeps one connection open. `call(cmd, **args)` returns the JSON result (the image
is written on the server and its path returned); `call_image(cmd, **args)` returns `(bytes, result)` in one
request, and with `save=False` nothing is written to disk. Image formats (`fmt`):

| `fmt` | What comes back | Use |
|---|---|---|
| `jpg` (default for `render_volume`) | JPEG, quality 90, encoded on the CPU (2.1–2.3 ms) | the general case |
| `png` (default for `render`) | PNG (15–50 ms to encode) | lossless stills |
| `raw` | RGB bytes, no encoding | a client on the same machine: 1.4–2.2 ms per call when JPEG took 2.9–3.5 (GPU lightly loaded), 2.2–2.7 ms when JPEG took 3.7–4.9 (GPU shared) |
| `nvjpg` | JPEG encoded on the GPU | not recommended on this host: median 1.3–2.2 ms per call but 8–15 ms at the 95th percentile (three of four runs) on the lightly loaded GPU, 8–12 ms median when the GPU was shared (three of four runs; 2.8 ms in the fourth); the first call takes 2 s (imports torch); on an idle GPU it is the fastest: 0.8–1.4 ms median, 95th percentile at most 1.8 ms (job 17 in `logs/pmgb300ws-0236.27_after_reboot.log`) |

The server draws an idle RTX frame only after `--idle-s` seconds without a command (default 2). Do not lower it:
with a frame every 0.05 s, as before, a fast view that arrived after a pause waited for that frame (30–40 ms
median per call on the shared GPU, against 4–5 ms with the long interval).

## Measured on the GB300 host (aarch64), 1280×720

The GPU is shared and its load changed from run to run (another user's job at 100 % holding 111–231 GB, or
18–20 % holding 12–26 GB), so the table gives the range over the runs. The idle-GPU run is in its own section below. The
MICrONS columns were measured only with the other job at 100 %.

| | SNEMI3D AC4 | CREMI3D A | MICrONS 8.2 × 8.2 × 5.1 µm | MICrONS 16 × 16 × 10 µm |
|---|---|---|---|---|
| Neurons / triangles | 400 / 4.4 M | 585 / 8.7 M | 879 / 8.1 M | 4,515 / 53.2 M |
| Ingest | 6.3–6.8 s | 16.8–17.6 s | 26 s incl. download | 187 s incl. download (meshing 157 s) |
| Open cached scene | 1.1–2.3 s | 0.9–1.9 s | 2.4 s | 4.0–5.1 s |
| RTX mesh view, all neurons, single frame | 83–191 ms | 93–211 ms | 265 ms | 428–437 ms |
| RTX mesh view, 5 largest neurons, single frame | – | – | 146 ms | 160–161 ms |
| RTX mesh view, 8 frames averaged | 160–575 ms | 140–610 ms | 700 ms | 1.17–1.18 s |
| Fast volume view per call (JPEG) | 2.8–4.5 ms | 2.8–4.5 ms | 4.5 ms | 4.4–4.5 ms |
| Fast volume view through an MCP client | – | 3.8–8.7 ms | – | – |
| Queries (info, contacts, synapses, point lookup) | 0.4–1.1 ms | 0.4–0.9 ms | 0.9–1.9 ms | 4.7–10.3 ms |

Before the changes of 2026-11-26 the fast view took 7.1 ms (SNEMI3D) and 7.8 ms (CREMI3D) per call, and 8.7 ms in
the transport benchmark that now gives 4.5 ms (same GPU load). Per-run numbers with the GPU state of each run:
`out/pmgb300ws-0236/overhead/job13_runs.csv` and `fast_view_timings.csv`; logs `logs/pmgb300ws-0236.13_*.log`,
`14_*.log`, `16_big_scene.log`.

Frame time is 47 ms at 1280×720 and 27 ms at 640×360 with the other job at 100 %; a new view needs 4 frames to
reach the capture.

### Larger scenes and mesh detail

On the 16 × 16 × 10 µm MICrONS cutout (`jobs/16_big_scene.sh`, `jobs/18_mesh_detail.sh`):

| Meshes | Triangles | Meshing | USD file | RTX frame, all neurons | RTX frame, 5 neurons |
|---|---|---|---|---|---|
| as ingested by default (`down_xy` 1, `reduction` 4) | 53.2 M | 157 s | 624 MB | 428–437 ms | 160–161 ms |
| `down_xy` 2, `reduction` 4 | 19.3 M | 47 s | 223 MB | 412 ms | 156 ms |
| `down_xy` 2, `reduction` 16 | 5.4 M | 57 s | 61 MB | 425 ms | 153 ms |

- Coarser meshes cut ingest time and disk space, not the RTX frame time: ten times fewer triangles render in the
  same time. The three versions look the same in a 1280×720 overview (`out/pmgb300ws-0236/detail/`).
- What does scale is the number of neurons on screen: 146–161 ms for five, 265 ms for 879, about 430 ms for 4,515.
  So for big scenes, show fewer neurons with the meshes and use the fast volume view (4.5 ms at any size
  measured) for the overview.
- `load_scene(..., down_xy=2)` asks for the coarser meshes at ingest. The automatic choice (`down_xy` 2 only when
  z is at least four times coarser than x/y) was left as it is.

## Platform notes (Isaac Sim 6.2.0 on aarch64)

- DLSS ray reconstruction cannot initialise; the DL denoiser is disabled at startup (`i4c/sim.py: KIT_FLAGS`).
  Real-time frames are therefore grainy, and `render(accum=N)` averages N frames.
- Annotator images only refresh while the timeline plays with capture-on-play.
- `LD_PRELOAD` of the system `libgomp` is required (`scripts/activate.sh`).
- An emissive plane is lit on its front face only, so each EM slice plane is two quads back to back (scenes
  ingested earlier are converted when opened). Before, the vertical planes were black from behind.
- RTX texture streaming is switched off (`KIT_FLAGS`): with it, the first render after `set_slice` showed the
  new EM texture blurred.

## Native RTX volumes (experimental, not wired into the server)

Segments can be drawn by RTX itself as coloured volumes next to the meshes and the EM planes. Shown on CREMI3D A
with the five and the twenty largest neurons as binary masks at 16 × 16 × 40 nm (`jobs/15_native_volume.sh
cremi3d_A smoke/probe_volume_real8.py`; images in `out/pmgb300ws-0236/native_volume/`). The recipe:

1. Write one OpenVDB `FloatGrid` per neuron with the `openvdb` module inside Kit. The grid transform maps index
   (i, j, k) to `(i + 0.5) · voxel` in micrometres; then the volume sits on the mesh (93–98 % of the mesh
   silhouette covered, 3–4 % of the volume's pixels outside it).
2. Attach each as `UsdVol.Volume` + `UsdVol.OpenVDBAsset`, with the custom attributes `nvindex:composite = true`
   and `omni:rtx:skip = true` on the volume prim.
3. Bind a material whose `outputs:nvindex:volume` is connected to an empty shader; connect the shader input
   `colormap` to the `outputs:colormap` of a `Colormap` prim (`colormapSource = "rgbaPoints"`, `xPoints`,
   `rgbaPoints`, `domain` = range of the grid values). This is the layout NVIDIA's own importer writes.
4. Enable the extensions `omni.index.usd` and `omni.rtx.index_composite` and set `/rtx/index/compositeEnabled`.

What that gives, and what the other routes gave:

- Each neuron in its own colour (same hues as the meshes), flat and unlit, with correct occlusion against
  meshes and EM planes. A colormap opacity below 1 makes the neurons translucent.
- Frame time with the other job at 100 %: 58 ms for five volumes, 106 ms for twenty; 34–37 ms for the five
  meshes. A custom XAC shader instead of the colormap: 34 ms for five.
- Without `omni:rtx:skip`, RTX draws the volumes a second time in grey over the coloured ones. Without the
  extensions and the setting the material has no effect at all.
- Plain `UsdVol.Volume` with no material: lit grey solids; `displayColor` is ignored. 44–63 ms per frame for
  one volume, 178–219 ms for five, 340–360 ms for twenty, 47–64 ms for the five merged into one grid.
- `OmniVolumeDensity` draws nothing unless its `volume_density_texture` input points at the VDB file; with it,
  binary masks come out as dark striations. Not usable for segments.
- Warp's NanoVDB files are rejected by IndeX (version mismatch).

Open points before this goes into the server: the two extensions are downloaded from NVIDIA's extension registry
the first time they are enabled (5.7 MB under `~/.local/share/ov/data/exts/v2/` on the render host; they are
there now); the probe waited 30 frames before each capture and the number actually needed was not measured;
path-traced mode was not tried with compositing; `pxr` imports standalone, so ingest runs without Kit and cannot
write VDB files, which puts the export into the server process.

## On an idle GPU

Measured once, on 2026-11-27 just after a reboot of the host (job 17 in `logs/pmgb300ws-0236.27_after_reboot.log`: no other user's
process on the GPU in any of the 78 trace samples taken every 2 s; CREMI3D A, 1280×720, per call at the client,
median, back-to-back / with pauses between calls):

| Fast view | JPEG in the reply | raw | GPU JPEG (`nvjpg`) |
|---|---|---|---|
| all neurons | 2.73 / 2.98 ms | 1.23 / 1.43 ms | 0.83 / 0.93 ms |
| 5 largest + slices + synapses | 3.12 / 3.32 ms | 1.74 / 1.94 ms | 1.30 / 1.37 ms |

RTX single frame: 57.9 ms median (95th percentile 74.0 ms), 57.6–59.5 ms after pauses of 0.25 to 6 s.

## Representations and mesh registration

`docs/representations.md` defines voxel, mesh, medial and Gaussian-blob space on one chart (micrometres, voxel
(i, j, k) = the cell from i·h to (i+1)·h, centre at (i+½)·h). Only voxel and mesh space are in the server.

Skeletons and blobs are computed and cached, not yet drawn: `python -m i4c.shapes <scene dir>` writes
`shapes.npz` (CREMI3D A: 585 neurons, 203,457 skeleton nodes, 40,153 blobs, 169 s with 8 workers; SNEMI3D AC4 87 s;
MICrONS cutout 41 s). Per neuron the blobs keep volume, centroid and covariance at rounding level, and every
skeleton node lies inside its neuron (`logs/pmgb300ws-0236.25_shapes_cpu.log`; details in
`docs/representations.md` §8). `render_volume(rep="skeleton" | "blobs" | "skeleton+blobs")` draws them in the fast
view (3.2–3.5 ms per call for the 5 largest neurons of CREMI3D A, 3.8–4.0 ms for all 585; the first call of a
selection builds its GPU mesh, 0.04–0.34 s), `skeleton(id)` and `blobs(id)` return their numbers, `build_shapes`
computes the cache from the server (`logs/pmgb300ws-0236.27_after_reboot.log`, part `jobs/24_shapes.sh`). RTX does not draw them.

Scene format 2 (`mesh_registration` in `meta.json`): meshes are registered to the voxel cells. Before, every mesh
sat one meshing voxel towards +x, +y, +z: about (11, 9, 40) nm on CREMI3D A, (16, 18, 30) nm on SNEMI3D AC4 and
(16, 16, 40) nm on the MICrONS cutout. Now the offset is 0 in z and within ±0.5 native voxel in x, y (the
`down_xy=2` subsampling); the overlap of the RTX mesh and the Warp volume silhouette of one view rose from 0.890
to 0.977. `load_scene` re-ingests a format-1 cache on first use (the 16×16×10 µm MICrONS cutout takes about
3 minutes).

## Not done yet

- Skeletons and blobs are drawn by the fast view only, not by RTX; lengths from the skeleton are relative; see
  `docs/representations.md` §9.
- `centroid_um` is the mean of the mesh vertices and often lies outside the neuron (inside for 5 of the 12 largest
  neurons of CREMI3D A).

- Native RTX volumes in the server (see above). Volume rendering in the server is the Warp ray marcher.
- `render_volume(mode="em")` on a whole dense volume is not informative (uniform haze); use `mode="seg"`.
- `render_volume(slices=True)` with all segments shown hides the planes inside the opaque block.
- The Warp renderer shades segments darker and more saturated than the RTX meshes (same hues).
- Synapse markers in the Warp renderer are tested per pixel against every marker; a few hundred are fine, a full
  MICrONS table would need a spatial index.
- MICrONS synapse tables (need a CAVE token).
- The first RTX render after `load_scene` carries a faint haze above the scene (a few grey levels; seen in the
  MCP check image of every run, also with the code as handed over; later renders are clean). Cause not looked into.
