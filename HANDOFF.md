# Handoff: isaac4connectome

Read this first, then `README.md`. It records what is built, what was measured, what is untested, and the traps
already hit, so you don't rediscover them.

## Goal

A fast rendering and analytics environment for a 3D connectomics agent, built on NVIDIA Isaac Sim, with samples on
SNEMI3D and CREMI3D (on-prem) and MICrONS (cloud). The dataset key is `cremi3d`, never `cremi`.

## Machines

| Alias (in `~/.ssh/config` on the Mac) | Role | Notes |
|---|---|---|
| `pmgb300ws-0236` | render host | aarch64 (Neoverse-V2), 1× GB300 257 GB, Ubuntu 24.04, 64k-page kernel. Conda env `i4c` (Python 3.12, Isaac Sim 6.2.0). Data copy in `~/data/EM`, scene cache in `~/data/i4c_cache`. |
| `fractal-ts2-099` | data host | x86_64, 8 GPUs (busy with another job), Ubuntu 26.04. Source data at `/scratch/EM/{SNEMI3D,CREMI3D,MICRONS}` (CIFS). Conda env `i4c` without Isaac Sim. |
| Mac | control | Conda env `i4c` (Python 3.14, `mcp`). Repo at `~/Documents/Github/isaac4connectome`. |

The two servers cannot SSH to each other; data moves through the Mac (`scripts/copy_data.sh`).
The GB300 is shared and its load changes within minutes: on 2026-11-26 another user's job held 111 GB at ~100 %
until 13:22 UTC, later jobs held 12–29 GB at 15–21 % or 221–231 GB at up to 100 %. Every timing is labelled with
the state it was taken in (an idle-GPU run exists since 2026-11-27, see below). With 225 GB in use about 30 GB of GPU memory are left
for this project.

## How work is run

Everything on a server goes through one script, run from the Mac:

```bash
bash scripts/remote.sh <render|data|all> jobs/<job>.sh [args]
```

It rsyncs the repo to `~/isaac4connectome` on the host, runs the job, writes `logs/<host>.<job>.log`, and pulls
`out/` back to `out/<host>/` (files up to 30 MB). Always look at the returned images, not only the numbers:
two earlier conclusions were wrong until the pictures were inspected.

On a server, `source ~/isaac4connectome/scripts/activate.sh` activates `i4c` and sets the Isaac Sim environment.

An agent whose sandbox cannot resolve the SSH aliases can run the same steps through its own remote-execution
channel (overlay the tree on `~/isaac4connectome`, run the job, write the log in the format above, pull `out/`).
The jobs of 2026-11-26 (13, 14, 15) were run that way; their logs are in `logs/` under the usual names.

## What exists and is verified on the render host

- `i4c/datasets.py` loaders: `snemi3d` (AC3/AC4/train), `cremi3d` (A/B/C, with synapse annotations),
  `microns` (cutout streamed from the public bucket, layer `seg_m1300`).
- `i4c/ingest.py`: zmesh meshing in parallel, USD scene, EM slice textures, contact table, synapse table,
  `em.npy` / `seg.npy`. SNEMI3D AC4 6.5 s, CREMI3D A 17 s, MICrONS cutout 26 s including download.
- `i4c/sim.py` + `i4c/env.py` + `i4c/server.py`: Isaac Sim render server, JSON over HTTP on `127.0.0.1:8765`.
- `i4c/volren.py`: Warp GPU ray marcher (segments textured by EM, EM slice planes, synapse markers). The kernel
  writes 8-bit pixels; `march()` leaves the frame on the GPU, `render()` reads it back. 0.3–0.6 ms per 1280×720
  frame on a lightly loaded GPU, 1.5–2.2 ms on the shared one. PNG output is bit-identical to the float version.
- Fast view through the server: 2.8–3.0 ms per call (light), 4.5 ms (shared); it was 8.7 ms on the shared GPU
  before. What changed: 8-bit readback, `simplejpeg` instead of PIL, image bytes in the HTTP reply
  (`Client.call_image`, `X-I4C-Result` header), keep-alive connections, `fmt="raw"` and `fmt="nvjpg"`,
  `render_volume` no longer moves the RTX camera, idle RTX frame every 2 s instead of every 0.05 s.
- `i4c/mcp_server.py`: MCP wrapper (written for `mcp` 2.x, `MCPServer`). A real MCP client lists eleven tools
  and has called eight of them without error (not `scene_info`, `segment_at`, `set_slice`); `render_volume` takes
  3.8–4.2 ms through MCP (light).
- RTX mesh view: 83–93 ms single frame at 1280×720 (light), 190–210 ms (shared); 0.14–0.6 s with 8 frames averaged.
- `jobs/13_fast_path.sh` ran without any fix (2026-11-26): the Warp kernel edits compiled as written. It has
  run five times in all (two GPU states, the last on the final tree), exit 0 each time; the Warp images are
  bit-identical from run to run. Images checked: slice planes and
  synapse markers sit at the same screen positions in both renderers, markers are limited to the selected
  neurons, `set_slice` moves the plane in both.
- RTX slice planes are two-sided and texture streaming is off (`jobs/19_slices.sh`, `samples/slice_check.py`):
  the planes used to be black from behind and blurred in the first render after `set_slice`.
- `jobs/14_overhead.sh` (`samples/bench_fast.py`, `samples/bench_encode.py`): per-call time by transport, pacing
  and idle interval.
- `jobs/15_native_volume.sh` (`smoke/probe_volume_real*.py`): native RTX volumes on CREMI3D A. Probe 8 gives
  per-neuron coloured volumes through IndeX compositing; recipe and numbers in `README.md`.
- `jobs/16_big_scene.sh` (`samples/bench_scene.py`): MICrONS cutout size in the scene name
  (`105000_80000_16500_16x16x10um`); 4,515 neurons, 53 M triangles, ingest 187 s, open 4–5 s.
- `jobs/18_mesh_detail.sh`: the same cutout with coarser meshes. The job calls `python -m i4c.ingest` directly;
  the new `load_scene(down_xy=, reduction=)` arguments that pass the same options have not been called.
- `jobs/17_idle_gpu.sh` waits until no other user's process is on the GPU, runs the fast-view benchmark and
  records every 2 s whether the GPU stayed free. First run (2026-11-26): it waited 801 s and another user's job
  arrived four seconds after it started. Second run (2026-11-27, after the reboot): the GPU stayed free.

- Mesh registration (scene format 2, `MESH_REGISTRATION` in `i4c/ingest.py`): the zmesh closing step pads the
  volume by one voxel, so meshes sat one meshing voxel towards +x, +y, +z. `mesh_segments` now subtracts that
  and the half-sample offset of `[::d]` subsampling. `samples/registration_check.py` tests it (synthetic boxes:
  exact for `down_xy=1`, ±0.5 native voxel for `down_xy=2`; cached scenes: medians 0.0 in z, within ±0.5 native
  voxel in x, y). `load_scene` re-ingests caches with `mesh_registration` < 2. The three small scenes were
  re-ingested; `microns_105000_80000_16500_16x16x10um` is still format 1 and will re-ingest on its next load.
  Job 13 was rerun on the fixed tree (`jobs/22_registration_render.sh`): demo and MCP check exit 0, fast view
  2.8–2.9 ms per call, RTX fast view 64–67 ms (GPU showed 0 % and 4 MiB at the start of the job; not monitored
  after that).
- `docs/representations.md`: definitions of voxel, mesh, medial and Gaussian-blob space and the maps between them.
  `smoke/representations_pilot.py` is the only code for the last two (`jobs/21_representations_pilot.sh`:
  synthetic tubes, then the 12 largest neurons of CREMI3D A and SNEMI3D AC4).

- Skeletons and blobs (`i4c/shapes.py`, `docs/representations.md` §8): `python -m i4c.shapes <scene dir>` writes
  `shapes.npz` (skeleton at pruning 300 nm, atoms and atom graph at β = 2, blobs cut along a second skeleton at
  100 nm, interior point). Built for `cremi3d_A`, `snemi3d_AC4`, `microns_105000_80000_16500` (169, 87, 41 s with
  8 workers; memory available on the machine fell by at most 15 GB). Checks, all passing
  (`jobs/25_shapes_cpu.sh`): blob volume / centroid / covariance equal the voxels' at rounding level, 0 skeleton
  nodes outside their neuron, tessellation, per-neuron decode overlap 0.794 / 0.801 / 0.785 (12 largest).
  `jobs/26_shapes_params.sh` is the comparison behind the two pruning constants.
- Drawing and serving skeletons and blobs (first run after the reboot of 2026-11-27, passed without a code fix;
  `jobs/24_shapes.sh`, also the last part of `logs/pmgb300ws-0236.27_after_reboot.log`): a Warp ray-casting kernel for tubes and
  ellipsoids built apart from the voxel kernel (`volren._shape_kernel`, `VolumeRenderer.shape_mesh` / `cast`),
  `render_volume(rep="skeleton" | "blobs" | "skeleton+blobs", skeleton_radius="medial" | "thin" | um)`, commands
  `build_shapes`, `skeleton`, `blobs`, the same three MCP tools (called through an MCP client by
  `samples/mcp_client_test.py`), viewer modes "skeleton" and "blobs" (headless-Firefox screenshots in
  `out/pmgb300ws-0236/shapes/`). Per call while orbiting: 3.2–3.5 ms for the 5 largest neurons, 3.8–4.0 ms for all
  585; first call of a selection 0.04–0.34 s (GPU mesh build). Blob silhouette against the voxel view: IoU 0.966.
  One page bug found and fixed on the way: rows marked `hidden` stayed visible because `.row { display: flex }`
  overrode the attribute.
- Idle GPU measured (job 17 inside `logs/pmgb300ws-0236.27_after_reboot.log`, 78 of 78 trace samples without another user's process):
  fast view 2.73 ms (JPEG), 1.23 ms (raw), 0.83 ms (`nvjpg`) per call back-to-back; RTX single frame 57.9 ms.
- Browser viewer: `GET /` on the render server returns `i4c/viewer.html` (orbit, zoom, neuron selection, slice
  sliders, contact partners; fast view while moving, one RTX render when still). `render` and `render_volume`
  gained `zoom` (1 = framed box fills the image). `jobs/23_viewer.sh` starts the server with `jobs/10_serve.sh`,
  runs `samples/viewer_check.py` (the page's calls: fast view 5.1 ms median, RTX 290–343 ms, `set_slice` 1.6 ms,
  ids sent as strings) and takes two headless-Firefox screenshots of the page (`out/pmgb300ws-0236/viewer/`):
  both show the scene. Their status line (not the job log) reads a peak of 61 frames in one second in auto-rotate
  mode and RTX renders of 144 and 164 ms in the server. GPU shared (100 %, 138 GB in use).
  Mouse drag and wheel were not exercised in a browser, and nothing was measured through an SSH tunnel.
- Viewer, local preview (2026-11-27, after the user found the viewer slow through the tunnel; link measured at
  about 0.6 MB/s): the page now draws the moving view itself with WebGL 2 from data it downloads once per
  selection and the browser caches (`GET /data` → `local_meshes`, `local_shapes`, `local_slice` in `i4c/env.py`),
  and asks the server for one full frame 0.35 s after the view rests. Default mode is "mesh (RTX)". With local
  preview off, frames while moving are half size (`scale`). `jobs/28_local_view.sh` (headless Chromium through
  Playwright, real mouse drag and wheel) passed on all three scenes: local drawing against the server frame IoU
  0.91–0.99, 0 server frames during a drag, 0 data replies on reload
  (`logs/pmgb300ws-0236.28_local_view{,_snemi3d,_microns}.log`). Playwright lives outside the conda env, in
  `~/.claude-science-scratch/pw` on the render host (venv + Chromium, 698 MB). NOT checked: the page on the Mac
  through the tunnel; read `out/server/client_stats.txt` on the host after a session to see what the page measured.
- Tests next to a running server: `jobs/10_serve.sh` and `jobs/28_local_view.sh` read `I4C_ROOT`, `I4C_PORT`,
  `I4C_SESSION`. Jobs 23, 24 and 27 still use port 8765 and tmux session `i4c` and so restart a server the user is
  running (this happened on 2026-11-27 at 09:31 UTC). The tests of the local preview ran in a second checkout,
  `~/i4c_test_tree`, on port 8775, session `i4c_test`.
- Local port: on the Mac, 8765 is taken by Claude Science (stated by the user, 2026-11-27). The tunnel to the
  render server therefore ends on local port 18765 (`ssh -N -L 18765:127.0.0.1:8765 pmgb300ws-0236`, viewer at
  `http://127.0.0.1:18765/`), and `scripts/mcp_local.sh` defaults to it and accepts a health reply only if it
  comes from the render server. The server's own port on the GPU host stays 8765. Neither was run from the Mac.
- `jobs/10_serve.sh` waited on a stale `out/server/server.log`: the READY line of the previous run ended the
  wait at once, so it reported READY (and an empty health reply) 10–40 s before the server listened. It now
  deletes the log first.

## Written but NOT yet run


- `fmt="raw"` and `fmt="nvjpg"` have been called over HTTP by `samples/bench_fast.py` only (the returned images
  were opened and compared with the CPU JPEG); nothing else uses them.
- MCP tools `scene_info`, `segment_at`, `set_slice` have not been called through an MCP client (the same
  commands are exercised over HTTP by the agent demo).
- Still unrun from before: `jobs/10_serve.sh`, `scripts/mcp_local.sh`.

## Platform findings (do not relearn these)

- **DLSS cannot initialise on this aarch64 stack** (`NGX CreateFeature failed`). Real-time RTX works only with the
  DL denoiser disabled at Kit startup; flags are in `i4c/sim.py: KIT_FLAGS`. Settings applied after boot are too late.
- **`SimulationApp` forwards unknown `sys.argv` entries to Kit.** That is how the flags are passed; it also means
  script arguments must be stripped from `sys.argv` before creating it.
- **Annotator images are stale unless the timeline is playing with capture-on-play.** Even then there is a fixed
  delay: a camera or visibility change reaches the image on the 4th frame. `Session.capture(settle=4)` handles it.
  Averaging frames before that produces ghosting.
- **Real-time frames are grainy** without the DL denoiser; the OptiX denoiser flag made no visible difference.
  `render(accum=N)` averages N frames.
- **Path tracing** renders clean frames but takes ~4 s to show a new view; unusable interactively.
- **Frame time scales with pixels**: 47 ms at 1280×720, 27 ms at 640×360, ~400 ms at 4K.
- **`pxr` imports standalone in the `i4c` env**, so ingest does not need a Kit process. The `openvdb` module
  exists only inside Kit, so VDB files cannot be written at ingest without starting Kit there.
- **Inside Kit, `import warp` gives the bundled 1.17**, not the pip 1.19.
- **Native RTX volumes** (recipe and numbers in `README.md`): Warp's NanoVDB is rejected by IndeX (version
  mismatch, expects 32.7). OpenVDB grids written inside Kit and attached as `UsdVol.Volume` render on real data,
  aligned with the meshes when the grid transform puts voxel centres at `(i + 0.5) · voxel`. Three dead ends:
  no material gives lit grey solids at ~40 ms per frame for each prim; `OmniVolumeDensity` draws nothing without
  its `volume_density_texture` input and dark striations with it; an IndeX colormap material has no effect while
  the volume is drawn by RTX's own volume path. What works is IndeX compositing: extensions `omni.index.usd` and
  `omni.rtx.index_composite`, setting `/rtx/index/compositeEnabled`, `nvindex:composite` and `omni:rtx:skip` on
  each volume prim, and the material layout of NVIDIA's importer (`omni/index/settings/core/importers/
  importers.py` in `omni.index.settings.core`). The first IndeX probe (`...real4.py`, another wiring with shader id
  `nvindex:volume`) drew all five neurons in one red; why was not established.
- **Enabling `omni.rtx.index_composite` pulls four extensions from NVIDIA's registry** (`omni.index.renderer`,
  `omni.index.settings.core`, `omni.index.usd`, `omni.rtx.index_composite`) into `~/.local/share/ov/data/exts/v2/`
  (5.7 MB). They are on the render host now; the conda env itself was not changed. A host without registry
  access would need them copied.
- **RTX frame time follows the number of objects on screen, not the triangle count**: on the 16 × 16 × 10 µm
  MICrONS cutout, 53 M, 19 M and 5.4 M triangles all render in 412–437 ms with 4,515 neurons shown and in
  153–161 ms with five. Mesh simplification saves ingest time and disk only. (The cause, e.g. per-object
  acceleration structures, was not investigated.)
- **Meshing dominates ingest of large cutouts** (157 of 170 s); `down_xy=2` brings it to 47 s. A stronger
  `reduction` does not make meshing faster (57 s at 16).
- **Queries slow down with scene size** because they scan the tables in Python: `neuron_info` 10 ms and
  `contacts` 5 ms at 4,515 neurons and 97,813 contact pairs, against 1–2 ms at 879 neurons.
- **GPU driver hang, 2026-11-27**: from some time between 01:40 and 07:07 UTC every call into the NVIDIA driver
  blocked in uninterruptible sleep: `nvidia-smi` never returned and could not be killed (also not by `timeout`),
  `python -m i4c.server` stuck at start-up, and `ps` / `pgrep` hung while reading the stuck processes. The
  machine otherwise answered normally (332 of 494 GB memory available). Cause unknown; it needs a driver reset
  or a reboot by an administrator. While it lasts: no `nvidia-smi`, no `ps`, no `pkill -f` in jobs (use
  `/proc/<pid>/stat`), and wrap nothing GPU-related in `timeout` expecting it to return.
  `jobs/25_shapes_cpu.sh` and `jobs/26_shapes_params.sh` avoid all of these.
- **Kit WebRTC livestream cannot start on this host**: kernel `6.17.0-1029-nvidia-64k` has 64 KB pages and
  `omni.kit.livestream.webrtc-10.7.3/bin/libNvStreamServer.so` has a LOAD segment aligned to 0x1000, so the loader
  refuses it ("ELF load command address/offset not page-aligned"), the plugin does not load and
  `omni.kit.livestream.app` reports "Failed to create the primary stream server"; no port is opened
  (`smoke/probe_livestream.py`). `libnvidia-encode` is present, so NVENC is not the obstacle that was reached.
  `omni.kit.livestream.rtsp` resolves its libraries but was not tried.
- **RTX slice planes**: an emissive quad is black from behind even with `doubleSided`; texture streaming
  delivers a blurred texture to the first render after a texture swap. Both are fixed (two quads; streaming off).
- **Idle RTX frames block the fast view.** The server loop used to draw a frame after 0.05 s without a command.
  That frame occupies the GPU for tens of milliseconds and a Warp launch behind it waits: spaced `render_volume`
  calls took 30–40 ms (median) on the shared GPU and had 20–33 ms 95th percentiles on the lightly loaded one.
  With a frame every 0.5 s or 2 s (`--idle-s`, default now 2) they take 4–5 ms, and an RTX render after a pause
  is faster too (about 100 ms against 115–155 ms on the shared GPU).
- **A second thread for the volume renderer does not help**: the GPU serialises it behind the RTX frame anyway,
  and because the main loop no longer saw the fast calls, idle frames kept colliding (40–52 ms outliers). Removed.
- **On the shared GPU the fast view sits at 4.47 ms per call whatever the transport**, while the stages inside
  the server add up to 3.6–4.3 ms. This looks like GPU time-slicing against the other job (inferred, not tested);
  on the lightly loaded GPU the same calls took 2.8–3.2 ms and the transports separated.
- **GPU JPEG (nvJPEG through torchvision) is a gamble on a shared GPU**: 0.25–0.34 ms standalone when the GPU was
  nearly free. Inside the server, on a lightly loaded GPU, the encode step alone took 0.3–1.5 ms and the whole
  call 1.3–2.2 ms median at the client (1.1–1.9 ms in the server), with a 95th percentile of 8–15 ms in three of
  four runs; when the GPU was shared the median call was 8–12 ms in three of four runs (2.8 ms in the fourth).
  The first call takes 2 s. CPU `simplejpeg` is steady at 2.0–2.5 ms.
  `fmt="nvjpg"` is opt-in.
- **Whole-volume EM rendering is uninformative** on dense neuropil (uniform haze); use segment mode or slices.
- **`mcp` 2.x renamed `FastMCP` to `MCPServer`** and moved host/port to `run()`.

## Open items, in suggested order

1. Native volumes in the server: a `render` option that draws selected neurons as IndeX-composited volumes.
   Needed first: how many frames a composited volume takes to reach the capture (the probe waited 30), VDB
   export on demand inside the server process with a cache in the scene folder, and a decision whether the
   server may enable registry extensions at start.
2. Big scenes: the RTX overview costs ~0.43 s per frame at 4,515 neurons whatever the mesh detail. Options to
   try: show the N largest or nearest neurons only (`max_neurons` exists at ingest, not at render time), merge
   small neurons into a few prims, or rely on the fast volume view for overviews. Index the contact and
   synapse tables by neuron id once queries matter at that size. Decide whether `down_xy=2` becomes the default
   for MICrONS (3.3 times faster meshing, no visible change in the overview).
3. (done 2026-11-27) A measurement on an idle GPU (`jobs/17_idle_gpu.sh`).
4. MICrONS synapse tables (needs a CAVE token).
5. Cosmetic: match segment shading between the Warp renderer and the RTX meshes; make `slices=True` useful when
   all segments are shown (cut the block at the planes); the first RTX render after `load_scene` has a faint
   haze above the scene (`out/pmgb300ws-0236/job13_final/mcp_render.png`), probably frames from before the
   camera move in the 8-frame average (not tested).

6. Representations (`docs/representations.md` §9): a length estimator that passes the straight-tube control on
   the CREMI grid (voxel-path length is 1.04 to 8 times too long; the atom graph is within ±6 % on isotropic
   grids only; the skeleton at `const` 100 nm grows spurious branches on a z-aligned tube); RTX drawing of
   skeletons and blobs; shapes for the large MICrONS cutout; partition-level decoding; `centroid_um` → volume centroid plus the interior point of the largest inscribed
   ball.

7. Viewer: read `out/server/client_stats.txt` after the user's next session through the tunnel (frames per second
   of the local drawing on the Mac, round trip of the server frame); a downsampled EM subvolume kept in the
   browser so that the slice sliders need no request either; then panning, picking a neuron by
   clicking the image (`segment_at` along the view ray), `zoom` in the MCP tools, and medial / blob overlays.

Done on 2026-11-26: job 13 run and images inspected; fast-view overhead cut (8.7 to 4.5 ms per call under the same
GPU load, 2.8–3.0 ms when the GPU was lightly loaded); native coloured volumes shown to work; larger MICrONS
cutout and mesh-detail comparison; slice-plane fixes; the orphaned cache `~/data/i4c_cache/cremi_A` deleted
(1.1 GB). The scene cache now also holds `microns_105000_80000_16500_16x16x10um` (2.7 GB).

Nothing is committed to git yet: the whole tree is untracked on `main`.
