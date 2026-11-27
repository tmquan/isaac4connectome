# Representations of a segmentation: voxel, mesh, medial and Gaussian-blob space

This document defines four representations of the same object, a segmentation of an EM volume into neurons, and the
maps between them. Voxel space (V) and mesh space (M) are what isaac4connectome stores and renders today. Medial
space (A) and Gaussian-blob space (G) are defined here, computed for every neuron into the scene cache by
`i4c/shapes.py`, drawn by the fast view and served by commands (section 8); RTX does not draw them.

| Space | State | In the code | Checked by |
|---|---|---|---|
| V voxel | label array + EM array on a lattice | `seg.npy`, `em.npy`, `segment_at`, `contacts`, `volume_um3` | existing jobs |
| M mesh | one closed triangle surface per neuron | `scene.usdc`, `render` | `samples/registration_check.py` (job 20, 22) |
| A medial | curve skeleton with radii, medial atoms, atom graph | `i4c/shapes.py` → `shapes.npz`; `skeleton`, `render_volume(rep="skeleton")` | jobs 21, 22 (pilot), 25 (cache), 24, 27 (drawing) |
| G Gaussian blob | weighted anisotropic Gaussians per neuron | `i4c/shapes.py` → `shapes.npz`; `blobs`, `render_volume(rep="blobs")` | jobs 21, 22 (pilot), 25, 26 (cache), 24, 27 (drawing) |

Everything marked "measured" in sections 2 to 6 comes from
`logs/pmgb300ws-0236.{20_representations,21_representations_pilot,22_registration_render}.log`. That pilot covers the
12 largest neurons of CREMI3D A and of SNEMI3D AC4, so its numbers describe large neurons in two volumes and nothing
more. Section 8 has its own measurements (`...25_shapes_cpu.log`, `...26_shapes_params.log`, `...27_after_reboot.log`).

## 1. Common ground

**Domain and chart.** The scene is the box Ω = [0, Lx) × [0, Ly) × [0, Lz) ⊂ ℝ³ in micrometres, Z up, with the scene
axes equal to the voxel axes x, y, z. Distances are Euclidean in this chart. All four spaces live in this one chart;
none has its own coordinates.

**Lattice.** Λ = {0..Nx−1} × {0..Ny−1} × {0..Nz−1}, voxel size h = (hx, hy, hz), H = diag(h). A voxel u = (i, j, k) is
the cell

    cell(u) = H·(u + [0, 1)³),    centre  c(u) = H·(u + ½·(1, 1, 1)).

Arrays are stored in (z, y, x) order. The slice planes, the Warp sampler (texture coordinate H⁻¹x − ½), the native
VDB grid transform and, since format 2, the meshes all use this cell convention.

| Volume | h (x, y, z) nm | hz / hxy | Shape (z, y, x) |
|---|---|---|---|
| CREMI3D A | 4, 4, 40 | 10 | 125 × 1250 × 1250 |
| SNEMI3D AC4 | 6, 6, 30 | 5 | 100 × 1024 × 1024 |
| MICrONS cutout (mip used) | 16, 16, 40 | 2.5 | depends on the cutout |

**Segmentation.** A label field ℓ : Λ → {0, 1, 2, …}, with 0 = unassigned. The region of neuron i is
Rᵢ = {u : ℓ(u) = i} and its body is |Rᵢ| = ⋃ cell(u), u ∈ Rᵢ. The regions are pairwise disjoint and, with R₀, cover Λ:
a segmentation is a partition. A label is not required to be connected; isaac4connectome never splits or merges labels.

**What "a representation" means here.** A representation X of a segmentation is five things:

1. a state space 𝕏 (what is stored),
2. an encoder E : V → 𝕏,
3. a decoder D : 𝕏 → V, i.e. a rule that assigns a label to every voxel centre,
4. the quantities it keeps exactly (invariants), and
5. an error for everything else, always measured in V as D(E(ℓ)) against ℓ.

V is the reference. Errors used below, per neuron: coverage |R ∩ R̂| / |R|, purity |R ∩ R̂| / |R̂|, overlap (IoU)
|R ∩ R̂| / |R ∪ R̂|, and surface offset in nm. Per partition: adapted Rand error (ARAND) and variation of information.

## 2. Voxel space V

**State.** (ℓ, e): the label field and the EM intensity e : Λ → {0..255}. Extended to all of Ω by

    ℓ̂(x) = ℓ(⌊H⁻¹x⌋)                (piecewise constant; this is `segment_at`)
    ê(x)  = trilinear interpolation of e between voxel centres      (the Warp renderer)

**Measures (all exact for the cell model).**

- Volume: vol(R) = |R| · hx·hy·hz. This is `volume_um3`.
- Moments: centroid c̄ = mean of c(u) over R; covariance C(R) = mean of (c(u) − c̄)(c(u) − c̄)ᵀ + H²/12. The second
  term is the covariance of one cell (a uniform box has variance h²/12 per axis); without it the body's second moment
  is underestimated.
- Contact area between neurons i and j: Aᵢⱼ = Σ over axes a of nₐ(i, j) · (area of a cell face normal to a), where
  nₐ counts face-adjacent voxel pairs along a with labels {i, j}. This is `contacts.json` (both labels non-zero).

**Known bias of the contact area.** A staircase surface is longer than the surface it approximates. For a locally flat
membrane with unit normal n the face count converges to (|nx| + |ny| + |nz|) times the true area: between 1 (membrane
parallel to a lattice plane) and √3, and 3/2 on average over random orientations (a sphere of radius r counts 6πr²
against 4πr²). `area_um2` is therefore an upper estimate, good for ranking partners, not a calibrated area.

**Adjacency.** Contact uses face (6-) adjacency. Medial space uses 26-adjacency inside a region (skeleton paths may
step diagonally).

**Anisotropy.** The chart is isotropic; the lattice is not. Anything thinner than hz along z occupies one section.
Measured: the fraction of a neuron's voxels whose inside distance (section 4) is at most one section is 0.40 (median
of 12 neurons, range 0.33–0.96) on CREMI3D A and 0.20 (0.05–0.33) on SNEMI3D AC4. Along z the data resolve these
parts of a neuron with a single sample.

**Strengths and limits.** V answers "which neuron is at x" in constant time and is the only space in which the
partition property holds by construction. It has no notion of surface, centre line or shape, and its size is fixed by
the volume, not by the content: 4 bytes per voxel for labels in the scene cache.

## 3. Mesh space M

**State.** For each kept neuron i (at least `min_voxels` = 500 voxels) a triangle surface Mᵢ = (Pᵢ, Tᵢ): vertices
Pᵢ ⊂ ℝ³ (float32, µm) and triangles Tᵢ. The state of the scene is the family {Mᵢ}.

**Encoder V → M (`i4c/ingest.py`).**

    Mᵢ = Simplify(k, ε) [ MC½( χᵢ on Λ′ ) ] − δ

1. Meshing lattice Λ′: every d-th voxel in x and y (`seg[:, ::d, ::d]`, point sampling), spacing h′ = (d·hx, d·hy, hz).
   d = 2 when hz / max(hx, hy) ≥ 4 (CREMI3D, SNEMI3D), else 1 (MICrONS).
2. MC½: marching cubes of the indicator χᵢ at level ½ on the dual lattice (cubes whose corners are voxel centres),
   closed at the volume border. Each vertex is the midpoint between an inside and an outside centre, i.e. it lies on
   the face shared by the two cells. Flat faces of the body are reproduced; edges and corners are chamfered.
3. Simplify: target 1/k of the triangles (k = `reduction` = 4) with a requested geometric error bound
   ε = 2·min(h′). The bound is the simplifier's; it was not verified independently.
4. Registration δ: one meshing voxel on every axis (the padding added by the closing step), plus (d − 1)/2 native
   voxels in x and y so that a subsampled cell is centred on the sample it stands for.

**Registration (measured).** Until format 2 the term δ was missing, so every mesh sat one meshing voxel towards +x, +y,
+z relative to the voxel data. Offsets are mesh bounding box minus voxel-cell extent, median over the low and high sides of the
300 largest neurons, sides touching the volume border excluded:

| Scene | Before, native voxels (x, y, z) | Before, nm | After, native voxels | After, nm |
|---|---|---|---|---|
| cremi3d_A | 2.67, 2.30, 1.00 | 10.7, 9.2, 40.0 | 0.17, −0.20, 0.00 | 0.7, −0.8, 0.0 |
| snemi3d_AC4 | 2.60, 2.98, 1.00 | 15.6, 17.9, 30.0 | 0.10, 0.48, 0.00 | 0.6, 2.9, 0.0 |
| microns_105000_80000_16500 | 1.00, 1.00, 1.00 | 16.0, 16.0, 40.0 | 0.00, 0.00, 0.00 | 0.0, 0.0, 0.0 |

The residual ±0.5 native voxel in x, y on the first two scenes is the point subsampling (d = 2) and is the expected
limit; a synthetic box test gives exactly 0 for d = 1 and exactly ±0.5 for d = 2. In rendered images the overlap
between the RTX mesh silhouette and the Warp volume silhouette of the same view (CREMI3D synaptic pair, 1280×720) rose
from 0.890 to 0.977, and the shift that maximises the overlap went from (−4, 2) pixels to (0, 0).
`load_scene` re-ingests any cached scene whose `meta.json` has `mesh_registration` < 2.

**Error budget V → M.**

| Term | Size | CREMI3D | SNEMI3D | MICrONS |
|---|---|---|---|---|
| Chamfer of marching cubes | at most the dual-cell diagonal ‖h′‖ | 41.6 nm | 34.5 nm | 46.0 nm |
| Simplification | requested ε = 2·min(h′) | 16 nm | 24 nm | 32 nm |
| Point subsampling in x, y | ± (d − 1)/2 native voxels | ± 2 nm | ± 3 nm | 0 |

**What M keeps and what it loses.**

- Keeps: the boundary of each neuron to within the budget above; this is what RTX renders.
- No interior. "Is x inside neuron i" needs a ray-parity test against a closed surface. Meshes are flagged
  double-sided in USD, so triangle orientation is not relied on, and closedness after simplification is not checked.
- Not a partition. Each Mᵢ is simplified on its own, so two neighbours can overlap or leave a gap of up to 2ε, and a
  shared membrane is stored twice.
- `bbox_um` is the vertex bounding box. `centroid_um` is the **vertex mean**, which is neither the centroid of the body
  nor necessarily inside it: for the 12 largest neurons it lies inside its own neuron in 5 of 12 (CREMI3D A) and 9 of
  12 (SNEMI3D AC4); the true volume centroid does so in 4 of 12 and 9 of 12. Use the medial interior point (4.5) when
  a point inside the neuron is needed.

**Decoder M → V.** Voxel u belongs to neuron i if c(u) is inside Mᵢ. Not implemented; the voxel data are always kept.

## 4. Medial space A

### 4.1 Continuous definition

Let R ⊂ ℝ³ be open and bounded (the interior of one neuron's body) and

    D_R(x) = distance from x to the complement of R              (inside distance).

A ball B(p, r) ⊂ R is maximal if no other ball inside R contains it. The **medial axis** MA(R) is the set of points
with at least two nearest boundary points; up to closure these are the centres of the maximal balls. The **medial
axis transform** is the set of (centre, radius) pairs

    MAT(R) = { (p, D_R(p)) : p ∈ MA(R) }  ⊂  ℝ³ × ℝ₊ .

Medial space is this ℝ³ × ℝ₊: a point of it is a ball, not a location. Four facts fix what can be expected of it:

1. **It is a complete representation.** R is the union of its maximal balls.
2. **It has the topology of R.** MA(R) is homotopy equivalent to R (Lieutier 2004): same number of pieces, loops and
   cavities.
3. **It is two-dimensional in general.** In 3D the medial axis is made of surface sheets that meet along curves. It is
   a curve only for tube-like shapes.
4. **It is unstable.** A bump of any size on the boundary adds a whole sheet or branch. Every usable medial
   representation is therefore a filtered subset: for example the λ-medial axis (Chazal & Lieutier 2005) keeps the
   points whose nearest boundary points span at least λ. Any subset of the MAT decodes to a subset of R, so filtering
   costs coverage and never purity.

### 4.2 Curve skeleton

Neurites are tubes, and the object connectomics works with is a one-dimensional filtered subset: a geometric graph

    K = (N, E),    node n = (pₙ, rₙ) with pₙ ∈ R and rₙ = D_R(pₙ),    E ⊂ N × N,

required to be (a) centred: nodes lie on the ridge of D_R; (b) covering at a stated scale: every point of R is within
s·D_R + c of K; (c) faithful in topology as far as a tree can be. The construction used here (TEASAR, Sato et al.
2000, as implemented in kimimaro) returns a tree per connected piece, so loops of R are cut. There is no canonical
curve skeleton: K depends on the scale parameters (s, c), and they are part of the state.

### 4.3 Discrete definition used here

    D(u) = min over v ∈ Λ, v ∉ R of ‖c(u) − c(v)‖        for u ∈ R      (anisotropic Euclidean distance, centre to centre)

The volume border is not counted as outside, so a neuron cut by the border keeps its full radius there. Skeleton nodes
are voxels of R (measured: 0 nodes outside the region), paths are 26-connected, node radius rₙ = D(uₙ), and a branch is
kept if it reaches voxels farther than s·D + c from the paths already found. Pilot parameters: s = 1.5, c = 300 nm and
c = 100 nm.

### 4.4 Medial atoms and the atom graph

A skeleton node per voxel is a path, not a geometric description. The unit of medial space used here is the **medial
atom**

    a = (p, r, t, ℓ)  ∈  ℝ³ × ℝ₊ × S² × ℝ₊ :     position, radius, unit tangent, length along the skeleton.

Construction at scale β: choose anchor nodes greedily by decreasing radius so that every node is within β·r(anchor)
of an anchor along K; assign every node to its nearest anchor along K, and every voxel of R to the anchor of its
nearest node. This gives

- **medial cells** C(a): a partition of R into pieces, one per atom,
- atom values: p = mean position of the atom's nodes, r = mean node radius, t = principal direction of its nodes,
  ℓ = skeleton length inside the cell,
- the **atom graph** Q_β: atoms as vertices, an edge where two cells meet along K.

Q_β is the medial representation at scale β; the voxel-level skeleton is its β → 0 limit.

### 4.5 What is exact and what was measured

Exact, by construction:

- For every u ∈ R the open ball B(c(u), D(u)) contains no voxel centre outside R. Decoding any set of atoms as a union
  of balls therefore has purity 1. Measured: 0 voxels outside the region for all 24 neurons and 7 synthetic tubes. The
  test must compare squared distances; with radii stored as float32 the same test admits 173–8,525 outside voxels per
  neuron through rounding.
- The voxel of largest D is inside R. It is the centre of the largest inscribed ball and is the interior point to use
  where `centroid_um` fails.

Measured (median of 12 neurons, range in brackets):

| Quantity | CREMI3D A | SNEMI3D AC4 |
|---|---|---|
| Inside distance over the neuron's voxels, median | 49.8 nm [12.6, 63.2] | 77.1 nm [46.1, 341.2] |
| Largest inscribed ball radius | 284 nm [97, 334] | 386 nm [281, 1046] |
| Skeleton nodes, c = 100 nm | 3,984 [2,947, 31,202] | 2,338 [667, 8,829] |
| Branch points, c = 100 nm | 85 [59, 1,419] | 42 [4, 254] |
| Coverage by the union of node balls, c = 300 nm | 0.576 [0.262, 0.598] | 0.700 [0.562, 0.828] |
| Coverage by the union of node balls, c = 100 nm | 0.670 [0.411, 0.710] | 0.734 [0.690, 0.843] |
| Tube volume Σ πr²ℓ over true volume, c = 100 nm | 1.24 [0.55, 2.00] | 1.27 [1.00, 4.29] |

Two readings. First, the curve skeleton with one radius per node recovers about two thirds to three quarters of the
volume: neurite cross-sections are not discs, and the inscribed radius measures only their narrowest half-width.
Second, the same radius does not give volume either (ratio 0.55 to 4.3). A is a representation of centre line,
calibre and branching, not of the body.

### 4.6 Length is not validated

Cable length is the quantity most often read from a skeleton, and here it failed its control. On straight synthetic
tubes of known length L:

| Tube (grid, radius, axis) | Voxel-path length / L | Atom-graph length / L, β = 1 / 2 / 4 | Branch points, c = 100 nm |
|---|---|---|---|
| 8 nm isotropic, 100 nm, along x | 1.71 | 1.02 / 0.96 / 0.90 | 0 |
| 8 nm isotropic, 100 nm, diagonal | 1.04 | 1.03 / 0.95 / 0.94 | 0 |
| 4 nm isotropic, 200 nm, along x | 1.70 | 1.05 / 0.94 / 0.79 | 0 |
| CREMI grid, 100 nm, along x | 4.74 | 1.40 / 1.12 / 1.04 | 0 |
| CREMI grid, 100 nm, along z | 2.68 | 2.65 / 2.56 / 2.44 | 10 |
| CREMI grid, 300 nm, along x | 8.07 | 1.21 / 1.14 / 1.09 | 0 |
| CREMI grid, 300 nm, in the x–z diagonal | 2.10 | 1.42 / 1.25 / 0.92 | 5 |

- The voxel path wanders over the plateau of equal D in the middle of a lattice-aligned tube; its length is not a
  length (1.04× to 8×).
- The atom graph removes most of this on isotropic grids (within about ±6 % at β = 1 and 2; the loss at β = 4 is the
  two half-cells at the ends). On the CREMI grid it is still 4 % to 42 % long for the three tubes not along z, except
  the diagonal one at β = 4 (0.92).
- At c = 100 nm the skeleton of a z-aligned tube on the CREMI grid has 10 spurious side branches (none at c = 300 nm,
  where its length is exactly L). Branch counts and lengths at c = 100 nm on anisotropic data therefore include
  artefacts of unknown share.

On the real neurons the atom-graph length is 0.85 / 0.77 / 0.56 of the voxel-path length at β = 1 / 2 / 4 on CREMI3D A
and 0.84 / 0.70 / 0.47 on SNEMI3D AC4. The ratio keeps falling as β grows, so no scale gives a stable length. Until a length
estimator passes the tube control on the CREMI grid, lengths from A are to be quoted with their (c, β) and treated as
relative.

### 4.7 Decoders A → V

- Union of balls: û ∈ R̂ if ‖c(u) − pₐ‖ < rₐ for some atom. Purity 1, coverage as in 4.5.
- Partition: ℓ̂(u) = label of the atom minimising ‖c(u) − pₐ‖ − rₐ (additively weighted Voronoi cells). This assigns
  every voxel. Defined here, not tested.

## 5. Gaussian-blob space G

### 5.1 State

A **blob** is

    g = (i, w, μ, Σ)  ∈  L × ℝ₊ × ℝ³ × SPD(3) :     label, mass (µm³), centre (µm), covariance (µm²),

with SPD(3) the symmetric positive-definite 3 × 3 matrices. A blob is 10 numbers plus a label. The state of a
segmentation is a finite set of blobs; Gᵢ are the blobs of neuron i. With d²_g(x) = (x − μ)ᵀ Σ⁻¹ (x − μ) the squared
Mahalanobis distance, a blob has two readings, and both are used:

- **Mass reading.** g is the second-order summary of a piece of the neuron: its volume w, centroid μ and covariance Σ.
  The neuron's occupancy density is ρᵢ(x) = Σ over g ∈ Gᵢ of w_g · N(x; μ_g, Σ_g), with ∫ρᵢ = Σ w_g.
- **Solid reading.** g is the ellipsoid E_g = { x : d²_g(x) ≤ 5 }. The constant is not a tuning choice: a uniform
  solid ellipsoid with shape matrix A has covariance A/5, so E_g is the one solid ellipsoid whose covariance is Σ.
  Its semi-axes are √5·σ₁, √5·σ₂, √5·σ₃ and its volume is (4/3)·π·5^(3/2)·σ₁σ₂σ₃. A Gaussian has 0.828 of its mass
  inside E_g.

The two readings agree in all moments up to order two. They differ in volume: the **fill factor** φ_g = w / vol(E_g)
is 1 for a solid ellipsoid and 0.930 for a piece of straight tube. Measured at β = 2: Σ vol(E_g) / vol(R) = 1.28
(CREMI3D A) and 1.24 (SNEMI3D AC4), i.e. φ ≈ 0.78–0.81.

A covariance is stored either as its six upper-triangle entries or as Σ = Q·diag(σ₁², σ₂², σ₃²)·Qᵀ with a rotation Q.
σ is bounded below by the lattice: the cell term H²/12 (5.2) already gives σ ≥ min(h)/√12; the UAGF contract uses the
stricter floor σ ≥ ½·min(h).

### 5.2 Encoder V → G through A

One blob per medial cell C(a) of section 4.4, by matching moments:

    w = |C| · hx·hy·hz,     μ = mean of c(u) over C,     Σ = mean of (c(u) − μ)(c(u) − μ)ᵀ + H²/12 .

**Invariants (exact, at every scale β).** Because the cells partition R,

    Σ w_g = vol(R),     Σ w_g μ_g / Σ w_g = centroid of R,
    Σ w_g (Σ_g + (μ_g − c̄)(μ_g − c̄)ᵀ) / Σ w_g = C(R).

Volume, centroid and inertia of every neuron are kept exactly; everything of higher order is approximated. The same
identity is the **merge rule**: replacing a set of blobs by the single blob (Σw, weighted mean, pooled covariance as
above) keeps the three invariants, so a coarse-to-fine hierarchy of blobs is consistent across levels by
construction.

### 5.3 The dictionary between A and G

For a straight piece of tube with radius r, length ℓ and tangent t the moments are closed-form (uniform disc: r²/4
per transverse axis; uniform segment: ℓ²/12):

    A → G :   w = π r² ℓ,    μ = p,    Σ = (ℓ²/12)·t tᵀ + (r²/4)·(I − t tᵀ)
    G → A :   t = leading eigenvector,    ℓ = √12·σ∥,    r_eq = 2·σ⊥,    with σ∥² = tᵀΣt,  σ⊥² = (tr Σ − σ∥²)/2 .

Measured, unbranched cells only (median over neurons, range in brackets; synthetic = the 7 tubes of 4.6 at β = 2):

| Ratio | Tube law | Synthetic tubes | CREMI3D A, β = 1 / 2 / 4 | SNEMI3D AC4, β = 1 / 2 / 4 |
|---|---|---|---|---|
| 2σ⊥ / r | 1 | 0.99–1.04 | 1.32 / 1.63 / 2.02 | 1.32 / 1.60 / 1.71 |
| √12·σ∥ / ℓ | 1 | 0.28–1.00 | 1.04 / 0.96 / 0.88 | 1.04 / 0.93 / 0.78 |

- Transverse: the law holds on tubes and fails on neurites in one direction only. The blob is 1.3 to 2 times wider
  than the inscribed radius predicts (transverse variance 1.7 to 4 times larger). The medial radius is a lower bound
  on calibre; r_eq = 2σ⊥ is the radius of the disc with the same second moment. G therefore carries cross-section
  information that A, with one radius per atom, does not.
- Axial: the low synthetic values are the lattice-aligned tubes, where ℓ is inflated by the wandering voxel path of
  4.6 (the isotropic diagonal tube and the z-aligned tube give 0.99–1.00). √12·σ∥ depends on the path only through
  the cell boundaries, so it is a second, nearly path-free estimate of a cell's length; on neurites the two agree
  within 4 % at β = 1 and within 7 % at β = 2.

### 5.4 Decoders G → V

- **Hard rule** (the blob-painter rule): ℓ̂(u) = label of the blob with the smallest d²_g(c(u)) if that value is ≤ 5,
  else 0.
- **Fill**: as above, but a voxel outside every support takes the label of the smallest d² anyway.
- **Soft rule**: label probabilities ∝ exp(−d²_g/2), with a background term exp(−5/2).

**Tube law for the hard rule.** For a straight tube encoded as a chain of blobs, each ellipsoid bulges 11.8 % beyond
the wall in the middle of its cell and pinches to 0.707·r at the joints. In closed form, for any r and ℓ:

    coverage = purity = 0.9038,      overlap (IoU) = 0.8245 .

| Per-neuron hard decode | Tube law | Synthetic tubes, β = 2 | CREMI3D A, β = 1 / 2 / 4 | SNEMI3D AC4, β = 1 / 2 / 4 |
|---|---|---|---|---|
| Coverage | 0.904 | 0.901–0.927 | 0.920 / 0.911 / 0.905 | 0.906 / 0.905 / 0.903 |
| Purity | 0.904 | 0.891–0.909 | 0.870 / 0.859 / 0.806 | 0.888 / 0.874 / 0.818 |
| Overlap (IoU) | 0.824 | 0.819–0.844 | 0.810 / 0.794 / 0.741 | 0.817 / 0.801 / 0.751 |
| Blobs per neuron | | | 723 / 371 / 138 | 316 / 131 / 29 |

A single neuron decoded alone therefore reaches an overlap of about 0.8, and most of the shortfall is the geometry of
ellipsoid chains, not the data: coverage sits at the tube value, and purity is 2 to 10 points below it. These are
per-neuron figures with no competition between labels.

**Whole partitions.** In a dense segmentation neighbours compete for each voxel, which removes most of the purity
loss, and the fill rule removes the coverage loss. This was not recomputed here. The earlier blob-painter study
(blobs fitted to ground truth by a different encoder with set-cover selection, 64 × 512 × 512 blocks;
`blob_painter_report.md` §4.1) is the available partition-level figure:

| Block | Objects | Blobs kept: ARAND, hard rule | Blobs: ARAND, with fill |
|---|---|---|---|
| CREMI A | 2,520 | 96: 0.358 · 1,005: 0.188 · 6,652: 0.120 | 8,723: 0.115 |
| SNEMI3D AC4 | 142 | 116: 0.346 · 1,014: 0.135 · 4,311: 0.103 | 4,311: 0.096 |

Those are ceilings for that candidate generator (it could cover at most 97.1–98.8 % of the voxels), not for G in
general.

### 5.5 Closed-form operations

What makes G worth having is that the operations a rendering and analytics environment needs are algebra on (w, μ, Σ):

| Operation | Rule |
|---|---|
| Affine map x → Ax + b (change of chart, anisotropy, resampling) | μ → Aμ + b,  Σ → AΣAᵀ,  w → \|det A\|·w |
| Orthographic projection along a view direction (splatting) | 2D Gaussian with μ₂ = Pμ, Σ₂ = PΣPᵀ, P the 2 × 3 projection; perspective uses the local Jacobian for P |
| Slice by the plane z = z₀ (EM section) | 2D Gaussian with mean μ_xy + Σ_xz Σ_zz⁻¹ (z₀ − μ_z), covariance S = Σ_xy − Σ_xz Σ_zz⁻¹ Σ_zx; the solid reading gives the ellipse qᵀS⁻¹q ≤ 5 − (z₀ − μ_z)²/Σ_zz about that mean |
| Blur by a Gaussian point-spread function Σ_psf | Σ → Σ + Σ_psf |
| Merge (coarser level) | the merge rule of 5.2 |
| Overlap of two blobs | ∫ N₁N₂ = N(μ₁ − μ₂; 0, Σ₁ + Σ₂) |
| Separation of two blobs | Bhattacharyya distance D_B = ⅛·Δμᵀ Σ̄⁻¹ Δμ + ½·ln( det Σ̄ / √(det Σ₁ · det Σ₂) ), Σ̄ = (Σ₁ + Σ₂)/2 |
| Distance between two blobs as shapes | 2-Wasserstein: W₂² = ‖Δμ‖² + tr( Σ₁ + Σ₂ − 2(Σ₂^½ Σ₁ Σ₂^½)^½ ); on covariances alone the affine-invariant distance ‖log(Σ₁^−½ Σ₂ Σ₁^−½)‖_F |

None of these is implemented in isaac4connectome yet.

### 5.6 Shape classes

With eigenvalues λ₁ ≥ λ₂ ≥ λ₃ of Σ, the Westin measures c_l = (λ₁ − λ₂)/λ₁, c_p = (λ₂ − λ₃)/λ₁, c_s = λ₃/λ₁ sum to 1,
and the largest names the blob a needle, a sheet or a ball. Measured at β = 2: CREMI3D A 8,754 needles, 1,926 sheets,
1,539 balls (12,219 blobs); SNEMI3D AC4 1,687 / 423 / 498 (2,608 blobs). The class belongs to the blob at its scale,
not to the neurite: a piece of straight tube is a needle only when ℓ > √6·r ≈ 2.45·r, and at β = 2 the cells are about
3.1–3.2 r long.

### 5.7 Adjacency between neurons in G

Two blobs of different labels are candidates for a contact when their supports intersect, or equivalently when D_B is
below a threshold. This gives a neighbour graph without touching voxels. A contact **area** is not defined in G here;
the voxel face count of section 2 remains the only implemented estimate.

## 6. Maps between the spaces

| Map | Rule | Kept exactly | Lost or approximate | Status |
|---|---|---|---|---|
| V → M | marching cubes at ½ + simplification + registration (3) | nothing exactly | surface within the budget of 3; interior; partition | implemented, registration measured |
| M → V | point-in-closed-surface test | | | not implemented |
| V → A | inside distance, TEASAR, atoms (4.3, 4.4) | atom balls lie inside R; interior point | a quarter to a third of the volume (c = 100 nm); cross-section shape; length not validated | pilot |
| A → V | union of balls, or weighted Voronoi cells (4.7) | purity 1 (union of balls) | coverage 0.67–0.73 | union measured; Voronoi not tested |
| V → G | moments on medial cells (5.2) | volume, centroid, covariance of each neuron | moments above order two | pilot |
| G → V | hard rule, fill, soft rule (5.4) | | per-neuron overlap ≈ 0.8; partitions: earlier study | per-neuron measured |
| A → G | tube law (5.3) | | transverse width under-predicted 1.3–2× on neurites | measured |
| G → A | eigen-decomposition (5.3) | | no radius of the inscribed ball | defined |
| G → M | ellipsoid per blob (instanced), or iso-surface of ρ | | | not implemented |
| M → A, M → G | via V today | | | not implemented |

**Size.** Median per neuron over the 12 largest:

| | Voxels (4 B each) | Mesh (12 B per vertex and per triangle) | Skeleton, c = 100 nm (16 B per node, 8 per edge) | Blobs, β = 2 (44 B each) |
|---|---|---|---|---|
| CREMI3D A | 8.46 MB | 1.68 MB | 95.6 kB | 16.3 kB |
| SNEMI3D AC4 | 4.67 MB | 1.15 MB | 56.1 kB | 5.7 kB |

**Which space answers which question.**

| Question | Space |
|---|---|
| Which neuron is at this point? How big is it? Who touches it? | V |
| What does it look like? What does a ray hit first? | M (or V by ray marching) |
| Where is its centre line, how thick is it, where does it branch, what is a safe point inside it? | A |
| Where is it, how is it oriented and how wide is it, in a few hundred numbers; what does it look like projected, sliced or blurred, without touching voxels? | G |

## 7. Relation to the UAGF design contract

The UAGF manuscript and `DESIGN.md` (v1.0) use the same primitive and the same constants (support d² ≤ 5, envelope
√5·σ, floor ½·min(s), Westin classes, Bhattacharyya and affine-invariant distances). Two differences matter when
moving data between the two:

- **Chart.** UAGF places the centre of voxel (i, j, k) at (i·sx, j·sy, z_k) in nanometres; isaac4connectome places it
  at ((i + ½)·hx, …) in micrometres. Conversion per axis: x_i4c [µm] = (x_UAGF [nm] + s/2) / 1000; covariances scale
  by 10⁻⁶.
- **Seeds.** UAGF seeds medial Gaussians at local maxima of the inside distance; here blobs are the moments of medial
  cells along a curve skeleton, which is what gives the exact invariants of 5.2.

## 8. In the scene cache (`i4c/shapes.py`)

`python -m i4c.shapes <scene dir>` computes A and G for every neuron of a scene and writes `shapes.npz` next to the
voxel data, in scene coordinates (µm). CPU only, one forked worker per neuron.

| Group | Content | Parameters |
|---|---|---|
| skeleton | nodes (position, radius = inside distance), edges | TEASAR, scale 1.5, pruning constant 300 nm |
| atoms | position, mean radius, tangent, length; edges of the atom graph (4.4) | spacing β = 2 along that skeleton |
| blobs | mass, centre, covariance (5.2) | medial cells of a second skeleton with pruning constant 100 nm, β = 2 |
| interior point | centre and radius of the largest inscribed ball | |

**Why two pruning constants.** The clean skeleton (300 nm, no spurious branches in the tube control of 4.6) makes
poorer blobs: its cells swallow the branches it drops. Per-neuron hard decode (5.4), 12 largest neurons, blobs cut
along a skeleton with the constant shown (`...26_shapes_params.log`):

| Skeleton the blobs are cut along | CREMI3D A: overlap (IoU), median [min, max] | Blobs per neuron | SNEMI3D AC4: overlap | Blobs per neuron |
|---|---|---|---|---|
| 300 nm, β = 2 | 0.761 [0.491, 0.769] | 128 | 0.787 [0.734, 0.840] | 56 |
| 300 nm, β = 1 | 0.774 [0.511, 0.782] | 255 | 0.796 [0.756, 0.856] | 124 |
| 200 nm, β = 2 | 0.768 [0.572, 0.790] | 149 | 0.791 [0.767, 0.858] | 63 |
| 100 nm, β = 2 (used) | 0.794 [0.709, 0.835] | 370 | 0.801 [0.783, 0.867] | 130 |

Halving the spacing along the coarse skeleton does not repair the worst neuron (0.49 → 0.51); a finer skeleton does
(0.71). Spurious branches of the finer skeleton only add cells, so the blobs use 100 nm and the skeleton that is shown
and measured keeps 300 nm. The 100 nm row reproduces the pilot's values (5.4) with the production code.

**Measured on the three cached scenes** (`...25_shapes_cpu.log`; 8 worker processes on a shared 72-core host):

| | CREMI3D A | SNEMI3D AC4 | MICrONS cutout |
|---|---|---|---|
| Neurons | 585 | 400 | 879 |
| Skeleton nodes / atoms | 203,457 / 13,892 | 183,122 / 10,701 | 237,832 / 31,105 |
| Blobs (median per neuron) | 40,153 (19) | 15,025 (25) | 48,281 (27) |
| Time, file size | 169 s, 4.8 MB | 87 s, 2.6 MB | 41 s, 6.2 MB |
| Blob volume, centroid, covariance against the voxels (55–57 neurons) | 3.1e-16, 3.8e-11 µm, 1.4e-13 | 3.2e-16, 1.9e-11 µm, 5.2e-13 | 2.8e-16, 1.9e-11 µm, 4.2e-13 |
| Skeleton nodes outside their neuron | 0 of 67,272 | 0 of 53,953 | 0 of 56,091 |
| Interior points outside their neuron | 0 of 56 | 0 of 55 | 0 of 57 |
| Hard decode, 12 largest: coverage / purity / overlap (median) | 0.911 / 0.859 / 0.794 | 0.905 / 0.874 / 0.801 | 0.908 / 0.854 / 0.785 |
| Atom balls (centre and mean radius of an atom), 12 largest: coverage / purity | 0.317 / 0.999 | 0.431 / 0.999 | 0.331 / 0.998 |

The first check row is the exactness claimed in 5.2 (relative errors for volume and covariance), at rounding level.
An atom ball is not a maximal ball (its centre and radius are means over the atom's nodes), which is why its purity
is 0.998–0.999 rather than exactly 1, and with one ball per atom it covers only a third of the volume: atoms are a
summary of the skeleton, not a decoder.

**Geometry for drawing** (`Shapes.geometry`, checked by `samples/shapes_geometry_check.py`): a blob becomes an
ellipsoid with semi-axes √5·σ (320 triangles, 80 when more than 20,000 blobs are drawn; vertices at d² = 5 within
1e-3); the skeleton becomes a sphere per atom and a truncated cone per atom-graph edge, with the medial radius or a
fixed one. All 585 neurons of CREMI3D A are 3.2 million triangles as blobs and 1.3 million as skeleton, built in
0.31 and 0.10 s.

**Drawing and serving** (`...27_after_reboot.log`, part `jobs/24_shapes.sh`; CREMI3D A, 1280×720, GPU at 0 % and
1 MiB when the part started, not monitored during it). `render_volume(rep="skeleton" | "blobs" | "skeleton+blobs")`
ray-casts the geometry above on the GPU, with the EM slice planes and synapse markers in depth order; `skeleton(id)`
and `blobs(id)` return the numbers; `build_shapes` computes the cache from the server. The viewer has a "skeleton"
and a "blobs" mode, and the MCP server the same three tools.

| View of the 5 largest neurons | Triangles | First call (builds the GPU mesh) | Per call while orbiting (median of 60) |
|---|---|---|---|
| voxels | | | 3.6 ms |
| skeleton, medial radius | 262,768 | 100 ms | 3.2 ms |
| skeleton, thin (fixed radius) | 262,768 | 37 ms | 3.2 ms |
| blobs | 2,761,280 | 257 ms | 3.3 ms |
| skeleton + blobs | 3,024,048 | 277 ms | 3.5 ms |
| all 585 neurons as blobs / as skeleton | 3,212,240 / 1,321,040 | 335 / 167 ms | 3.8 / 4.0 ms |

Silhouettes against the voxel view of the same five neurons from the same camera: the blobs overlap it with IoU
0.966 (they cover 0.982 of it; 0.017 of their own pixels fall outside), the medial-radius skeleton with IoU 0.674
(covers 0.676; 0.004 outside). The skeleton stays inside the body and shows about two thirds of its outline, as an
inscribed-radius tube should; the blobs give back the outline. For the largest neuron (20474) `skeleton` reports
12,821 nodes, 218 branch points, 2,287 atoms and an atom-graph length of 152.3 µm (voxel path 183.9 µm; both are
relative, 4.6), and `blobs` reports 7,149 blobs whose volume, 1.76897 µm³, equals the voxel count's.

## 9. Not done

- RTX does not draw skeletons or blobs; the viewer's "RTX when idle" therefore applies to the voxel mode only.
  Skeleton and blobs are not overlaid on a translucent voxel body.
- No length estimator passes the tube control on the CREMI grid (4.6); spurious branches at c = 100 nm are not
  quantified on real data.
- Partition-level decoding from this encoder (hard rule with competition, fill, weighted Voronoi) was not run.
- Blob adjacency (5.7) was not compared with the voxel contact table.
- `centroid_um` is still the mesh vertex mean. Mesh closedness after simplification and the simplifier's error bound
  are not verified.
- The larger MICrONS cutout (4,515 neurons) has no `shapes.npz` yet; memory and time at that size are not measured.

## References

- Blum 1967, A transformation for extracting new descriptors of shape (medial axis).
- Lieutier 2004, Any open bounded subset of ℝⁿ has the same homotopy type as its medial axis. Computer-Aided Design 36.
- Chazal & Lieutier 2005, The λ-medial axis. Graphical Models 67.
- Sato, Bitter, Bender, Kaufman & Nakajima 2000, TEASAR: tree-structure extraction algorithm for accurate and robust
  skeletons. Pacific Graphics.
- Westin, Maier, Mamata, Nabavi, Jolesz & Kikinis 2002, Processing and visualization for diffusion tensor MRI. Medical
  Image Analysis 6.
- Zwicker, Pfister, van Baar & Gross 2002, EWA splatting. IEEE TVCG 8.
- Kerbl, Kopanas, Leimkühler & Drettakis 2023, 3D Gaussian splatting for real-time radiance field rendering. ACM TOG 42.
