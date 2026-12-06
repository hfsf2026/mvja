# Multi-Vertex Jet Association (MVJA)

Starter material for the Hadronic Final State Forum 2026 (HFSF2026) project
[Multi-Vertex Jet Association](https://hfsf2026.github.io/projects/mvja/).
At the HL-LHC ($\langle\mu\rangle = 200$) the primary vertex PV0, the vertex with the largest $\Sigma p_\mathrm{T}^2$,
is not always the true hard-scatter (HS) vertex, in particular for topologies with little central activity such as
vector-boson fusion (VBF). Instead of tagging jets as hard-scatter or pile-up *relative to PV0* (JVF, JVT), MVJA
associates jets with their production vertices and keeps several hard-vertex candidates, starting with the top two.
The two notebooks measure how often PV0 is wrong, build a track-based jets $\times$ vertices association matrix, and
train a first model that picks the production vertex of each hard-scatter jet among its vertex candidates.

## Quickstart

1. Get an account on SLAC S3DF (see the [S3DF documentation](https://s3df.slac.stanford.edu/)); contact the workshop
   organisers if you do not have access.
2. Activate the shared environment: `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`
3. Install the Jupyter kernel "HFSF2026 (shared env)" (needed only once): `bash /sdf/data/atlas/g/HFSWorkshop/install_kernel.sh`
4. Clone the repository and install the `nbstripout` git filter, which keeps notebook outputs out of your commits:
   ```bash
   git clone https://github.com/hfsf2026/mvja.git
   cd mvja
   nbstripout --install
   ```
5. Open `notebooks/*.ipynb` with the **"HFSF2026 (shared env)"** kernel (JupyterLab or VS Code on S3DF).
   On [S3DF OnDemand](https://s3df.slac.stanford.edu/ondemand), start a Jupyter session with the Jupyter Instance
   *Custom Conda Environment...* and the command `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`.
   Both notebooks run on a CPU in a few minutes; for bigger models, request a GPU on a SLURM partition such as `ampere`.

Useful environment variables: `HFSF_SAMPLE=ttbar` (notebook 01 on $t\bar{t}$ instead of VBF), `N_EVENTS`
(number of events in notebook 01; maximum number of jets in notebook 02, split evenly over the input files),
`HFSF_PLOT_DIR` (where figures are written; default `plots/` in the working directory, i.e. `notebooks/plots/`, which
is ignored by git), `HFSF_THREADS` (CPU threads for PyTorch, default 4).

## Data

The data are on S3DF under `/sdf/data/atlas/g/HFSWorkshop/data/` (`$HFSF_DATA`, set by `setup.sh`). Both formats are
documented in [hfsf2026/datasets](https://github.com/hfsf2026/datasets) (`docs/superntuple.md`, `docs/foundation_h5.md`).

| Notebook | Sample | Path (under `$HFSF_DATA`) |
|---|---|---|
| 01 | SuperNtuple VBF $H\to ZZ\to 4\nu$, $\langle\mu\rangle=200$ (100-event test file, default) | `superntuple/vbf/` |
| 01 | SuperNtuple $t\bar{t}$, $\langle\mu\rangle=200$ (`HFSF_SAMPLE=ttbar`; one file, the first 2000 events by default) | `superntuple/ttbar/` |
| 02 | Foundation H5, mc21 dijets JZ1-JZ3, $\langle\mu\rangle=200$ | `foundation_h5/mc21mu200/JZ{1,2,3}/` |

The SuperNtuple has the full event (reco and truth vertices, tracks with their vertex link, jets with their ghost
tracks); the foundation H5 files have one row per jet with a `vertices` group: PV0 plus every vertex the jet's ghost
tracks are attached to by the track-to-vertex association (TTVA), at most 10 per jet, with the jet's track
$p_\mathrm{T}$ sum at each of them.

## Notebooks

| Notebook | Content |
|---|---|
| [`01_vertices_and_association.ipynb`](notebooks/01_vertices_and_association.ipynb) | Reco vertices; how often PV0 is the HS vertex, HS-vertex rank and top-$k$ efficiency; per-jet track-$p_\mathrm{T}$ fraction per vertex (association matrix); baseline "largest fraction" association for HS jets. |
| [`02_vertex_candidate_scorer.ipynb`](notebooks/02_vertex_candidate_scorer.ipynb) | Per-candidate MLP scorer with a masked softmax over each jet's vertex candidates, compared with PV0 / largest jet-track $p_\mathrm{T}$ / largest $\Sigma p_\mathrm{T}^2$, for events with a correct and a wrong PV0. |

Project-specific helpers are in `mvja_utils.py`, shared helpers in `common.py` (identical in all HFSF2026 repositories;
the reference copy is maintained in [hfsf2026/datasets](https://github.com/hfsf2026/datasets)).

## Conventions & pitfalls

* **PV0 is not always the HS vertex.** `RecoVtx_isHS` only flags PV0 (it is not truth-matched), and `RecoVtx_isPU`
  has a known bug (it accumulates across events): do not use it. Find the HS vertex with `common.hs_vertex_index`
  (SuperNtuple) or `truthHS_closestVtxRank` (H5).
* **Do not drop the events with a wrong PV0.** Most jet studies require `truthHS_closestVtxRank == 0` to trust the
  HS/PU labels; for MVJA the events with a wrong PV0 are the signal. Always show results separately for correct and
  wrong PV0.
* **Tracks are the link between jets and vertices, with gaps:** many tracks are in no vertex
  (`Track_recoVtx_idx = -1`; the vertex fit only uses tracks with $p_\mathrm{T} > 0.9$ GeV), jets beyond the tracker
  ($|\eta| > 4$) have (almost) no tracks, and the H5 candidate list holds at most 10 vertices (PV0 itself can be
  missing). A few mis-measured tracks have TeV-scale $p_\mathrm{T}$: drop or clip them.
* **The two formats link tracks to vertices differently:** the SuperNtuple `Track_recoVtx_idx` is the vertex with the
  largest fit weight (-1 if the track is in no vertex fit), while the H5 `vertices` group and the track `vtxRank` use
  the TTVA, which attaches almost every track to some vertex. Per-vertex track fractions differ between the two.
* **Truth only for labels and evaluation:** `TruthVtx_*`, `*_truthHSJet_idx`, `isJvtHS`, `truthHS_*`, `dzTruthHS`
  are never model inputs (`common.assert_no_truth`). Split by event number (`common.split_by_event_number`); in the
  H5 files `eventNumber` repeats between JZ slices, so use `event_id` to group jets into events.
* Units: SuperNtuple in GeV and mm; foundation H5 in MeV and mm (`load_h5` converts energies and momenta to GeV by
  default, `gev=True`); the vertex `sumPt2` is already in GeV$^2$.

## Next steps / ideas

* **Event-level association:** a transformer over jets, vertices and tracks (e.g. cross-attention between jets and
  vertex candidates) that associates all jets of an event at once, so that the HS jets can agree on one vertex.
* **Keep $k$ hard-vertex candidates** (start with two): recovered HS jets and events with a wrong PV0 versus the
  rate of pile-up jets inside the kept set; find the optimal number of candidates.
* **Associate pile-up jets with pile-up vertices**, not only HS jets with the HS vertex: efficiency and purity per vertex.
* **VBF and forward jets:** extend beyond $|\eta| = 2.5$ (ITk reaches $|\eta| = 4$) and test on the VBF sample;
  for $|\eta| > 4$ only indirect (kinematic or timing) association is possible.
* **Vertex timing (HGTD)** to separate vertices that are close in $z$.
* Benchmarks from the project page: performance vs jet $p_\mathrm{T}$ and $\eta$, pile-up, number of candidates,
  vertex separation $|\Delta z|$ and relative activity $\Sigma p_\mathrm{T}^2(\mathrm{PV0}) / \Sigma p_\mathrm{T}^2(\mathrm{HS})$.

## Reference outputs (executed examples)

Executed copies of the notebooks, with all printed outputs and figures, are on S3DF in
`/sdf/data/atlas/g/HFSWorkshop/examples/mvja/`: open the `.ipynb` files (read-only) in Jupyter, or the `.html` files in a browser.
The individual figures are in `/sdf/data/atlas/g/HFSWorkshop/plots/mvja/`. All were produced with the default settings,
except notebook 01 run on $t\bar{t}$ (`HFSF_SAMPLE=ttbar`): `01_vertices_and_association_ttbar`, with its figures in the
`ttbar/` sub-folder of the plots directory.
These outputs are **ATLAS internal**: look at them on S3DF, do not post them publicly, and never commit plots, data or
notebook outputs to this public repository (`nbstripout --install` takes care of the outputs).
