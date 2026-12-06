"""Project-specific helpers for the MVJA (multi-vertex jet association) starter notebooks.

SuperNtuple (notebook 01)
    jet_truth_labels() ..... HS / in-time PU / out-of-time PU / stochastic category of every reco jet (display and
                             evaluation only)
    ghost_track_table() .... one row per (jet, ghost track): the track's vertex (Track_recoVtx_idx) and pT
    jet_vertex_table() ..... one row per jet: track-pT fraction per vertex (JVF generalised to every vertex)
    pick() ................. per-event element of a jagged array (e.g. the z of the HS vertex)

Foundation H5 (notebook 02)
    hs_candidate_index() ... which entry of a jet's ``vertices`` list is the truth hard-scatter vertex (label)
    baseline_choices() ..... simple reconstruction-level rules to pick a vertex candidate

Statistics and plots (both notebooks)
    binned_fraction() ...... efficiency-like fraction in bins, with binomial uncertainties
    binned_mean() .......... mean and its standard error in bins
    accuracy() ............. fraction of correct choices with a binomial uncertainty
    plot_association_matrix() heat map of a (jets x vertices) matrix

Everything that uses truth information is only meant for labels and evaluation, never as a model input.
"""
from __future__ import annotations

import awkward as ak
import numpy as np
import pandas as pd

import common as C

JET = "AntiKt4EMPFlowJets"
LABEL_NAMES = ["HS", "IT-PU", "OOT-PU", "stochastic"]  # index = category code of jet_truth_labels()


# =============================================================================
# SuperNtuple
# =============================================================================
def _flat(arr) -> np.ndarray:
    return ak.to_numpy(ak.flatten(arr, axis=None))


def pick(arr: ak.Array, idx) -> np.ndarray:
    """``arr[i][idx[i]]`` for every event i (NaN where idx[i] < 0), e.g. the z of the HS vertex."""
    idx = np.asarray(idx, dtype=np.int64)
    n = ak.to_numpy(ak.num(arr, axis=1))
    offset = np.concatenate([[0], np.cumsum(n)[:-1]])
    ok = (idx >= 0) & (idx < n)
    out = np.full(len(idx), np.nan)
    out[ok] = _flat(arr).astype(float)[offset[ok] + idx[ok]]
    return out


def jet_truth_labels(events: ak.Array, jet: str = JET, hs_truth_pt_min: float = 10.0) -> ak.Array:
    """Truth category of every reco jet from the dR < 0.3 truth-jet links (display / evaluation only).

    0 = HS (linked ``TruthHSJet`` with pT > ``hs_truth_pt_min`` GeV), 1 = in-time pile-up (``TruthITPUJet``),
    2 = out-of-time pile-up (``TruthOOTPUJet``), 3 = stochastic (no truth-jet link); checked in this order.
    The standard pile-up labels in the datasets docs also require no HS truth jet within dR < 0.6:
    this simplified version skips that isolation, which is fine for displays.
    Needs: <jet>_truthHSJet_idx, <jet>_truthITPUJet_idx, <jet>_truthOOTPUJet_idx, TruthHSJet_pt.
    """
    hs_idx = events[f"{jet}_truthHSJet_idx"]
    truth_pt = ak.fill_none(ak.pad_none(events.TruthHSJet_pt, 1), -1.0)  # >= 1 entry per event for the lookup
    matched_pt = ak.where(hs_idx >= 0, truth_pt[ak.where(hs_idx >= 0, hs_idx, 0)], -1.0)
    is_hs = matched_pt > hs_truth_pt_min
    is_it = events[f"{jet}_truthITPUJet_idx"] >= 0
    is_oot = events[f"{jet}_truthOOTPUJet_idx"] >= 0
    return ak.where(is_hs, 0, ak.where(is_it, 1, ak.where(is_oot, 2, 3)))


def ghost_track_table(events: ak.Array, jet: str = JET) -> pd.DataFrame:
    """One row per (jet, ghost track) with columns event, jet, jet_pt, track, vtx (= Track_recoVtx_idx, -1 if the
    track is in no vertex) and pt [GeV]. ``<jet>_ghostTrack_idx`` indexes the ``Track_*`` arrays of the same event;
    ``C.gather`` follows these nested links (plain awkward indexing does not work for them).
    Needs: <jet>_ghostTrack_idx, <jet>_pt, Track_recoVtx_idx, Track_pt."""
    gidx = events[f"{jet}_ghostTrack_idx"]
    n_jets = ak.to_numpy(ak.num(gidx, axis=1))
    n_trk = _flat(ak.num(gidx, axis=2))  # ghost tracks per jet (all jets of all events)
    return pd.DataFrame({
        "event": np.repeat(np.repeat(np.arange(len(events)), n_jets), n_trk),
        "jet": np.repeat(_flat(ak.local_index(gidx, axis=1)), n_trk),
        "jet_pt": np.repeat(_flat(events[f"{jet}_pt"]), n_trk),
        "track": _flat(gidx).astype(np.int64),
        "vtx": _flat(C.gather(events.Track_recoVtx_idx, gidx, fill=-1)).astype(np.int64),
        "pt": _flat(C.gather(events.Track_pt, gidx)).astype(np.float64),
    })


def jet_vertex_table(events: ak.Array, k_max: int = 5, jet: str = JET, hs_truth_pt_min: float = 10.0,
                     max_trk_pt_frac: float | None = 2.0) -> pd.DataFrame:
    """One row per reco jet with its kinematics, truth category and track-pT fraction per reconstructed vertex.

        f(jet, v) = sum pT(ghost tracks of the jet with Track_recoVtx_idx == v) / sum pT(all ghost tracks of the jet)

    i.e. a JVF generalised to every vertex. The foundation H5 ``vertices.jetSumPtFrac`` is the same idea, but it links
    tracks to vertices with the jet track-to-vertex association (TTVA), which attaches almost every track to some
    vertex, whereas Track_recoVtx_idx is -1 for the many tracks that are in no vertex fit.
    Ghost tracks with pT > ``max_trk_pt_frac`` x jet pT are dropped: a few mis-measured tracks have TeV-scale pT.
    Columns: event, jet, pt, eta, phi, label (see ``jet_truth_labels``), n_trk, n_trk_vtx (ghost tracks in a vertex),
    sum_trk_pt, f_0 ... f_{k_max-1} (vertices 0 .. k_max-1 by sum pT^2, 0 = PV0), f_other (all other vertices),
    f_none (tracks in no vertex), best_vtx (vertex with the largest f, -1 if no ghost track is in a vertex), best_f.
    """
    n_jets = ak.to_numpy(ak.num(events[f"{jet}_pt"], axis=1))
    out = pd.DataFrame({
        "event": np.repeat(np.arange(len(events)), n_jets),
        "jet": _flat(ak.local_index(events[f"{jet}_pt"], axis=1)),
        "pt": _flat(events[f"{jet}_pt"]), "eta": _flat(events[f"{jet}_eta"]), "phi": _flat(events[f"{jet}_phi"]),
        "label": _flat(jet_truth_labels(events, jet, hs_truth_pt_min)),
    })
    trk = ghost_track_table(events, jet)
    if max_trk_pt_frac is not None:
        trk = trk[trk.pt <= max_trk_pt_frac * trk.jet_pt]
    key = ["event", "jet"]
    trk = trk.assign(in_vtx=trk.vtx >= 0)
    per_jet = trk.groupby(key).agg(n_trk=("pt", "size"), n_trk_vtx=("in_vtx", "sum"), sum_trk_pt=("pt", "sum"))
    # pT sum per (jet, vertex); "none" collects the tracks without a vertex
    in_vtx = trk[trk.vtx >= 0]
    per_vtx = in_vtx.groupby(key + ["vtx"]).pt.sum().reset_index()
    for k in range(k_max):
        per_jet[f"f_{k}"] = per_vtx[per_vtx.vtx == k].set_index(key).pt
    per_jet["f_other"] = per_vtx[per_vtx.vtx >= k_max].groupby(key).pt.sum()
    per_jet["f_none"] = trk[trk.vtx < 0].groupby(key).pt.sum()
    fcols = [f"f_{k}" for k in range(k_max)] + ["f_other", "f_none"]
    per_jet[fcols] = per_jet[fcols].fillna(0.0).div(per_jet.sum_trk_pt, axis=0)
    best = per_vtx.loc[per_vtx.groupby(key).pt.idxmax()].set_index(key)
    per_jet["best_vtx"] = best.vtx
    per_jet["best_f"] = best.pt / per_jet.sum_trk_pt
    out = out.merge(per_jet.reset_index(), on=key, how="left")
    out[["n_trk", "n_trk_vtx"]] = out[["n_trk", "n_trk_vtx"]].fillna(0).astype(int)
    out["best_vtx"] = out.best_vtx.fillna(-1).astype(int)
    return out.fillna({"sum_trk_pt": 0.0, "best_f": 0.0})


def plot_association_matrix(ax, matrix, row_labels, col_labels, vmax: float = 1.0, cmap: str = "viridis",
                            cbar_label: str = "", annotate: bool = True, fmt: str = "{:.2f}"):
    """Heat map of a (rows x columns) matrix with labelled ticks. With ``annotate``, the value is written in every
    cell above 0.005; NaN cells stay empty."""
    import matplotlib.pyplot as plt

    m = np.asarray(matrix, dtype=float)
    im = ax.imshow(m, cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(m.shape[1]), labels=col_labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(m.shape[0]), labels=row_labels)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", top=False, right=False)
    if annotate:
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if np.isfinite(m[i, j]) and m[i, j] > 0.005:
                    ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize="small",
                            color="black" if m[i, j] > 0.6 * vmax else "white")
    cb = plt.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(cbar_label)
    return im


# =============================================================================
# Foundation H5
# =============================================================================
def hs_candidate_index(jets: pd.DataFrame, vertices: dict, max_dz: float = 0.1) -> np.ndarray:
    """Position of the truth hard-scatter vertex in every jet's ``vertices`` list (the training label).

    The HS vertex is the reco vertex closest in z to the truth HS vertex (``truthHS_closestVtxRank``), required to be
    within ``max_dz`` mm (``truthHS_closestVtxAbsDz``, same convention as ``common.hs_vertex_index``).
    Returns -1 if the HS vertex is not among the jet's candidates or no reco vertex is close enough.
    Truth information: use only for labels and evaluation.
    """
    rank = jets["truthHS_closestVtxRank"].to_numpy()
    close = jets["truthHS_closestVtxAbsDz"].to_numpy() < max_dz
    match = vertices["valid"] & (vertices["rank"] == rank[:, None]) & close[:, None]
    return np.where(match.any(axis=1), np.argmax(match, axis=1), -1)


def baseline_choices(vertices: dict) -> dict:
    """Candidate picked by simple reconstruction-level rules (-1 = the rule finds no candidate).

    * "PV0": the PV0 candidate (conventional choice; -1 if PV0 is not in the jet's list)
    * "largest jet-track pT": the vertex with the largest pT sum of the jet's tracks (entry 0: the list is sorted by it)
    * "largest sum pT^2": the candidate with the largest vertex sum pT^2 (= lowest event-wide rank)
    """
    valid = vertices["valid"]
    is_pv0 = valid & (vertices["isPV0"] == 1)
    rank = np.where(valid, vertices["rank"], np.iinfo(np.int32).max)
    return {
        "PV0": np.where(is_pv0.any(axis=1), np.argmax(is_pv0, axis=1), -1),
        "largest jet-track pT": np.where(valid[:, 0], 0, -1),
        "largest sum pT^2": np.where(valid.any(axis=1), np.argmin(rank, axis=1), -1),
    }


def binned_fraction(x, passed, bins, min_count: int = 1):
    """Fraction of entries with ``passed`` in bins of ``x``, with binomial uncertainties.
    Returns (bin centres, fraction, uncertainty, counts); bins with fewer than ``min_count`` entries are NaN."""
    x, passed, bins = np.asarray(x, dtype=float), np.asarray(passed, dtype=bool), np.asarray(bins, dtype=float)
    which = np.digitize(x, bins) - 1
    n = np.bincount(which[(which >= 0) & (which < len(bins) - 1)], minlength=len(bins) - 1)
    k = np.bincount(which[(which >= 0) & (which < len(bins) - 1) & passed], minlength=len(bins) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(n >= max(min_count, 1), k / n, np.nan)
        err = np.sqrt(frac * (1 - frac) / n)
    return 0.5 * (bins[1:] + bins[:-1]), frac, err, n


def binned_mean(x, y, bins, min_count: int = 1):
    """Mean of ``y`` in bins of ``x`` and its standard error (non-finite ``y`` are ignored).
    Returns (bin centres, mean, error, counts); bins with fewer than max(``min_count``, 2) entries are NaN."""
    x, y, bins = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(bins, dtype=float)
    which = np.digitize(x, bins) - 1
    nb = len(bins) - 1
    mean, err, n = np.full(nb, np.nan), np.full(nb, np.nan), np.zeros(nb, dtype=int)
    for b in range(nb):
        yb = y[(which == b) & np.isfinite(y)]
        n[b] = len(yb)
        if len(yb) >= max(min_count, 2):
            mean[b], err[b] = yb.mean(), yb.std(ddof=1) / np.sqrt(len(yb))
    return 0.5 * (bins[1:] + bins[:-1]), mean, err, n


def accuracy(choice, label, mask=None, min_count: int = 1):
    """Fraction of jets with choice == label (among ``mask``) and its binomial uncertainty.
    Returns (fraction, uncertainty, number of jets); fraction and uncertainty are NaN for fewer than ``min_count`` jets."""
    choice, label = np.asarray(choice), np.asarray(label)
    mask = np.ones(len(label), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    if n < max(min_count, 1):
        return np.nan, np.nan, n
    eff = float(np.mean(choice[mask] == label[mask]))
    return eff, float(np.sqrt(eff * (1 - eff) / n)), n
