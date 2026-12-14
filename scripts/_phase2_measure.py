"""Phase-2 measurements on smoke-v7-final checkpoint over window-pack val.

M1: median signed error (pred-gold) per boundary on raw outputs + word MAE.
M3: decode A/B legacy-vs-package on the same raw outputs (first N windows).
M2 (seam): needs full-track encode; approximated here by comparing each
window's raw errors by distance-to-window-edge (window edges are where
chunked-encode seams land at serve time).
"""
import sys, json, time
sys.path.insert(0, "src")
import numpy as np, torch
from pathlib import Path
from vey_lrc.model.trainer import load_checkpoint, select_device, _batch_to_device
from vey_lrc.model.decoder import decode_alignments
from vey_lrc.model.tokenizer import MultilingualLyricTokenizer
from vey_lrc.window_pack import WindowPack

CKPT = Path("data/checkpoints/smoke-v7-final/best.pt")
PACK = Path("data/window_pack/vey-lrc-v1-12s8")
N_TRACKS = 24
device = select_device("auto")
print("device:", device, flush=True)
try:
    model, mcfg, meta = load_checkpoint(CKPT, device=device)
except RuntimeError as _e:
    # Pre-bundle checkpoint vs bundle-constructed modules: load non-strict.
    print("strict load failed (pre-bundle ckpt), retrying non-strict:", str(_e).splitlines()[0][:120], flush=True)
    from vey_lrc.model.trainer import _plain_model_state
    from vey_lrc.model.network import ModelConfig, VeyLrcAligner
    from safetensors.torch import load_file as _st_load
    _st = _plain_model_state(_st_load("data/checkpoints/smoke-v7-final/best.safetensors"))
    import torch as _t
    _meta = _t.load("data/checkpoints/smoke-v7-final/best.meta.pt", map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(_meta.get("model_config"))
    model = VeyLrcAligner(mcfg).to(device)
    _missing, _unexpected = model.load_state_dict(_st, strict=False)
    print("missing:", _missing, "unexpected:", _unexpected, flush=True)
    meta = _meta
    # zero-init the new patch heads/conf path equivalence: separate heads are zero-init already
model.eval()
print("cfg bundle flags:", {k: getattr(mcfg, k, None) for k in
      ("use_track_norm","concat_full_stem","affinity_shared_proj","decode_use_v7_frame_onset","decode_soft_blend","decode_adaptive_dp_pad")}, flush=True)
pack = WindowPack.open(PACK)
assert pack is not None
tok = MultilingualLyricTokenizer(max_word_bytes=mcfg.max_word_bytes)

def run_batch(batch):
    with torch.no_grad():
        return model(**{k: batch[k] for k in ("mel","rms","mel_mask","language_ids","word_bytes","word_byte_mask",
            "word_mask","word_script","word_line_idx","line_mask","word_syllables","word_agent",
            "gold_line_start","gold_line_end","gold_line_has_timing") if k in batch})

sign_s, sign_e, abs_e = [], [], []
edge_err, mid_err = [], []
ab = {"legacy": [], "package": []}
t0 = time.time()
nwin = 0
tracks = pack.tracks("val")[:N_TRACKS]
for entries in tracks:
    for ent in entries[:8]:
        raw = pack._read_window(ent)
        npb = WindowPack._collate_windows([raw])
        batch = _batch_to_device(npb, device)
        out = run_batch(batch)
        gs = np.asarray(npb["word_start"][0], dtype=np.float64)
        ge = np.asarray(npb["word_end"][0], dtype=np.float64)
        valid = np.asarray(npb["word_has_timing"][0]).astype(bool) & np.asarray(npb["word_mask"][0]).astype(bool)
        ps = out["pred_word_start"][0].detach().cpu().numpy().astype(np.float64)
        pe = out["pred_word_end"][0].detach().cpu().numpy().astype(np.float64)
        if valid.any():
            sign_s.extend((ps[valid]-gs[valid]).tolist())
            sign_e.extend((pe[valid]-ge[valid]).tolist())
            abs_e.extend((0.5*(np.abs(ps[valid]-gs[valid])+np.abs(pe[valid]-ge[valid]))*1000).tolist())
            dur = float(np.asarray(npb["mel_mask"][0]).sum())*0.01
            near_edge = valid & ((gs < float(ent.start_sec)+1.0) | (ge > float(ent.end_sec)-1.0))
            mid = valid & ~near_edge
            if near_edge.any():
                edge_err.extend((0.5*(np.abs(ps[near_edge]-gs[near_edge])+np.abs(pe[near_edge]-ge[near_edge]))*1000).tolist())
            if mid.any():
                mid_err.extend((0.5*(np.abs(ps[mid]-gs[mid])+np.abs(pe[mid]-ge[mid]))*1000).tolist())
        nwin += 1

def stats(a):
    a = np.asarray(a, dtype=np.float64)
    return {"n": int(a.size), "median": round(float(np.median(a)),2) if a.size else None,
            "mean": round(float(np.mean(a)),2) if a.size else None,
            "p90": round(float(np.percentile(a,90)),2) if a.size else None}
print(json.dumps({
  "windows": nwin, "elapsed_s": round(time.time()-t0,1),
  "signed_start_ms": stats(np.array(sign_s)*1000),
  "signed_end_ms": stats(np.array(sign_e)*1000),
  "word_abs_ms": stats(abs_e),
  "edge_abs_ms": stats(edge_err),
  "mid_abs_ms": stats(mid_err),
}, indent=1))

# M3 decode A/B on a few windows (full decoder path)
for entries in tracks[:4]:
    for ent in entries[:2]:
        raw = pack._read_window(ent)
        npb = WindowPack._collate_windows([raw])
        batch = _batch_to_device(npb, device)
        out = run_batch(batch)
        out_np = {k: v.detach().cpu().numpy() for k,v in out.items()}
        # rebuild tokenized from pack row (reuse eval harness helper)
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location("ea", "scripts/eval_alignment.py")
        _ea = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_ea)
        _tokenized_from_pack_row = _ea._tokenized_from_pack_row
        tk, idx, _ = _tokenized_from_pack_row(npb, 0)
        gs = np.asarray(npb["word_start"][0],dtype=np.float64); ge = np.asarray(npb["word_end"][0],dtype=np.float64)
        valid = np.asarray(npb["word_has_timing"][0]).astype(bool) & np.asarray(npb["word_mask"][0]).astype(bool)
        for name, kw in (("legacy", {}), ("package", dict(use_v7_frame_onset=True, soft_blend=True, adaptive_dp_pad=True))):
            doc, _ = decode_alignments(out_np, tk, mode="line2word", frame_seconds=0.01, audio_duration=float(ent.end_sec), **kw)
            words = doc.lines[0].children if doc.lines else []
            errs = []
            for wi, w in enumerate(words):
                if wi < len(gs) and valid[wi] and w.start is not None:
                    errs.append(0.5*(abs(w.start-gs[wi])+abs(w.end-ge[wi]))*1000)
            ab[name].extend(errs)
print(json.dumps({"decode_AB_word_abs_ms": {k: stats(v) for k,v in ab.items()}}, indent=1))
