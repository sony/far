"""Regression tests: `PnPRetrieval` must honour `context_mask` per FRAME.

Before the fix the mask was applied per CHUNK only: a chunk stayed eligible
when any of its frames was valid, the chunk score was the max over ALL its
frames (masked ones included), and the representative frame inside a chosen
chunk was an argmax that ignored the mask. A masked frame sharing a chunk with
one valid frame could therefore lift that chunk's rank and then be returned.

Pure-tensor tests on a tiny randomly-initialised retriever; no data or
checkpoint needed. Plain asserts — runs under pytest or directly:

    python tests/test_pnp_mask.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from far.memories.pnp_cl import PnPRetrieval, QueryViT   # noqa: E402

SCORINGS = ("visual", "visual+meta", "visual+meta_z", "abl+visual+meta_z", "meta")
KEY_DIM = 16


def _tiny_pnp(scoring="visual", chunk=4, num_sets=1, seed=0):
    torch.manual_seed(seed)
    qv = QueryViT(img_height=32, img_width=32, patch_size=8, in_chans=4, embed_dim=32, depth=1,
                  num_heads=4, action_dim=5, key_dim=KEY_DIM)
    mem = PnPRetrieval(chunk_size=chunk, query_vit=qv, num_sets=num_sets, scoring=scoring,
                       metadata_hidden=32, metadata_layers=2, stride_to_seconds=1.0, encoder_mode="frozen")
    if mem.meta_scorer is not None:                       # the scorer's last layer is zero-init: make it non-trivial
        with torch.no_grad():
            mem.meta_scorer.mlp[-1].weight.normal_(std=0.5)
    return mem.eval()


def _inputs(B=1, T=13, G=1, seed=0):
    """Random context whose times are the frame indices, so a returned time
    identifies the returned frame exactly."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return dict(context_frames=r(B, T, 4, 32, 32), context_poses=r(B, T, 5) * 0.1,
                context_times=torch.arange(T, dtype=torch.float32).expand(B, T).clone(),
                action=r(B, G, 5) * 0.1, stride=torch.rand(B, G, generator=g) * 3,
                context_keys=r(B, T, KEY_DIM))


def _query(mem, kw):
    """The (B, G, key_dim) query exactly as `forward` builds it (frozen encoder, no adapter)."""
    B, G = kw["action"].shape[:2]
    cur = kw["context_frames"][:, -1].unsqueeze(1).expand(B, G, *kw["context_frames"].shape[2:])
    with torch.no_grad():
        q = mem._encode(cur.reshape(B * G, *cur.shape[2:]), kw["action"].reshape(B * G, -1),
                        kw["stride"].reshape(B * G))
    return q.reshape(B, G, -1)


def _returned(out):
    """Frame indices returned (all goals, all sets) as a (B, -1) long tensor."""
    t = out[2]
    return t.reshape(t.shape[0], -1).round().long()


def test_masked_frame_cannot_rank_or_represent_a_chunk():
    """Hand-built pool: 3 chunks of 4 frames. Frame 6 (chunk 1) matches the
    query perfectly but is MASKED; the rest of chunk 1 is anti-aligned; frame 1
    (chunk 0) is the best VALID frame. The retriever must return frame 1.
    The old code returned frame 6: it lifted chunk 1 to the top AND was picked
    as chunk 1's representative."""
    mem = _tiny_pnp("visual")
    kw = _inputs(T=13)
    q = F.normalize(_query(mem, kw)[0, 0], dim=-1)
    g = torch.Generator().manual_seed(1)
    orth = F.normalize(torch.randn(12, KEY_DIM, generator=g), dim=-1)
    orth = F.normalize(orth - (orth @ q)[:, None] * q, dim=-1)           # orthogonal to the query: cosine 0
    keys = orth.clone()
    keys[1] = F.normalize(0.6 * q + 0.8 * orth[1], dim=-1)               # best valid frame: cosine 0.6
    keys[4:8] = -q                                                       # chunk 1 anti-aligned ...
    keys[6] = q                                                          # ... except the masked perfect match
    kw["context_keys"] = torch.cat([keys, q[None]])[None]
    mask = torch.ones(1, 13, dtype=torch.bool)
    mask[0, 6] = False
    with torch.no_grad():
        out = mem(**kw, context_mask=mask, num_memories=1)
    got = int(_returned(out)[0, 0])
    assert got != 6, "masked frame 6 was returned (mask leak)"
    assert got == 1, f"expected the best valid frame 1, got {got}"
    print("  hand-built pool: masked perfect match ignored, best valid frame returned")


def test_valid_neighbour_beats_masked_representative():
    """When the winning chunk holds both a masked best frame and a valid
    runner-up, the valid runner-up is the representative."""
    mem = _tiny_pnp("visual")
    kw = _inputs(T=13)
    q = F.normalize(_query(mem, kw)[0, 0], dim=-1)
    g = torch.Generator().manual_seed(2)
    orth = F.normalize(torch.randn(12, KEY_DIM, generator=g), dim=-1)
    orth = F.normalize(orth - (orth @ q)[:, None] * q, dim=-1)
    keys = orth.clone()
    keys[9] = q                                                          # masked
    keys[10] = F.normalize(0.9 * q + 0.44 * orth[10], dim=-1)            # valid, same chunk, best valid overall
    kw["context_keys"] = torch.cat([keys, q[None]])[None]
    mask = torch.ones(1, 13, dtype=torch.bool)
    mask[0, 9] = False
    with torch.no_grad():
        out = mem(**kw, context_mask=mask, num_memories=1)
    assert int(_returned(out)[0, 0]) == 10, f"expected frame 10, got {int(_returned(out)[0, 0])}"
    print("  representative: valid neighbour chosen over the masked best frame")


def test_no_masked_frame_returned_random():
    """Every scoring mode, random pools and random masks hiding ~half of the
    frames (enough valid chunks remain, so no fallback): no returned frame is
    masked, for any goal or set."""
    n = 0
    for scoring in SCORINGS:
        mem = _tiny_pnp(scoring, chunk=4, num_sets=2)
        for seed in range(20):
            kw = _inputs(B=2, T=41, G=2, seed=seed)                      # 40 past frames = 10 chunks
            g = torch.Generator().manual_seed(100 + seed)
            mask = torch.rand(2, 41, generator=g) > 0.5
            mask[:, -1] = True
            mask[:, :-1].view(2, 10, 4)[:, :, 0] = True                  # every chunk keeps >= 1 valid frame
            with torch.no_grad():
                out = mem(**kw, context_mask=mask, num_memories=3)
            ret = _returned(out)
            ok = torch.gather(mask, 1, ret)
            assert ok.all(), f"{scoring} seed {seed}: returned masked frames {ret[~ok].tolist()}"
            assert torch.isfinite(out[3]).all(), f"{scoring} seed {seed}: non-finite set scores"
            n += ret.numel()
    print(f"  random pools, {len(SCORINGS)} scoring modes: 0 masked frames in {n} returned")


def test_unmasked_is_unchanged():
    """With nothing masked the fix is a no-op: an all-True mask gives exactly
    the same outputs as no mask at all."""
    for scoring in SCORINGS:
        mem = _tiny_pnp(scoring, chunk=4, num_sets=2)
        for seed in range(5):
            kw = _inputs(B=2, T=41, G=2, seed=seed)
            with torch.no_grad():
                a = mem(**kw, context_mask=None, num_memories=3)
                b = mem(**kw, context_mask=torch.ones(2, 41, dtype=torch.bool), num_memories=3)
            for x, y in zip(a, b):
                assert torch.equal(x, y), f"{scoring} seed {seed}: all-True mask changed the output"
    print("  all-True mask == no mask, bit for bit")


def test_left_padding_and_fallback_stay_finite():
    """Left-padding (the sampler's short-clip case) is never returned while
    enough valid chunks exist, and when too few valid chunks remain (the
    allow-all fallback) the set scores stay finite (no -inf sums / NaN)."""
    mem = _tiny_pnp("visual+meta_z", chunk=4, num_sets=2)
    kw = _inputs(B=1, T=41, G=1, seed=3)
    mask = torch.ones(1, 41, dtype=torch.bool)
    mask[0, :18] = False                                                 # 4.5 chunks of padding: chunk 4 is partial
    with torch.no_grad():
        out = mem(**kw, context_mask=mask, num_memories=2)
    ret = _returned(out)
    assert (ret >= 18).all(), f"padding frames returned: {ret.tolist()}"
    mask = torch.zeros(1, 41, dtype=torch.bool)
    mask[0, -1] = True
    mask[0, 38] = True                                                   # only ONE valid chunk, M = 2 -> fallback
    with torch.no_grad():
        out = mem(**kw, context_mask=mask, num_memories=2)
    assert torch.isfinite(out[3]).all() and torch.isfinite(out[4]).all(), "fallback produced non-finite scores"
    print("  left padding never returned; fallback finite")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        print(f"[{t.__name__}]")
        try:
            t()
        except Exception as e:
            import traceback
            failed += 1; print(f"  FAIL: {type(e).__name__}: {e}"); traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
