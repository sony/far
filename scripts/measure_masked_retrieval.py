"""Measure how often FAR's retriever returns frames that `context_mask` hides.

Rolls FAR (pnp_cl retriever) along AI2-THOR v3 test clips with a fraction of the
retrievable history hidden through `thor_rollout.exclude_from_pool` (which clears
`ctx_mask`, the path every memory honours as padding), records the frames the
retriever hands the generator at every step, and counts how many of them were
hidden. With a correct mask the count is exactly zero.

    python scripts/measure_masked_retrieval.py                    # 10 clips, hide 50% of the pool
    python scripts/measure_masked_retrieval.py --clips 341 350 --hide 0.3 --max-steps 60
    python scripts/measure_masked_retrieval.py --hide 0            # sanity: nothing hidden -> 0 by construction

Hidden frames are drawn uniformly at random (seeded per clip) from the retrievable
pool, so most chunks are partly hidden, the case the chunk-level mask missed.
Needs the checkpoint and the clips on disk (scripts/download_release.py); one GPU.
Prints per-clip and total counts; `--out` also writes them as JSON.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

CORPUS, GROUP, STEP = "ai2thor_v3", "ai2thor_v3_latent", "0700000"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="far_multicue", help="checkpoint bundle under models/ai2thor_v3 (default far_multicue)")
    ap.add_argument("--clips", type=int, nargs="+", default=None, help="test clip indices (default: the first --n-clips on disk)")
    ap.add_argument("--n-clips", type=int, default=10)
    ap.add_argument("--hide", type=float, default=0.5, help="fraction of the retrievable pool to hide (default 0.5)")
    ap.add_argument("--max-steps", type=int, default=40, help="generation steps per clip (default 40)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="torch device (default: $FAR_DEVICE or cuda:0)")
    ap.add_argument("--out", default=None, help="optional JSON file for the counts")
    a = ap.parse_args()

    from far.constants import ROOT, MODELS_ROOT
    os.chdir(ROOT)
    import torch
    from far.analysis import thor_rollout as R
    device = a.device or os.environ.get("FAR_DEVICE", "cuda:0")
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        sys.exit("needs a CUDA GPU (the rollout samples the diffusion generator at every step)")

    test_ids = json.load(open(os.path.join("results", "indices", CORPUS, f"{GROUP}_test.json")))["sample_ids"]
    have = [i for i, e in enumerate(test_ids) if os.path.isfile(os.path.join("datasets", CORPUS, "latent", e, "latents.npy"))]
    clips = a.clips if a.clips is not None else have[: a.n_clips]
    missing = [c for c in clips if c not in have]
    if missing:
        sys.exit(f"clips not on disk: {missing}. On disk: {have}")

    models, data_cfg = R.build_models({"FAR": (os.path.join(MODELS_ROOT, CORPUS, a.arm), STEP)}, device)
    dataset, spec, stats_np, _ = R.build_dataset(data_cfg, GROUP, 1000)
    R.install_eval_knobs(models, data_cfg, "ddim", 20, 10, 12)

    rows, t0 = [], time.time()
    for clip in clips:
        ep = R.load_episode(dataset, clip, 0)
        R.apply_window(ep, spec, 0, "exploration", 1, a.max_steps)
        idx, mask = np.asarray(ep["ctx_idx"]), np.asarray(ep["ctx_mask"], dtype=bool)
        pool = np.flatnonzero(mask[:-1])                                  # retrievable frames (the tail is the current frame)
        rng = np.random.default_rng(a.seed + clip)
        hide = np.sort(rng.choice(pool, size=int(round(a.hide * len(pool))), replace=False))
        if len(hide):
            R.exclude_from_pool(ep, spec, window=[(int(idx[p]), int(idx[p]) + 1) for p in hide], verbose=False)
        assert not np.asarray(ep["ctx_mask"])[hide].any()
        hidden_frames = set(int(f) for f in idx[hide])

        torch.manual_seed(a.seed)
        _, _, pick_times, _ = R.rollout(models["FAR"], "FAR", ep, spec, stats_np, device, sampler="ddim", seed=a.seed)
        origin = int(idx[0])
        picks = [(origin + np.round(np.asarray(t) * spec.fps)).astype(int) for t in pick_times]
        n_hidden = [sum(int(f) in hidden_frames for f in p) for p in picks]
        row = dict(clip=clip, episode=ep["video_id"], pool=int(len(pool)), hidden=int(len(hide)), steps=len(picks),
                   picks=int(sum(len(p) for p in picks)), hidden_picks=int(sum(n_hidden)),
                   steps_with_hidden=int(sum(n > 0 for n in n_hidden)))
        rows.append(row)
        print(f"clip {clip:4d}: hid {row['hidden']}/{row['pool']} pool frames | {row['hidden_picks']}/{row['picks']} "
              f"returned frames were hidden | {row['steps_with_hidden']}/{row['steps']} steps saw >= 1 hidden frame",
              flush=True)

    tot = {k: sum(r[k] for r in rows) for k in ("steps", "picks", "hidden_picks", "steps_with_hidden")}
    print(f"\nTOTAL over {len(rows)} clips (hide {a.hide:.0%}): {tot['hidden_picks']}/{tot['picks']} returned frames "
          f"were hidden ({tot['hidden_picks'] / max(tot['picks'], 1):.1%}); {tot['steps_with_hidden']}/{tot['steps']} "
          f"steps saw >= 1 hidden frame ({tot['steps_with_hidden'] / max(tot['steps'], 1):.1%}). "
          f"A correct mask gives 0. [{(time.time() - t0) / 60:.1f} min]")
    if a.out:
        json.dump(dict(args=vars(a), clips=rows, total=tot), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
