#!/usr/bin/env python3
"""
Attention-vs-prediction gap statistics (paper Table 1).

Given the per-sample attention dumps from ``extract_prefill_attention.py``, compute
for each sample three temporal intervals and compare them by IoU against the GT:

    I_gt    : the annotated segment
    I_pred  : the model's generated timestamp
    I_att   : from the internal attention distribution p_att over the T time steps,
              the SHORTEST CONTIGUOUS WINDOW that covers `--topp` (default 50%) of
              the cumulative attention mass.

Reported per benchmark:
    * mIoU          = mean IoU(I_pred, I_gt)                 (the grounding accuracy)
    * Attn. wins†   = fraction of NON-TIED samples with IoU(I_att,I_gt) > IoU(I_pred,I_gt)

Tied samples (|IoU_att - IoU_pred| < --tie_eps) are excluded from the win rate, matching
the paper's "non-tied samples" definition.

The attention distribution is built exactly like the TCCG TAD path: spatial-mean over
heads and the query row, sum over the spatial grid inside each temporal step, using a
chosen layer interval; an attention-sink bin at t=0 is optionally zeroed.

Usage:
    python scripts/analysis/analyze_attention_gap.py \
        --dir results/analysis/base_500 \
        --layers 24 36 --topp 0.5 \
        --out results/analysis/base_500/gap.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def temporal_dist(attn, T, spatial, layers, drop_sink=1):
    """attn: [L,H,1,K] -> [T] normalized temporal distribution.

    Layers are normalized per-layer before averaging so high-mass layers do not
    dominate. ``drop_sink`` zeros the first N temporal bins (attention sink) then
    re-normalizes.
    """
    L, H, Q, K = attn.shape
    if K != T * spatial:
        return None
    a = attn.float().reshape(L, H, Q, T, spatial)
    per_layer = a.sum(dim=-1).mean(dim=(1, 2))              # [L, T]
    sel = per_layer[layers[0]:layers[1]]
    if sel.shape[0] == 0:
        return None
    sel = sel / sel.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    d = sel.mean(dim=0)
    if drop_sink > 0:
        d[:drop_sink] = 0.0
    d = d / d.sum().clamp(min=1e-8)
    return d.numpy()


def shortest_mass_interval(dist, dur, T, topp=0.5):
    """Shortest contiguous window covering >= `topp` of the mass -> (start_s, end_s)."""
    bd = dur / T
    best = None
    for i in range(T):
        cum = 0.0
        for j in range(i, T):
            cum += float(dist[j])
            if cum >= topp:
                w = j - i + 1
                if best is None or w < best[0]:
                    best = (w, i, j)
                break
    if best is None:
        return 0.0, dur
    _, i, j = best
    return i * bd, (j + 1) * bd


def iou_1d(s, e, gs, ge):
    inter = max(0.0, min(e, ge) - max(s, gs))
    union = (e - s) + (ge - gs) - inter
    return inter / union if union > 0 else 0.0


def shrink_interval(s, e, factor):
    """Center-preserving rescale; factor=0.5 halves the length."""
    c = (s + e) / 2.0
    half = (e - s) * factor / 2.0
    return c - half, c + half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True, help='Output dir from extract_prefill_attention.py')
    ap.add_argument('--layers', type=int, nargs=2, default=[24, 36],
                    help='Layer interval [start, end) used for the temporal dist')
    ap.add_argument('--topp', type=float, default=0.5, help='Cumulative-mass threshold')
    ap.add_argument('--drop_sink', type=int, default=1, help='Zero the first N temporal bins')
    ap.add_argument('--shrink', type=float, default=1.0,
                    help='Rescale the extracted interval length before IoU (1.0 = keep)')
    ap.add_argument('--tie_eps', type=float, default=1e-9)
    ap.add_argument('--out', default=None, help='Write summary JSON here (default <dir>/gap.json)')
    args = ap.parse_args()

    ddir = Path(args.dir)
    meta = json.loads((ddir / 'metadata.json').read_text())
    sdir = ddir / 'samples'
    print(f'data={args.dir}  n={len(meta)}  layers={args.layers}  topp={args.topp}')

    rows, skip = [], 0
    for m in meta:
        if m.get('pred_start') is None or m.get('pred_end') is None:
            skip += 1
            continue
        pt_path = sdir / Path(m['pt_file']).name
        if not pt_path.exists():
            skip += 1
            continue
        try:
            pt = torch.load(pt_path, map_location='cpu', weights_only=True)
            attn = pt['attn_lasttoken_to_video']
            T = int(m['video_grid_thw'][0])
            spatial = (m['video_grid_thw'][1] // 2) * (m['video_grid_thw'][2] // 2)
            dur = float(m['duration'])
            tad = temporal_dist(attn, T, spatial, args.layers, args.drop_sink)
            if tad is None or T < 4:
                skip += 1
                continue
            a_s, a_e = shortest_mass_interval(tad, dur, T, args.topp)
            if args.shrink != 1.0:
                a_s, a_e = shrink_interval(a_s, a_e, args.shrink)
            iou_att = iou_1d(a_s, a_e, float(m['gt_start']), float(m['gt_end']))
            if m.get('pred_iou') is not None:
                iou_pred = float(m['pred_iou'])
            else:
                iou_pred = iou_1d(float(m['pred_start']), float(m['pred_end']),
                                  float(m['gt_start']), float(m['gt_end']))
            rows.append(dict(
                qa_id=m['qa_id'], dur=dur,
                gt_s=float(m['gt_start']), gt_e=float(m['gt_end']),
                pred_s=float(m['pred_start']), pred_e=float(m['pred_end']),
                attn_s=a_s, attn_e=a_e,
                iou_pred=iou_pred, iou_attn=iou_att, gain=iou_att - iou_pred))
        except Exception as e:
            skip += 1
            if skip <= 5:
                print(f'  skip {m["qa_id"]}: {e}')

    n = len(rows)
    if n == 0:
        print(f'No valid samples (skipped {skip}).')
        return

    valid = [r for r in rows if abs(r['iou_attn'] - r['iou_pred']) > args.tie_eps]
    wins = sum(1 for r in valid if r['iou_attn'] > r['iou_pred'])
    mean_pred = float(np.mean([r['iou_pred'] for r in rows]))
    mean_attn = float(np.mean([r['iou_attn'] for r in rows]))
    mean_gain = float(np.mean([r['gain'] for r in rows]))

    print('=' * 64)
    print('Attention interval (shortest %.0f%%-mass window) vs prediction' % (args.topp * 100))
    print('=' * 64)
    print(f'  mean IoU(pred, GT)   = {mean_pred:.3f}   (mIoU)')
    print(f'  mean IoU(attn, GT)   = {mean_attn:.3f}')
    print(f'  mean gain (attn-pred)= {mean_gain:+.3f}')
    print(f'  Attn. wins (non-tied)= {wins}/{len(valid)} = '
          f'{wins/len(valid):.1%}' if valid else '  no non-tied samples')

    # Breakdown by prediction quality.
    def grp(x):
        return 'A_pred=0' if x == 0 else ('B_0~0.5' if x <= 0.5 else 'C_>0.5')
    print(f'\n  {"group":10s}{"n":>6s}{"IoU_pred":>10s}{"IoU_attn":>10s}{"win%":>8s}')
    for g in ['A_pred=0', 'B_0~0.5', 'C_>0.5']:
        s = [r for r in rows if grp(r['iou_pred']) == g]
        if not s:
            continue
        sv = [r for r in s if abs(r['iou_attn'] - r['iou_pred']) > args.tie_eps]
        wr = (sum(1 for r in sv if r['iou_attn'] > r['iou_pred']) / len(sv)) if sv else 0.0
        print(f'  {g:10s}{len(s):6d}{np.mean([r["iou_pred"] for r in s]):10.3f}'
              f'{np.mean([r["iou_attn"] for r in s]):10.3f}{wr:7.1%}')

    summary = dict(
        dir=args.dir, n=n, skipped=skip, topp=args.topp, layers=args.layers,
        drop_sink=args.drop_sink, shrink=args.shrink,
        non_tied=len(valid), attn_wins=wins,
        attn_wins_rate=(wins / len(valid)) if valid else None,
        mean_iou_pred=mean_pred, mean_iou_attn=mean_attn, mean_gain=mean_gain)
    out = Path(args.out) if args.out else ddir / 'gap.json'
    out.write_text(json.dumps(summary, indent=2))
    print(f'\nSummary -> {out}')


if __name__ == '__main__':
    main()
