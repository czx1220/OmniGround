#!/usr/bin/env python3
"""
GT-aligned overlay of internal attention vs prediction (paper Figure 2).

Sidesteps the divergence metric entirely: for every sample the GT interval is mapped
to a common axis (offset from GT center, GT width = 1), the attention distribution and
the predicted interval are placed on that axis, and everything is averaged. The result
shows directly that the attention mass sits nearer the GT than the prediction does,
without any choice of sigma / JS / W1.

The prediction is projected as a flat box over [pred_start, pred_end] so no smoothing
assumption is baked in. By default only samples the model does NOT already ground well
(IoU <= --iou_max) are kept, which is where the gap matters.

Usage:
    python scripts/analysis/plot_gt_aligned_gap.py \
        --dir results/analysis/base_500 \
        --layer 27 --out results/analysis/fig2_base.png
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'axes.spines.top': False,
    'axes.spines.right': False,
    'savefig.bbox': 'tight',
})

ATTN_COLOR = '#e74c3c'   # internal attention
PRED_COLOR = '#3498db'   # generated prediction


def temporal_dist_at_layer(attn, T, spatial, layer, drop_sink=1):
    L, H, Q, K = attn.shape
    if K != T * spatial or not (0 <= layer < L):
        return None
    a = attn[layer].float().reshape(H, Q, T, spatial)
    d = a.sum(dim=-1).mean(dim=(0, 1))
    if drop_sink > 0:
        d[:drop_sink] = 0.0
    d = d / d.sum().clamp(min=1e-8)
    return d.numpy()


def gt_aligned_hist(dist, gt_s, gt_e, dur, n_bins, offset_range):
    """Map a [T] distribution (uniform over time) to GT-normalized offset bins."""
    T = len(dist)
    centers = (np.arange(T) + 0.5) * (dur / T)
    w = max(gt_e - gt_s, 1e-6)
    c = (gt_s + gt_e) / 2.0
    off = (centers - c) / w
    edges = np.linspace(offset_range[0], offset_range[1], n_bins + 1)
    hist, _ = np.histogram(off, bins=edges, weights=dist)
    s = hist.sum()
    return hist / s if s > 0 else hist


def pred_box_hist(pred_s, pred_e, gt_s, gt_e, n_bins, offset_range):
    """Uniform (box) mass over the predicted interval on the GT-normalized axis."""
    w = max(gt_e - gt_s, 1e-6)
    c = (gt_s + gt_e) / 2.0
    lo, hi = (pred_s - c) / w, (pred_e - c) / w
    edges = np.linspace(offset_range[0], offset_range[1], n_bins + 1)
    area = np.zeros(n_bins)
    width = edges[1] - edges[0]
    for b in range(n_bins):
        a, bb = edges[b], edges[b + 1]
        ov = max(0.0, min(hi, bb) - max(lo, a))
        area[b] = ov / width
    s = area.sum()
    return area / s if s > 0 else area


def iou_1d(s, e, gs, ge):
    inter = max(0.0, min(e, ge) - max(s, gs))
    union = (e - s) + (ge - gs) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--layer', type=int, default=27)
    ap.add_argument('--n_bins', type=int, default=100)
    ap.add_argument('--offset_range', type=float, nargs=2, default=[-5.0, 5.0])
    ap.add_argument('--iou_max', type=float, default=0.5,
                    help='Keep only samples with pred IoU <= this (0.5 = paper Figure 2)')
    ap.add_argument('--drop_sink', type=int, default=1)
    ap.add_argument('--out', default='fig_gt_aligned_gap.png')
    args = ap.parse_args()

    ddir = Path(args.dir)
    meta = json.loads((ddir / 'metadata.json').read_text())
    sdir = ddir / 'samples'

    attn_hists, pred_hists = [], []
    for m in meta:
        if m.get('pred_start') is None or m.get('pred_end') is None:
            continue
        gs, ge = float(m['gt_start']), float(m['gt_end'])
        ps, pe = float(m['pred_start']), float(m['pred_end'])
        iou = m.get('pred_iou')
        iou = iou_1d(ps, pe, gs, ge) if iou is None else float(iou)
        if iou > args.iou_max:
            continue
        pt_path = sdir / Path(m['pt_file']).name
        if not pt_path.exists():
            continue
        pt = torch.load(pt_path, map_location='cpu', weights_only=True)
        attn = pt['attn_lasttoken_to_video']
        T = int(m['video_grid_thw'][0])
        spatial = (m['video_grid_thw'][1] // 2) * (m['video_grid_thw'][2] // 2)
        dur = float(m['duration'])
        dist = temporal_dist_at_layer(attn, T, spatial, args.layer, args.drop_sink)
        if dist is None:
            continue
        attn_hists.append(gt_aligned_hist(dist, gs, ge, dur, args.n_bins, args.offset_range))
        pred_hists.append(pred_box_hist(ps, pe, gs, ge, args.n_bins, args.offset_range))

    if not attn_hists:
        print('No usable samples.')
        return

    attn_mean = np.mean(attn_hists, axis=0)
    pred_mean = np.mean(pred_hists, axis=0)
    edges = np.linspace(args.offset_range[0], args.offset_range[1], args.n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axvspan(-0.5, 0.5, color='#2ecc71', alpha=0.15, label='GT event')
    ax.plot(centers, attn_mean, color=ATTN_COLOR, lw=2.0, label='Internal attention')
    ax.plot(centers, pred_mean, color=PRED_COLOR, lw=2.0, label='Generated prediction')
    ax.set_xlim(*args.offset_range)
    ax.set_xlabel('Offset from GT center (GT width = 1)')
    ax.set_ylabel('Mean distribution mass')
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f'n={len(attn_hists)}  layer={args.layer}  pred IoU<= {args.iou_max}',
                 fontsize=9)
    fig.savefig(args.out, dpi=200)
    print(f'Saved {args.out}  (n={len(attn_hists)})')


if __name__ == '__main__':
    main()
