#!/usr/bin/env python3
"""
Qwen2.5-Omni 评测 LongVALE Omni-TVG (vLLM 版本) - 单视频 batch 版本 (已验证跑通)
任务：给定视频和文本描述，预测事件发生的时间段

用法:
    python eval_qwen25omni_longvale_tvg_vllm_batch_v1.py                # 全量
    python eval_qwen25omni_longvale_tvg_vllm_batch_v1.py --limit 5      # 跑5条测试
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

os.environ["PATH"] = '<USER_ROOT>/project/AVID_bench/my_tools:' + os.environ.get('PATH', '')

from vllm import LLM, SamplingParams


def load_video_frames(video_path, fps=2.0, max_frames=120, max_pixels=50176):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid video: {video_path}")
    num_frames = int(total_frames / native_fps * fps)
    num_frames = max(num_frames, 4)
    if num_frames <= 20:
        step = native_fps / fps
        indices = [int(i * step) for i in range(num_frames) if int(i * step) < total_frames]
    else:
        num_frames = min(num_frames, max_frames, total_frames)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"No frames extracted: {video_path}")
    h, w = frames[0].shape[:2]
    if h * w > max_pixels:
        import math
        scale = math.sqrt(max_pixels / (h * w))
        new_h = max(int(h * scale / 28) * 28, 28)
        new_w = max(int(w * scale / 28) * 28, 28)
        frames = [cv2.resize(f, (new_w, new_h)) for f in frames]
    return np.array(frames)


def load_audio_from_video(video_path, sampling_rate=16000):
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run([
            'ffmpeg', '-y', '-i', video_path,
            '-vn', '-acodec', 'pcm_s16le', '-ar', str(sampling_rate), '-ac', '1',
            tmp_path
        ], capture_output=True, check=True)
        with wave.open(tmp_path, 'rb') as wf:
            n_frames = wf.getnframes()
            audio_bytes = wf.readframes(n_frames)
            audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return (audio, sampling_rate)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-Omni on LongVALE Omni-TVG (vLLM)")
    parser.add_argument('--model_path', type=str,
                        default='<MODEL_PATH>')
    parser.add_argument('--anno_json', type=str,
                        default='<VIDEO_ROOT>/LongVALE/longvale-annotations-eval.json')
    parser.add_argument('--video_dir', type=str,
                        default='<VIDEO_ROOT>/LongVALE/video_test_1171')
    parser.add_argument('--output_dir', type=str,
                        default='<PROJECT_ROOT>/results/qwen25omni/longvale_tvg')
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--tp', type=int, default=1)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    return parser.parse_args()


def load_longvale(anno_json):
    with open(anno_json, 'r') as f:
        data = json.load(f)
    samples = []
    for video_id, info in data.items():
        duration = info['duration']
        for i, (ts, sent) in enumerate(zip(info['timestamps'], info['sentences'])):
            samples.append({
                'video_id': video_id, 'event_idx': i, 'duration': duration,
                'gt_start': ts[0], 'gt_end': ts[1], 'sentence': sent,
            })
    return samples


def build_prompt(sentence, duration):
    return (
        f"The video is {duration:.1f} seconds long. "
        f"Given the following event description, predict the start and end time (in seconds) when this event occurs in the video.\n\n"
        f"Event description: {sentence}\n\n"
        f"Please respond with ONLY the start and end time in the format: [start, end]\n"
        f"For example: [12.5, 25.3]"
    )


def extract_time_span(output, duration):
    output = output.strip()
    pattern = r'\[?\s*(\d+\.?\d*)\s*[,\s]+\s*(\d+\.?\d*)\s*\]?'
    match = re.search(pattern, output)
    if match:
        start = max(0, min(float(match.group(1)), duration))
        end = max(0, min(float(match.group(2)), duration))
        if start > end:
            start, end = end, start
        return start, end
    return None, None


def compute_iou(pred_start, pred_end, gt_start, gt_end):
    if pred_start is None or pred_end is None:
        return 0.0
    inter_start = max(pred_start, gt_start)
    inter_end = min(pred_end, gt_end)
    if inter_start >= inter_end:
        return 0.0
    intersection = inter_end - inter_start
    union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
    return intersection / union if union > 0 else 0.0


def main():
    args = parse_args()
    samples = load_longvale(args.anno_json)
    print(f"Loaded {len(samples)} TVG samples from LongVALE")
    if args.limit:
        samples = samples[:args.limit]
        print(f"Limited to {len(samples)} samples")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    summary_file = output_dir / "summary.json"

    done_keys = set()
    if results_file.exists():
        with open(results_file, 'r') as f:
            for line in f:
                r = json.loads(line)
                done_keys.add(r['key'])
        print(f"Found {len(done_keys)} existing results, will skip them")

    from collections import OrderedDict
    video_groups = OrderedDict()
    for sample in samples:
        key = f"{sample['video_id']}_{sample['event_idx']}"
        if key not in done_keys:
            vid = sample['video_id']
            if vid not in video_groups:
                video_groups[vid] = []
            video_groups[vid].append((sample, key))

    total_remaining = sum(len(v) for v in video_groups.values())
    print(f"Remaining: {total_remaining} samples across {len(video_groups)} videos")

    if total_remaining == 0:
        print("All samples already processed!")
    else:
        print(f"Loading model from {args.model_path} with vLLM (tp={args.tp})...")
        llm = LLM(
            model=args.model_path,
            tensor_parallel_size=args.tp,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            limit_mm_per_prompt={"audio": 1, "video": 1},
        )
        print("Model loaded!")

        sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

        default_system = (
            "You are Qwen, a virtual human developed by the Qwen Team, Alibaba "
            "Group, capable of perceiving auditory and visual inputs, as well as "
            "generating text and speech."
        )

        results_fp = open(results_file, 'a')
        start_time = time.time()
        processed = 0

        for vid_idx, (video_id, group) in enumerate(video_groups.items()):
            video_path = os.path.join(args.video_dir, f"{video_id}.mp4")

            if not os.path.exists(video_path):
                print(f"[video {vid_idx+1}/{len(video_groups)}] ERROR: not found: {video_path}")
                for sample, key in group:
                    result = {
                        "key": key, "video_id": video_id,
                        "event_idx": sample['event_idx'], "duration": sample['duration'],
                        "sentence": sample['sentence'][:100],
                        "gt_start": sample['gt_start'], "gt_end": sample['gt_end'],
                        "pred_start": None, "pred_end": None, "iou": 0.0,
                        "raw_output": "Video not found",
                    }
                    results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                    processed += 1
                results_fp.flush()
                continue

            try:
                video_frames = load_video_frames(video_path, fps=2.0, max_frames=120)
                audio_data = load_audio_from_video(video_path, sampling_rate=16000)
            except Exception as e:
                print(f"[video {vid_idx+1}/{len(video_groups)}] LOAD ERROR: {e}")
                for sample, key in group:
                    result = {
                        "key": key, "video_id": video_id,
                        "event_idx": sample['event_idx'], "duration": sample['duration'],
                        "sentence": sample['sentence'][:100],
                        "gt_start": sample['gt_start'], "gt_end": sample['gt_end'],
                        "pred_start": None, "pred_end": None, "iou": 0.0,
                        "raw_output": str(e),
                    }
                    results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                    processed += 1
                results_fp.flush()
                continue

            batch_inputs = []
            for sample, key in group:
                text = build_prompt(sample['sentence'], sample['duration'])
                prompt = (
                    f"<|im_start|>system\n{default_system}<|im_end|>\n"
                    "<|im_start|>user\n<|vision_bos|><|VIDEO|><|vision_eos|>"
                    f"{text}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                batch_inputs.append({
                    "prompt": prompt,
                    "multi_modal_data": {
                        "video": video_frames,
                        "audio": audio_data,
                    },
                    "mm_processor_kwargs": {
                        "use_audio_in_video": True,
                        "max_pixels": 50176,
                    },
                })

            try:
                outputs = llm.generate(batch_inputs, sampling_params=sampling_params)
            except Exception as e:
                print(f"[video {vid_idx+1}/{len(video_groups)}] BATCH ERROR: {e}")
                for sample, key in group:
                    result = {
                        "key": key, "video_id": video_id,
                        "event_idx": sample['event_idx'], "duration": sample['duration'],
                        "sentence": sample['sentence'][:100],
                        "gt_start": sample['gt_start'], "gt_end": sample['gt_end'],
                        "pred_start": None, "pred_end": None, "iou": 0.0,
                        "raw_output": str(e),
                    }
                    results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                    processed += 1
                results_fp.flush()
                continue

            batch_ious = []
            for (sample, key), output in zip(group, outputs):
                raw_output = output.outputs[0].text.strip()
                pred_start, pred_end = extract_time_span(raw_output, sample['duration'])
                iou = compute_iou(pred_start, pred_end, sample['gt_start'], sample['gt_end'])
                batch_ious.append(iou)
                result = {
                    "key": key, "video_id": video_id,
                    "event_idx": sample['event_idx'], "duration": sample['duration'],
                    "sentence": sample['sentence'][:100],
                    "gt_start": sample['gt_start'], "gt_end": sample['gt_end'],
                    "pred_start": pred_start, "pred_end": pred_end,
                    "iou": iou, "raw_output": raw_output,
                }
                results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                processed += 1

            results_fp.flush()
            elapsed = time.time() - start_time
            avg_time = elapsed / processed
            eta = avg_time * (total_remaining - processed)
            mean_batch_iou = sum(batch_ious) / len(batch_ious) if batch_ious else 0
            print(f"[video {vid_idx+1}/{len(video_groups)}] {video_id} "
                  f"batch={len(group)} mIoU={mean_batch_iou:.3f} "
                  f"done={processed}/{total_remaining} ETA={eta/60:.0f}min")

        results_fp.close()

    # 汇总
    all_results = []
    with open(results_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                all_results.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    total = len(all_results)
    ious = [r['iou'] for r in all_results]
    r_at_03 = sum(1 for iou in ious if iou >= 0.3) / total if total > 0 else 0
    r_at_05 = sum(1 for iou in ious if iou >= 0.5) / total if total > 0 else 0
    r_at_07 = sum(1 for iou in ious if iou >= 0.7) / total if total > 0 else 0
    mean_iou = sum(ious) / total if total > 0 else 0

    model_name = Path(args.model_path).name
    summary = {
        "model": model_name, "engine": "vLLM", "benchmark": "LongVALE-TVG",
        "total": total, "R@0.3": r_at_03, "R@0.5": r_at_05, "R@0.7": r_at_07, "mIoU": mean_iou,
    }
    with open(summary_file, 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"LongVALE Omni-TVG Results ({model_name}, vLLM)")
    print(f"{'='*60}")
    print(f"Total: {total}")
    print(f"R@0.3: {r_at_03:.1%}")
    print(f"R@0.5: {r_at_05:.1%}")
    print(f"R@0.7: {r_at_07:.1%}")
    print(f"mIoU:  {mean_iou:.3f}")
    print(f"\nResults: {results_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    main()
    os._exit(0)
