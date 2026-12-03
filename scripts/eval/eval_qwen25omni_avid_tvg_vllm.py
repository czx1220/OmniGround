#!/usr/bin/env python3
"""
Qwen2.5-Omni 评测 AVID TVG (vLLM 版本)
任务：给定视频和不一致描述，定位不一致发生的时间段

用法:
    python eval_qwen25omni_avid_tvg_vllm.py                # 全量
    python eval_qwen25omni_avid_tvg_vllm.py --limit 5      # 跑5条测试
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

os.environ["PATH"] = '<USER_ROOT>/project/AVID_bench/my_tools:' + os.environ.get('PATH', '')

from vllm import LLM, SamplingParams


# 不一致类型的详细解释
INCONSISTENCY_TYPE_DESC = {
    "EMOTION_MISMATCH": "Emotion mismatch - the emotional tone of background music conflicts with the visual mood (e.g., sad music with happy scenes, or joyful music with somber visuals)",
    "BACKGROUND_SOUND": "Background sound conflict - environmental sounds that don't match the visual scene (e.g., ocean waves in an indoor scene, traffic noise in a forest, rain sounds without visible rain)",
    "VOICE_IDENTITY": "Voice identity conflict - the speaker's voice doesn't match their visible appearance (e.g., male voice from a female speaker, child's voice from an adult, sudden voice change)",
    "LIP_SYNC": "Lip sync mismatch - the audio doesn't synchronize with the speaker's lip movements (e.g., TTS-generated voice that doesn't match mouth movements)",
    "SEMANTIC_DIVERGENCE": "Semantic divergence - the spoken content contradicts what's shown visually (e.g., narration describes a phone while video shows food, price mentioned differs from displayed price)",
    "BACKGROUND_CONFLICT": "Background audio conflict - background music or ambient sounds that contradict the scene context (e.g., bar music in an office setting, party sounds in a quiet library)",
    "TEMPORAL_SHIFT": "Temporal shift - audio leads or lags behind the video by a noticeable amount (e.g., seeing mouth move but hearing the sound 0.5-2 seconds later)",
    "VOLUME_FLUCTUATION": "Volume fluctuation - unnatural changes in audio volume that don't match visual movements (e.g., speaker standing still but voice sounds like moving closer/further)"
}


def load_video_frames(video_path, fps=2.0, max_frames=120, max_pixels=50176):
    """从视频采样帧（对齐 SFT 训练设置，缩放到 max_pixels 以内）"""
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
    """从视频中提取音频"""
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


def get_video_duration(video_path):
    """获取视频时长 (ffprobe)"""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', video_path],
            capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except Exception:
        return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-Omni on AVID TVG (vLLM)")
    parser.add_argument('--model_path', type=str,
                        default='<MODEL_PATH>')
    parser.add_argument('--qa_json', type=str,
                        default='<VIDEO_ROOT>/AVID/bench/qa/avid_tvg_test.json')
    parser.add_argument('--output_dir', type=str,
                        default='<PROJECT_ROOT>/results/qwen25omni/avid_tvg')
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--limit', type=int, default=None, help='限制处理的样本数量（调试用）')
    parser.add_argument('--tp', type=int, default=1, help='Tensor parallel size')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    return parser.parse_args()


def build_prompt(duration, inc_type, description):
    """构建 TVG 任务的 prompt"""
    type_desc = INCONSISTENCY_TYPE_DESC.get(inc_type, inc_type)

    return (
        f"The video is {duration:.1f} seconds long. "
        f"Locate the time segment where the following audio-visual inconsistency occurs.\n\n"
        f"**Inconsistency Type**: {inc_type}\n"
        f"**Type Definition**: {type_desc}\n\n"
        f"**Specific Description**: {description}\n\n"
        f"Respond with ONLY the time range in format: [start, end]\n"
        f"Example: [12.5, 28.3]"
    )


def extract_time_span(output, duration):
    """从模型输出中提取时间段"""
    output = output.strip()

    pattern = r'\[?\s*(\d+\.?\d*)\s*[,\s]+\s*(\d+\.?\d*)\s*\]?'
    match = re.search(pattern, output)

    if match:
        start = float(match.group(1))
        end = float(match.group(2))
        start = max(0, min(start, duration))
        end = max(0, min(end, duration))
        if start > end:
            start, end = end, start
        return start, end

    return None, None


def compute_iou(pred_start, pred_end, gt_start, gt_end):
    """计算两个时间段的 IoU"""
    if pred_start is None or pred_end is None:
        return 0.0

    inter_start = max(pred_start, gt_start)
    inter_end = min(pred_end, gt_end)

    if inter_start >= inter_end:
        return 0.0

    intersection = inter_end - inter_start
    union = (pred_end - pred_start) + (gt_end - gt_start) - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def main():
    args = parse_args()

    with open(args.qa_json, 'r') as f:
        samples = json.load(f)
    print(f"Loaded {len(samples)} TVG samples from AVID")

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
                done_keys.add(r['qa_id'])
        print(f"Found {len(done_keys)} existing results, will skip them")

    video_groups = OrderedDict()
    for sample in samples:
        if sample['qa_id'] not in done_keys:
            vid = sample['video_id']
            if vid not in video_groups:
                video_groups[vid] = []
            video_groups[vid].append(sample)

    total_remaining = sum(len(v) for v in video_groups.values())
    print(f"Remaining: {total_remaining} samples across {len(video_groups)} videos")

    if not total_remaining:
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

        def load_video_data(video_path):
            if not os.path.exists(video_path):
                return video_path, None, None, None, "Video not found"
            try:
                duration = get_video_duration(video_path)
                frames = load_video_frames(video_path, fps=2.0, max_frames=120)
                audio = load_audio_from_video(video_path, sampling_rate=16000)
                return video_path, duration, frames, audio, None
            except Exception as e:
                return video_path, None, None, None, str(e)

        video_ids_list = list(video_groups.keys())
        prefetch_depth = 4
        prefetch_executor = ThreadPoolExecutor(max_workers=prefetch_depth)

        prefetch_queue = deque()
        for i in range(min(prefetch_depth, len(video_ids_list))):
            vpath = video_groups[video_ids_list[i]][0]['video_path']
            prefetch_queue.append(prefetch_executor.submit(load_video_data, vpath))
        next_prefetch_idx = min(prefetch_depth, len(video_ids_list))

        for vid_idx, video_id in enumerate(video_ids_list):
            group = video_groups[video_id]

            future = prefetch_queue.popleft()
            queue_ready = sum(1 for f in prefetch_queue if f.done())
            queue_wait = not future.done()
            _, duration, video_frames, audio_data, load_error = future.result()

            if next_prefetch_idx < len(video_ids_list):
                vpath = video_groups[video_ids_list[next_prefetch_idx]][0]['video_path']
                prefetch_queue.append(prefetch_executor.submit(load_video_data, vpath))
                next_prefetch_idx += 1

            if load_error:
                print(f"[video {vid_idx+1}/{len(video_ids_list)}] LOAD ERROR: {load_error}")
                for sample in group:
                    gt = sample['ground_truth']
                    result = {
                        "qa_id": sample['qa_id'], "video_id": video_id,
                        "inconsistency_type": sample['inconsistency_type'],
                        "question": sample.get('question', ''),
                        "description": gt.get('description', ''),
                        "duration": 0,
                        "gt_start": gt['timestamp'][0], "gt_end": gt['timestamp'][1],
                        "pred_start": None, "pred_end": None, "iou": 0.0,
                        "raw_output": load_error,
                    }
                    results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                    processed += 1
                results_fp.flush()
                continue

            batch_inputs = []
            for sample in group:
                gt = sample['ground_truth']
                text = build_prompt(duration, gt['type'], gt['description'])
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
                print(f"[video {vid_idx+1}/{len(video_ids_list)}] BATCH ERROR: {e}")
                for sample in group:
                    gt = sample['ground_truth']
                    result = {
                        "qa_id": sample['qa_id'], "video_id": video_id,
                        "inconsistency_type": sample['inconsistency_type'],
                        "question": sample.get('question', ''),
                        "description": gt.get('description', ''),
                        "duration": duration,
                        "gt_start": gt['timestamp'][0], "gt_end": gt['timestamp'][1],
                        "pred_start": None, "pred_end": None, "iou": 0.0,
                        "raw_output": str(e),
                    }
                    results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                    processed += 1
                results_fp.flush()
                continue

            batch_ious = []
            for sample, output in zip(group, outputs):
                gt = sample['ground_truth']
                gt_start, gt_end = gt['timestamp']
                raw_output = output.outputs[0].text.strip()
                pred_start, pred_end = extract_time_span(raw_output, duration)
                iou = compute_iou(pred_start, pred_end, gt_start, gt_end)
                batch_ious.append(iou)
                result = {
                    "qa_id": sample['qa_id'], "video_id": video_id,
                    "inconsistency_type": sample['inconsistency_type'],
                    "question": sample.get('question', ''),
                    "description": gt.get('description', ''),
                    "duration": duration,
                    "gt_start": gt_start, "gt_end": gt_end,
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
            print(f"[video {vid_idx+1}/{len(video_ids_list)}] {video_id} "
                  f"batch={len(group)} mIoU={mean_batch_iou:.3f} "
                  f"done={processed}/{total_remaining} ETA={eta/60:.0f}min "
                  f"queue={queue_ready}/{len(prefetch_queue)}{' WAIT' if queue_wait else ''}")

        prefetch_executor.shutdown(wait=False)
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

    # 按不一致类型统计
    by_type = defaultdict(list)
    for r in all_results:
        by_type[r['inconsistency_type']].append(r['iou'])

    model_name = Path(args.model_path).name

    summary = {
        "model": model_name,
        "engine": "vLLM",
        "benchmark": "AVID-TVG",
        "total": total,
        "R@0.3": r_at_03,
        "R@0.5": r_at_05,
        "R@0.7": r_at_07,
        "mIoU": mean_iou,
        "by_type": {
            t: {
                "count": len(ious_list),
                "mIoU": sum(ious_list) / len(ious_list) if ious_list else 0,
                "R@0.5": sum(1 for iou in ious_list if iou >= 0.5) / len(ious_list) if ious_list else 0,
            }
            for t, ious_list in sorted(by_type.items())
        },
    }

    with open(summary_file, 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"AVID TVG Results ({model_name}, vLLM)")
    print(f"{'='*60}")
    print(f"Total: {total}")
    print(f"R@0.3: {r_at_03:.1%}")
    print(f"R@0.5: {r_at_05:.1%}")
    print(f"R@0.7: {r_at_07:.1%}")
    print(f"mIoU:  {mean_iou:.3f}")
    print(f"\nBy Inconsistency Type:")
    for t, stats in sorted(summary['by_type'].items()):
        print(f"  {t:25s}: mIoU={stats['mIoU']:.3f} R@0.5={stats['R@0.5']:.1%} ({stats['count']})")
    print(f"\nResults: {results_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    main()
    os._exit(0)
