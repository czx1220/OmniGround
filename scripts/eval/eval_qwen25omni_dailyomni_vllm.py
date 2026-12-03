#!/usr/bin/env python3
"""
Qwen2.5-Omni 评测 Daily-Omni Benchmark (vLLM 版本)
参考官方 vLLM 推理示例: examples/offline_inference/qwen2_5_omni/only_thinker.py

用法:
    python eval_qwen25omni_dailyomni_vllm.py                # 全量
    python eval_qwen25omni_dailyomni_vllm.py --limit 5      # 跑5条测试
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
    """从视频中提取音频，返回 numpy 数组"""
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
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-Omni on Daily-Omni (vLLM)")
    parser.add_argument('--model_path', type=str,
                        default='<MODEL_PATH>')
    parser.add_argument('--qa_json', type=str,
                        default='<DATA_ROOT>/Daily-Omni/qa.json')
    parser.add_argument('--video_dir', type=str,
                        default='<DATA_ROOT>/Daily-Omni/Videos')
    parser.add_argument('--output_dir', type=str,
                        default='<PROJECT_ROOT>/results/qwen25omni/dailyomni')
    parser.add_argument('--max_new_tokens', type=int, default=128)
    parser.add_argument('--limit', type=int, default=None, help='限制处理的 QA 数量（调试用）')
    parser.add_argument('--tp', type=int, default=1, help='Tensor parallel size')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    return parser.parse_args()


def build_prompt(question, choices):
    choices_text = "\n".join(choices)
    return (
        f"{question}\n"
        f"{choices_text}\n"
        f"Answer with the option letter from the given choices directly."
    )


def extract_answer(output):
    output = output.strip()
    if output in ('A', 'B', 'C', 'D'):
        return output
    m = re.search(r'\b([A-D])\b', output)
    if m:
        return m.group(1)
    return ""


def main():
    args = parse_args()

    with open(args.qa_json, 'r') as f:
        qa_list = json.load(f)
    print(f"Loaded {len(qa_list)} QA entries from Daily-Omni")

    if args.limit:
        qa_list = qa_list[:args.limit]
        print(f"Limited to {len(qa_list)} entries")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    summary_file = output_dir / "summary.json"

    # 断点续跑
    done_keys = set()
    if results_file.exists():
        with open(results_file, 'r') as f:
            for line in f:
                r = json.loads(line)
                done_keys.add(r['key'])
        print(f"Found {len(done_keys)} existing results, will skip them")

    remaining = []
    for i, qa in enumerate(qa_list):
        key = f"{qa['video_id']}_{i}"
        if key not in done_keys:
            remaining.append((i, qa, key))

    # 加载模型
    print(f"Loading model from {args.model_path} with vLLM (tp={args.tp})...")
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        limit_mm_per_prompt={"audio": 1, "video": 1},
    )
    print("Model loaded!")

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
    )

    results_fp = open(results_file, 'a')
    total, correct = 0, 0
    start_time = time.time()

    default_system = (
        "You are Qwen, a virtual human developed by the Qwen Team, Alibaba "
        "Group, capable of perceiving auditory and visual inputs, as well as "
        "generating text and speech."
    )

    for idx, (i, qa, key) in enumerate(remaining):
        video_id = qa['video_id']
        video_path = os.path.join(args.video_dir, video_id, f"{video_id}_video.mp4")

        if not os.path.exists(video_path):
            print(f"[{idx+1}/{len(remaining)}] ERROR: Video not found: {video_path}")
            pred, raw_output = "", ""
        else:
            try:
                text = build_prompt(qa['Question'], qa['Choice'])

                video_frames = load_video_frames(video_path, fps=2.0, max_frames=120)
                audio_data = load_audio_from_video(video_path, sampling_rate=16000)

                prompt = (
                    f"<|im_start|>system\n{default_system}<|im_end|>\n"
                    "<|im_start|>user\n<|vision_bos|><|VIDEO|><|vision_eos|>"
                    f"{text}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )

                inputs = {
                    "prompt": prompt,
                    "multi_modal_data": {
                        "video": video_frames,
                        "audio": audio_data,
                    },
                    "mm_processor_kwargs": {
                        "use_audio_in_video": True,
                            "max_pixels": 50176,
                    },
                }

                outputs = llm.generate(inputs, sampling_params=sampling_params)
                raw_output = outputs[0].outputs[0].text.strip()
                pred = extract_answer(raw_output)
            except Exception as e:
                print(f"[{idx+1}/{len(remaining)}] EXCEPTION: {e}")
                pred, raw_output = "", str(e)

        gt = qa['Answer']
        is_correct = (pred == gt)
        total += 1
        if is_correct:
            correct += 1

        result = {
            "key": key,
            "video_id": qa['video_id'],
            "type": qa['Type'],
            "video_duration": qa.get('video_duration', ''),
            "question": qa['Question'],
            "gt_answer": gt,
            "pred_answer": pred,
            "raw_output": raw_output,
            "correct": is_correct,
        }
        results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
        results_fp.flush()

        elapsed = time.time() - start_time
        avg_time = elapsed / total
        remaining_count = len(remaining) - idx - 1
        eta = avg_time * remaining_count
        status = "O" if is_correct else "X"
        print(f"[{idx+1}/{len(remaining)}] {status} pred={pred} gt={gt} "
              f"acc={correct/total:.1%} "
              f"ETA={eta/60:.0f}min "
              f"| {qa['Type'][:20]} | {raw_output[:60]}")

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

    total_all = len(all_results)
    correct_all = sum(1 for r in all_results if r['correct'])

    type_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in all_results:
        type_stats[r['type']]["total"] += 1
        if r['correct']:
            type_stats[r['type']]["correct"] += 1

    dur_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in all_results:
        dur_stats[r.get('video_duration', 'unknown')]["total"] += 1
        if r['correct']:
            dur_stats[r.get('video_duration', 'unknown')]["correct"] += 1

    model_name = Path(args.model_path).name
    summary = {
        "model": model_name,
        "engine": "vLLM",
        "benchmark": "Daily-Omni",
        "total": total_all,
        "correct": correct_all,
        "accuracy": correct_all / total_all if total_all > 0 else 0,
        "by_type": {
            t: {
                "total": s["total"],
                "correct": s["correct"],
                "accuracy": s["correct"] / s["total"] if s["total"] > 0 else 0,
            }
            for t, s in sorted(type_stats.items())
        },
        "by_duration": {
            d: {
                "total": s["total"],
                "correct": s["correct"],
                "accuracy": s["correct"] / s["total"] if s["total"] > 0 else 0,
            }
            for d, s in sorted(dur_stats.items())
        },
    }

    with open(summary_file, 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Daily-Omni Evaluation Results ({model_name}, vLLM)")
    print(f"{'='*60}")
    print(f"Overall: {correct_all}/{total_all} = {summary['accuracy']:.1%}")
    print(f"\nBy Type:")
    for t, s in sorted(summary['by_type'].items()):
        print(f"  {t:25s}: {s['correct']:3d}/{s['total']:3d} = {s['accuracy']:.1%}")
    print(f"\nBy Duration:")
    for d, s in sorted(summary['by_duration'].items()):
        print(f"  {d:10s}: {s['correct']:3d}/{s['total']:3d} = {s['accuracy']:.1%}")
    print(f"\nResults: {results_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    main()
    os._exit(0)
