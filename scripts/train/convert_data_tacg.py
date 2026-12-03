"""
TACG 训练数据准备：合并 AVID TVG + LongVALE TVG，添加 tccg_meta。

- LongVALE TVG: prompt 已含 duration，直接解析
- AVID TVG: 用 ffprobe 获取 duration，插入 prompt

tccg_meta 包含:
  - gt_start_sec: GT 起始时间（秒）
  - gt_end_sec: GT 结束时间（秒）
  - duration: 视频总时长（秒）

用法:
    python scripts/sft/convert_data_tacg.py \
        --avid_tvg data/sft/v2_longvale_selfupdate/avid_tvg.jsonl \
        --longvale_tvg data/sft/v2_longvale_selfupdate/longvale_tvg.jsonl \
        --output data/sft/tacg_v1/tacg_train.jsonl \
        --workers 32
"""

import argparse
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

_FFPROBE_DIR = '<USER_ROOT>/project/AVID_bench/my_tools'
if _FFPROBE_DIR not in os.environ.get('PATH', ''):
    os.environ['PATH'] = _FFPROBE_DIR + ':' + os.environ.get('PATH', '')
from pathlib import Path

_DURATION_RE = re.compile(r'(?:video|Video)\s+is\s+(\d+\.?\d*)\s+seconds?\s+long', re.IGNORECASE)
_RESPONSE_RE = re.compile(r'\[\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\]')


def get_video_duration(video_path):
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', video_path],
            capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except Exception:
        return 0


def add_duration_to_avid_prompt(user_content, duration):
    return user_content.replace(
        "Locate the time segment",
        f"The video is {duration:.1f} seconds long. Locate the time segment",
        1,
    )


def parse_gt_from_response(response_text):
    m = _RESPONSE_RE.search(response_text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None, None


def parse_duration_from_prompt(user_content):
    m = _DURATION_RE.search(user_content)
    if m:
        return float(m.group(1))
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--avid_tvg", required=True)
    parser.add_argument("--longvale_tvg", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # LongVALE: 直接复制（已有 duration）
    longvale_samples = []
    with open(args.longvale_tvg) as f:
        for line in f:
            longvale_samples.append(json.loads(line))
    print(f"LongVALE TVG: {len(longvale_samples)}")

    # AVID: 需要获取 duration
    avid_samples = []
    with open(args.avid_tvg) as f:
        for line in f:
            avid_samples.append(json.loads(line))
    print(f"AVID TVG: {len(avid_samples)}")

    # 收集所有不重复的视频路径
    video_paths = list({s['videos'][0] for s in avid_samples})
    print(f"Unique AVID videos: {len(video_paths)}")

    # 并行获取 duration
    print("Getting video durations...")
    duration_map = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(get_video_duration, vp): vp for vp in video_paths}
        done = 0
        for future in as_completed(futures):
            vp = futures[future]
            duration_map[vp] = future.result()
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(video_paths)}")

    failed = sum(1 for d in duration_map.values() if d <= 0)
    print(f"Duration done. Failed: {failed}/{len(video_paths)}")

    # 写出
    avid_ok, avid_skip = 0, 0
    longvale_ok, longvale_skip = 0, 0

    with open(args.output, "w") as f:
        # AVID: 加 duration + tccg_meta
        for s in avid_samples:
            vp = s['videos'][0]
            dur = duration_map.get(vp, 0)
            if dur <= 0:
                avid_skip += 1
                continue

            user_content = s['messages'][0]['content']
            new_user = add_duration_to_avid_prompt(user_content, dur)
            s['messages'][0]['content'] = new_user

            assistant_content = s['messages'][1]['content']
            gt_start, gt_end = parse_gt_from_response(assistant_content)
            if gt_start is None:
                avid_skip += 1
                continue

            s['tccg_meta'] = {
                'gt_start_sec': gt_start,
                'gt_end_sec': gt_end,
                'duration': round(dur, 2),
            }
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            avid_ok += 1

        # LongVALE: 解析 duration + tccg_meta
        for s in longvale_samples:
            user_content = s['messages'][0]['content']
            dur = parse_duration_from_prompt(user_content)
            if dur is None or dur <= 0:
                longvale_skip += 1
                continue

            assistant_content = s['messages'][1]['content']
            gt_start, gt_end = parse_gt_from_response(assistant_content)
            if gt_start is None:
                longvale_skip += 1
                continue

            s['tccg_meta'] = {
                'gt_start_sec': gt_start,
                'gt_end_sec': gt_end,
                'duration': round(dur, 2),
            }
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            longvale_ok += 1

    total = avid_ok + longvale_ok
    print(f"\nOutput: {args.output}")
    print(f"  AVID: {avid_ok} (skip {avid_skip})")
    print(f"  LongVALE: {longvale_ok} (skip {longvale_skip})")
    print(f"  Total: {total}")


if __name__ == "__main__":
    main()
