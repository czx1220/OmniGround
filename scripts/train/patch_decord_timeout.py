#!/usr/bin/env python3
"""
Patch: 给 qwen_omni_utils 的 decord 视频解码加线程超时机制。

问题：decord 在多进程 dataloader (num_workers>0) 下，FFmpeg 内部多线程与多个 worker
     进程并发时会产生死锁，导致训练永久卡住（NCCL 同步超时）。

方案：将 decord 调用放到独立线程中执行，主线程等待 DECORD_TIMEOUT 秒（默认30s），
     超时则判定为死锁，抛出 TimeoutError 并 fallback 到 torchvision。
     泄漏的 daemon 线程会随 dataloader worker 进程退出自动清理。

环境变量：DECORD_TIMEOUT=30  可调整超时秒数
"""

import importlib
import inspect
import textwrap
import sys


def patch():
    try:
        import qwen_omni_utils.v2_5.vision_process as vp
    except ImportError:
        print("[PATCH decord_timeout] qwen_omni_utils not found, skip")
        return

    if hasattr(vp, '_decord_timeout_patched'):
        print("[PATCH decord_timeout] already patched, skip")
        return

    if not hasattr(vp, 'threading'):
        import threading
        vp.threading = threading

    original_fetch_video = vp.fetch_video

    def patched_fetch_video(ele, image_patch_size=14, return_video_sample_fps=False,
                            return_video_metadata=False):
        import os
        import threading

        image_factor = image_patch_size * vp.SPATIAL_MERGE_SIZE
        VIDEO_FRAME_MIN_PIXELS = vp.VIDEO_MIN_TOKEN_NUM * image_factor * image_factor
        VIDEO_FRAME_MAX_PIXELS = vp.VIDEO_MAX_TOKEN_NUM * image_factor * image_factor

        if isinstance(ele.get("video"), str):
            video_reader_backend = vp.get_video_reader_backend()
            DECORD_TIMEOUT = int(os.environ.get("DECORD_TIMEOUT", 30))
            try:
                if video_reader_backend == "decord":
                    result = [None]
                    exc = [None]
                    def _decord_worker():
                        try:
                            result[0] = vp.VIDEO_READER_BACKENDS["decord"](ele)
                        except Exception as e:
                            exc[0] = e
                    t = threading.Thread(target=_decord_worker, daemon=True)
                    t.start()
                    t.join(timeout=DECORD_TIMEOUT)
                    if t.is_alive():
                        raise TimeoutError(
                            f"decord hung for {DECORD_TIMEOUT}s on {ele.get('video', 'unknown')}")
                    if exc[0] is not None:
                        raise exc[0]
                    video, video_metadata, sample_fps = result[0]
                else:
                    video, video_metadata, sample_fps = vp.VIDEO_READER_BACKENDS[video_reader_backend](ele)
            except Exception as e:
                vp.logger.warning(
                    f"video_reader_backend {video_reader_backend} error, "
                    f"use torchvision as default, msg: {e}")
                video, video_metadata, sample_fps = vp.VIDEO_READER_BACKENDS["torchvision"](ele)
        else:
            return original_fetch_video(ele, image_patch_size, return_video_sample_fps,
                                        return_video_metadata)

        # 以下逻辑与原始 fetch_video 一致
        return original_fetch_video.__wrapped__(
            ele, video, video_metadata, sample_fps,
            image_factor, VIDEO_FRAME_MIN_PIXELS, VIDEO_FRAME_MAX_PIXELS,
            return_video_sample_fps, return_video_metadata
        ) if hasattr(original_fetch_video, '__wrapped__') else _post_process(
            ele, video, video_metadata, sample_fps,
            image_factor, VIDEO_FRAME_MIN_PIXELS, VIDEO_FRAME_MAX_PIXELS,
            return_video_sample_fps, return_video_metadata, vp
        )

    # 直接 patch 源码方式（更可靠）：修改 vision_process.py 文件
    _patch_source_file(vp)


def _patch_source_file(vp):
    """直接修改 vision_process.py 源文件，确保所有调用路径都走 patch 逻辑"""
    import os

    filepath = vp.__file__
    with open(filepath, 'r') as f:
        content = f.read()

    if '_decord_timeout_patched' in content:
        print("[PATCH decord_timeout] source already patched, skip")
        return

    # 1. 添加 threading import
    if 'import threading' not in content:
        content = content.replace(
            'from concurrent.futures import ThreadPoolExecutor',
            'import threading\nfrom concurrent.futures import ThreadPoolExecutor'
        )

    # 2. 替换 fetch_video 中的 decord 调用逻辑
    old_block = '''    if isinstance(ele["video"], str):
        video_reader_backend = get_video_reader_backend()
        try:
            video, video_metadata, sample_fps = VIDEO_READER_BACKENDS[video_reader_backend](ele)
        except Exception as e:
            logger.warning(f"video_reader_backend {video_reader_backend} error, use torchvision as default, msg: {e}")
            video, video_metadata, sample_fps = VIDEO_READER_BACKENDS["torchvision"](ele)'''

    new_block = '''    _decord_timeout_patched = True  # patch marker
    if isinstance(ele["video"], str):
        video_reader_backend = get_video_reader_backend()
        DECORD_TIMEOUT = int(os.environ.get("DECORD_TIMEOUT", 30))
        try:
            if video_reader_backend == "decord":
                result = [None]
                exc = [None]
                def _decord_worker():
                    try:
                        result[0] = VIDEO_READER_BACKENDS["decord"](ele)
                    except Exception as e:
                        exc[0] = e
                t = threading.Thread(target=_decord_worker, daemon=True)
                t.start()
                t.join(timeout=DECORD_TIMEOUT)
                if t.is_alive():
                    raise TimeoutError(f"decord hung for {DECORD_TIMEOUT}s on {ele.get('video', 'unknown')}")
                if exc[0] is not None:
                    raise exc[0]
                video, video_metadata, sample_fps = result[0]
            else:
                video, video_metadata, sample_fps = VIDEO_READER_BACKENDS[video_reader_backend](ele)
        except Exception as e:
            logger.warning(f"video_reader_backend {video_reader_backend} error, use torchvision as default, msg: {e}")
            video, video_metadata, sample_fps = VIDEO_READER_BACKENDS["torchvision"](ele)'''

    if old_block in content:
        content = content.replace(old_block, new_block)
        with open(filepath, 'w') as f:
            f.write(content)
        print(f"[PATCH decord_timeout] patched {filepath}")
    else:
        print(f"[PATCH decord_timeout] target code block not found (maybe already patched manually), skip")


if __name__ == '__main__':
    patch()
