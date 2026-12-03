#!/usr/bin/env python3
"""
Patch: 修复 vLLM Qwen3-Omni use_audio_in_video 缓存 bug

问题描述:
  与 Qwen2.5-Omni 相同的缓存 bug。vLLM 中 Qwen3-Omni 使用 use_audio_in_video=True 时，
  同一视频的第二次及后续推理会报错: "Failed to apply prompt replacement for mm_items['audio'][0]"

根因:
  qwen3_omni_moe_thinker.py 的 _maybe_apply_prompt_updates 方法中，
  use_audio_in_video 标志从 mm_kwargs['video'] 字典中读取。
  但 vLLM 的多模态缓存命中后，mm_kwargs['video'] 变为空字典 [{}]，
  导致 use_audio_in_video 检测失败。

修复:
  与 patch_vllm_audio_in_video.py 相同的策略：加 fallback 检测。

用法:
  python patch_vllm_qwen3_audio_in_video.py          # 应用 patch
  python patch_vllm_qwen3_audio_in_video.py --check   # 仅检查
  python patch_vllm_qwen3_audio_in_video.py --revert  # 恢复
"""

import argparse
import shutil
import sys
from pathlib import Path


def find_vllm_file():
    try:
        import vllm
        vllm_dir = Path(vllm.__file__).parent
        target = vllm_dir / "model_executor" / "models" / "qwen3_omni_moe_thinker.py"
        if target.exists():
            return target
    except ImportError:
        pass
    return None


ORIGINAL_BLOCK = """\
        use_audio_in_video = False
        if "video" in mm_kwargs:
            for item in mm_kwargs["video"]:
                if item and item["use_audio_in_video"].data:
                    use_audio_in_video = True
                else:
                    use_audio_in_video = False"""

PATCHED_BLOCK = """\
        use_audio_in_video = False
        if "video" in mm_kwargs:
            for item in mm_kwargs["video"]:
                if item and item.get("use_audio_in_video") is not None:
                    uav = item["use_audio_in_video"]
                    if hasattr(uav, 'data') and uav.data.numel() > 0:
                        use_audio_in_video = bool(uav.data.item())
                    elif isinstance(uav, bool):
                        use_audio_in_video = uav
                    break

        # Fallback: when mm_kwargs is cached (empty dict), detect via prompt
        if (not use_audio_in_video
                and "audio" in mm_prompt_updates
                and "video" in mm_kwargs):
            audio_target = mm_prompt_updates["audio"][0][0].target
            if isinstance(audio_target, list):
                audio_token_id = audio_target[0]
            else:
                audio_token_id = audio_target
            if audio_token_id not in prompt_ids:
                use_audio_in_video = True"""


def check_status(filepath):
    content = filepath.read_text()
    if PATCHED_BLOCK in content:
        return "patched"
    elif ORIGINAL_BLOCK in content:
        return "original"
    else:
        return "unknown"


def apply_patch(filepath):
    status = check_status(filepath)
    if status == "patched":
        print("Already patched, nothing to do.")
        return True
    if status == "unknown":
        print("ERROR: Cannot find the expected code block. "
              "The file may have been modified or the vLLM version is different.")
        return False

    backup = filepath.with_suffix(".py.bak")
    if not backup.exists():
        shutil.copy2(filepath, backup)
        print(f"Backup saved to {backup}")

    content = filepath.read_text()
    content = content.replace(ORIGINAL_BLOCK, PATCHED_BLOCK)
    filepath.write_text(content)
    print(f"Patch applied to {filepath}")
    return True


def revert_patch(filepath):
    status = check_status(filepath)
    if status == "original":
        print("Already original, nothing to revert.")
        return True
    if status == "unknown":
        print("ERROR: Cannot find the expected code block.")
        return False

    content = filepath.read_text()
    content = content.replace(PATCHED_BLOCK, ORIGINAL_BLOCK)
    filepath.write_text(content)
    print(f"Patch reverted on {filepath}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Patch vLLM for Qwen3-Omni use_audio_in_video bug")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()

    filepath = find_vllm_file()
    if filepath is None:
        print("WARNING: Cannot find vLLM's qwen3_omni_moe_thinker.py, skipping.")
        sys.exit(0)

    print(f"Target: {filepath}")

    import vllm
    print(f"vLLM version: {vllm.__version__}")

    status = check_status(filepath)
    print(f"Status: {status}")

    if args.check:
        if status == "original":
            print("=> Patch is needed.")
        elif status == "patched":
            print("=> Already patched.")
        else:
            print("=> Unknown state.")
        return

    if args.revert:
        ok = revert_patch(filepath)
        sys.exit(0 if ok else 1)

    ok = apply_patch(filepath)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
