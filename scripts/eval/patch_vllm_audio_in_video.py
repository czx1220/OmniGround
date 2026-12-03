#!/usr/bin/env python3
"""
Patch: 修复 vLLM 0.17.0 Qwen2.5-Omni use_audio_in_video 缓存 bug

问题描述:
  vLLM 0.17.0 中，Qwen2.5-Omni 使用 use_audio_in_video=True 时，同一视频的
  第二次及后续推理会报错: "Failed to apply prompt replacement for mm_items['audio'][0]"

根因:
  qwen2_5_omni_thinker.py 的 _maybe_apply_prompt_updates 方法中，
  use_audio_in_video 标志从 mm_kwargs['video'] 字典中读取。
  但 vLLM 的多模态缓存命中后，mm_kwargs['video'] 变为空字典 [{}]，
  导致 use_audio_in_video 检测失败 → audio PromptReplacement 未被过滤 →
  在 prompt 中找不到 <|AUDIO|> token → assert 报错。

修复:
  在原始检测逻辑之后加一个 fallback：如果 mm_kwargs 缓存为空（检测失败），
  通过检查 prompt_ids 中是否包含 audio target token 来判断。
  如果有 audio 数据但 prompt 中没有 <|AUDIO|> token，说明是 use_audio_in_video 模式。

用法:
  python patch_vllm_audio_in_video.py          # 应用 patch
  python patch_vllm_audio_in_video.py --check   # 仅检查是否需要 patch
  python patch_vllm_audio_in_video.py --revert  # 恢复原始代码
"""

import argparse
import shutil
import sys
from pathlib import Path


def find_vllm_file():
    try:
        import vllm
        vllm_dir = Path(vllm.__file__).parent
        target = vllm_dir / "model_executor" / "models" / "qwen2_5_omni_thinker.py"
        if target.exists():
            return target
    except ImportError:
        pass
    return None


ORIGINAL_BLOCK = """\
        # Detect use_audio_in_video from mm_kwargs
        use_audio_in_video = False
        if "video" in mm_kwargs:
            for item in mm_kwargs["video"]:
                if item and item.get("use_audio_in_video"):
                    use_audio_in_video_tensor = item["use_audio_in_video"].data
                    if use_audio_in_video_tensor.numel() > 0:
                        use_audio_in_video = bool(use_audio_in_video_tensor.item())
                        break"""

PATCHED_BLOCK = """\
        # Detect use_audio_in_video from mm_kwargs
        use_audio_in_video = False
        if "video" in mm_kwargs:
            for item in mm_kwargs["video"]:
                if item and item.get("use_audio_in_video"):
                    use_audio_in_video_tensor = item["use_audio_in_video"].data
                    if use_audio_in_video_tensor.numel() > 0:
                        use_audio_in_video = bool(use_audio_in_video_tensor.item())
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
        description="Patch vLLM 0.17.0 for Qwen2.5-Omni use_audio_in_video bug")
    parser.add_argument("--check", action="store_true",
                        help="Only check if patch is needed")
    parser.add_argument("--revert", action="store_true",
                        help="Revert the patch")
    args = parser.parse_args()

    filepath = find_vllm_file()
    if filepath is None:
        print("ERROR: Cannot find vLLM's qwen2_5_omni_thinker.py")
        sys.exit(1)

    print(f"Target: {filepath}")

    import vllm
    print(f"vLLM version: {vllm.__version__}")

    status = check_status(filepath)
    print(f"Status: {status}")

    if args.check:
        if status == "original":
            print("=> Patch is needed. Run without --check to apply.")
        elif status == "patched":
            print("=> Already patched.")
        else:
            print("=> Unknown state, manual inspection needed.")
        return

    if args.revert:
        ok = revert_patch(filepath)
        sys.exit(0 if ok else 1)

    ok = apply_patch(filepath)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
