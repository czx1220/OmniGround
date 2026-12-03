#!/usr/bin/env python3
"""启动器：先 import monkey-patch，再运行目标脚本。"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if not os.path.isfile(os.path.join(os.path.dirname(__file__), 'patch_audio_chunk_align.py')):
    raise SystemExit('Missing original evaluation patch patch_audio_chunk_align.py; see docs/RELEASE_NOTES.md')
import patch_audio_chunk_align  # noqa: F401, E402

import runpy
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
