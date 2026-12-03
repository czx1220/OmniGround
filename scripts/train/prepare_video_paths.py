#!/usr/bin/env python3
"""Resolve dataset-relative video paths under a server root; never download files."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--video-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source, output = Path(args.input).resolve(), Path(args.output).resolve()
    if source == output:
        parser.error("Use a separate output file to preserve the original annotations")
    root = Path(args.video_root).expanduser().resolve()
    if not root.is_dir():
        parser.error("--video-root must be an existing directory on the training server")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with source.open() as src, output.open("x") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            videos = []
            for name in row.get("videos", []):
                p = Path(name)
                videos.append(str(p if p.is_absolute() else root / p))
            row["videos"] = videos
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} examples to {output}; no videos were copied or downloaded.")


if __name__ == "__main__":
    main()
