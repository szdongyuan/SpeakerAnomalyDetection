"""Collect explicitly labeled WAV folders without reading or changing audio files."""

import os
from pathlib import Path


def collect_labeled_folders(folders):
    """Return (absolute path, label) pairs; reject conflicting folder assignments."""
    collected = {}
    for folder, label in folders:
        if label not in ("OK", "NG"):
            raise ValueError("文件夹标签必须为 OK 或 NG")
        root = Path(folder).resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"不是文件夹：{root}")
        count = 0

        def fail(error):
            raise error

        for directory, dirs, files in os.walk(root, onerror=fail, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not Path(directory, d).is_symlink())
            for name in sorted(files):
                path = Path(directory, name)
                if path.suffix.lower() != ".wav" or path.is_symlink():
                    continue
                path = str(path.resolve(strict=True))
                if path in collected and collected[path] != label:
                    raise ValueError("OK 与 NG 文件夹包含同一条音频，请选择互不重叠的目录")
                collected[path] = label
                count += 1
        if not count:
            raise ValueError(f"文件夹内没有 WAV 音频：{root}")
    return list(collected.items())


def labeled_subfolders(root):
    """Find immediate OK/NG children, case-insensitive; recurse only within them."""
    matches = {"OK": [], "NG": []}
    for path in Path(root).iterdir():
        if path.is_dir() and path.name.upper() in matches:
            matches[path.name.upper()].append(path)
    if any(len(paths) != 1 for paths in matches.values()):
        raise ValueError("总目录下必须分别包含一个 OK 和一个 NG 子文件夹（不区分大小写）")
    return [(paths[0], label) for label, paths in matches.items()]
