"""Resolve workbench WAV and analysis CSV locations for new and historical recordings."""
from pathlib import Path, PureWindowsPath
import re

UNLABELED = "not_labeled"
VERDICTS = ("OK", "NG")


def classified_audio_root(wav):
    folder = wav.parent
    if (folder.name.casefold() in ("ok", "ng", UNLABELED)
            and folder.parent.name.casefold() == "audio"):
        return folder.parent
    return None


def analysis_root(wav):
    wav = Path(wav)
    audio = classified_audio_root(wav)
    return audio.parent if audio else wav.parent.parent


def analysis_csv_directory(wav, result_root):
    wav = Path(wav)
    root = Path(result_root) / "csv"
    if classified_audio_root(wav):
        root /= wav.parent.name
    return root / wav.stem


def saved_csv_directory(wav, result_root):
    directory = analysis_csv_directory(wav, result_root)
    if classified_audio_root(wav) and not directory.exists():
        legacy = Path(result_root) / "csv" / wav.stem
        if legacy.is_dir():
            return legacy
    return directory


def companion_names_taken(wav):
    audio = classified_audio_root(wav)
    return audio is not None and any(p.exists() for p in (
        audio / wav.name, *(audio / label / wav.name for label in VERDICTS),
        audio.parent / "csv" / wav.stem,
        *(audio.parent / "csv" / label / wav.stem for label in (UNLABELED, *VERDICTS)),
    ))


def recording_project_folder_name(name, fallback="产品"):
    """Use the recording writer's Windows-safe project directory identity."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name or "")).strip(" .") or fallback
    return "_" + name if PureWindowsPath(name).is_reserved() else name
