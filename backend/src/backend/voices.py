"""Voice catalog: the selectable TTS voices are speaker reference clips on disk.

llama.cpp's Qwen3-TTS ships no predefined voices — the voice a session uses is
decided by the speaker reference clip attached to every synthesis request (see
:mod:`backend.tts`). This module turns a directory of short audio clips into
the list of voices the frontend can offer:

* every ``*.wav`` / ``*.mp3`` file in :data:`VOICES_DIR` is one voice,
* the file stem is the voice id used by the API (``GET /voices`` and the
  ``voice`` field of ``POST /offer``),
* voices are sorted by id, and the first one is the default.

Adding a voice means dropping a clean speech clip (30 s or less) into the
directory — no code change required. Rename or re-prefix files to control the
order in the dropdown.
"""

from dataclasses import dataclass
from pathlib import Path

# Bundled voice catalog, relative to the project root (backend/).
VOICES_DIR = Path(__file__).resolve().parents[2] / "assets" / "voices"

# File extensions treated as voice clips.
VOICE_SUFFIXES = (".wav", ".mp3")


@dataclass(frozen=True)
class Voice:
    """One selectable TTS voice, backed by a speaker reference clip."""

    id: str  # file stem; the value clients send back in POST /offer
    name: str  # human-readable label for the frontend dropdown
    path: Path  # the reference clip on disk


def list_voices(voices_dir: Path = VOICES_DIR) -> list[Voice]:
    """List the voices in ``voices_dir``, sorted by id (first one is the default)."""
    if not voices_dir.is_dir():
        return []
    voices = []
    for path in sorted(voices_dir.iterdir(), key=lambda p: p.stem):
        if not path.is_file() or path.suffix.lower() not in VOICE_SUFFIXES:
            continue
        voices.append(Voice(id=path.stem, name=_display_name(path.stem), path=path))
    return voices


def resolve_voice(voice_id: str, voices_dir: Path = VOICES_DIR) -> Voice | None:
    """Look up a voice by id, or return None when the id is unknown.

    Only exact stems of files in ``voices_dir`` match, so ids containing path
    components (``..``, ``/``) can never escape the catalog directory.
    """
    for voice in list_voices(voices_dir):
        if voice.id == voice_id:
            return voice
    return None


def _display_name(stem: str) -> str:
    """Turn a file stem like ``seed-0007`` into a dropdown label."""
    return stem.replace("-", " ").replace("_", " ").title()
