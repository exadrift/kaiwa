"""Tests for the voice catalog."""

from backend.voices import list_voices, resolve_voice


def test_list_voices_sorted_and_named(tmp_path):
    (tmp_path / "seed-0042.wav").write_bytes(b"RIFFfake-wav-data")
    (tmp_path / "seed-0007.wav").write_bytes(b"RIFFfake-wav-data")
    (tmp_path / "notes.txt").write_text("not a voice clip")
    (tmp_path / "subdir").mkdir()

    voices = list_voices(tmp_path)

    assert [v.id for v in voices] == ["seed-0007", "seed-0042"]
    assert voices[0].name == "Seed 0007"
    assert voices[0].path == tmp_path / "seed-0007.wav"


def test_list_voices_accepts_mp3(tmp_path):
    (tmp_path / "voice.mp3").write_bytes(b"ID3fake-mp3-data")
    voices = list_voices(tmp_path)
    assert [v.id for v in voices] == ["voice"]


def test_list_voices_missing_dir(tmp_path):
    assert list_voices(tmp_path / "nope") == []


def test_resolve_voice(tmp_path):
    (tmp_path / "default.wav").write_bytes(b"RIFFfake-wav-data")

    voice = resolve_voice("default", tmp_path)
    assert voice is not None
    assert voice.id == "default"
    assert voice.path == tmp_path / "default.wav"

    assert resolve_voice("missing", tmp_path) is None


def test_resolve_voice_cannot_escape_catalog(tmp_path):
    (tmp_path / "default.wav").write_bytes(b"RIFFfake-wav-data")
    # Ids come from user input; only exact stems may match.
    assert resolve_voice("../../etc/passwd", tmp_path) is None
    assert resolve_voice("sub/default", tmp_path) is None
    assert resolve_voice("", tmp_path) is None


def test_bundled_catalog_ships_voices():
    voices = list_voices()
    assert voices, "expected the bundled assets/voices catalog to ship at least one clip"
    for voice in voices:
        assert voice.path.is_file()
        assert voice.path.stat().st_size > 0
        assert voice.name  # non-empty dropdown label
