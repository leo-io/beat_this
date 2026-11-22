import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from beat_this.inference import Audio2Frames, File2Beats, File2File, qc_path

AUDIO = Path("tests/It Don't Mean A Thing - Kings of Swing.mp3")


def test_File2Beat():
    f2b = File2Beats()
    beat, downbeat = f2b(AUDIO)
    assert isinstance(beat, np.ndarray)
    assert isinstance(downbeat, np.ndarray)
    report = f2b.last_report
    assert report["status"] in ("ok", "rejected")
    print("beatmap verdict:", report["status"], report["reasons"])
    if report["status"] == "ok":
        assert beat[0] == downbeat[0]
        np.testing.assert_array_equal(downbeat, beat[::4])


def test_File2Beat_no_clean():
    f2b = File2Beats(clean=False)
    beat, downbeat = f2b(AUDIO)
    assert f2b.last_report is None
    assert np.all(np.isin(downbeat, beat))


def test_File2File_writes_qc(tmp_path):
    out = tmp_path / "song.beats"
    report = File2File()(AUDIO, out)
    qc = json.loads(qc_path(out).read_text())
    assert qc["status"] == report["status"]
    assert qc["skipped"] is False
    assert out.exists()


def test_File2File_skip_rejected(tmp_path):
    out = tmp_path / "song.beats"
    # an impossible gate forces a rejection
    report = File2File(skip_rejected=True, min_beats=10**9)(AUDIO, out)
    assert report["status"] == "rejected"
    assert "too_few_beats" in report["reasons"]
    assert not out.exists()
    assert json.loads(qc_path(out).read_text())["skipped"] is True


def test_Audio2Frames():
    a2f = Audio2Frames()
    audio_path = Path("tests/It Don't Mean A Thing - Kings of Swing.mp3")
    # load audio
    audio, sr = sf.read(audio_path)
    beat, downbeat = a2f(audio, sr)
    assert isinstance(beat, torch.Tensor)
    assert isinstance(downbeat, torch.Tensor)
