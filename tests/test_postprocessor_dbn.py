import numpy as np
import pytest
import torch

from beat_this.model.postprocessor import Postprocessor

pytest.importorskip(
    "madmom",
    reason="DBN postprocessing needs madmom: pip install git+https://github.com/CPJKU/madmom.git",
)


def _activations(fps=50, seconds=20, period=25, beats_per_bar=4):
    n = fps * seconds
    beat = torch.full((n,), -10.0)
    downbeat = torch.full((n,), -10.0)
    for i, frame in enumerate(range(10, n, period)):
        beat[frame] = 10.0
        if i % beats_per_bar == 0:
            downbeat[frame] = 10.0
    return beat, downbeat


def test_dbn_postprocessing_regular_4_4():
    beat, downbeat = _activations()
    b, d = Postprocessor(type="dbn", fps=50)(beat, downbeat)
    assert len(b) == 40 and len(d) == 10
    np.testing.assert_allclose(np.diff(b), 0.5, atol=0.03)
    np.testing.assert_array_equal(d, b[::4])


def test_dbn_matches_minimal_on_clean_input():
    beat, downbeat = _activations()
    b_dbn, d_dbn = Postprocessor(type="dbn", fps=50)(beat, downbeat)
    b_min, d_min = Postprocessor(type="minimal", fps=50)(beat, downbeat)
    np.testing.assert_allclose(b_dbn, b_min, atol=0.03)
    np.testing.assert_allclose(d_dbn, d_min, atol=0.03)
