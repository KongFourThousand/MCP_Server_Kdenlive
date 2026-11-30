"""Position, scale and opacity share one keyframed qtblend rect; each
primitive must keep what the others set (animate_opacity used to reset an
earlier animate_scale to full frame)."""

from __future__ import annotations

import pytest

from kdenlive_mcp.core.keyframes import motion
from kdenlive_mcp.core.keyframes.easing import interpolate
from kdenlive_mcp.core.timeline.model import Clip

W, H = 1920, 1080


def _clip() -> Clip:
    return Clip(id="c", track_id="t", clip_type="image", position=0, in_point=0, out_point=100)


def _rect(clip: Clip, frame: int) -> tuple:
    effect = next(e for e in clip.effects if e.service == "qtblend")
    return tuple(round(v, 3) for v in interpolate(effect.keyframed_params["rect"], frame))


@pytest.mark.parametrize("scale_first", [True, False])
def test_scale_and_opacity_compose_in_either_order(scale_first):
    clip = _clip()
    scale = lambda: motion.animate_scale(clip, W, H, [(0, 0.5), (50, 0.5)])
    fade = lambda: motion.animate_opacity(clip, W, H, [(0, 0.0), (10, 1.0), (40, 1.0), (50, 0.0)])
    for step in ((scale, fade) if scale_first else (fade, scale)):
        step()
    assert _rect(clip, 25) == (480.0, 270.0, 960.0, 540.0, 1.0)
    assert _rect(clip, 0)[2:4] == (960.0, 540.0) and _rect(clip, 0)[4] == 0.0
    assert _rect(clip, 5)[2:] == (960.0, 540.0, 0.5)


def test_position_keeps_scale_size():
    clip = _clip()
    motion.animate_scale(clip, W, H, [(0, 0.5)], anchor="top_left")
    motion.animate_position(clip, W, H, [(0, 100, 50), (20, 300, 50)])
    assert _rect(clip, 20) == (300.0, 50.0, 960.0, 540.0, 1.0)
