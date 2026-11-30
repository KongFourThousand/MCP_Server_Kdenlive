"""Scaled renders go through an MLT profile file: a consumer s=/width=/height=
override made melt 7.43 stall on the last frame of these projects."""

from __future__ import annotations

from kdenlive_mcp.core.timeline.model import new_project
from kdenlive_mcp.media.rendering.render_engine import _write_profile


def test_profile_keeps_project_fps_at_requested_size(tmp_path):
    project = new_project("P")
    path = tmp_path / "r.profile"
    _write_profile(path, project, 640, 360)
    lines = dict(l.split("=", 1) for l in path.read_text().splitlines())
    assert (lines["width"], lines["height"]) == ("640", "360")
    assert (lines["display_aspect_num"], lines["display_aspect_den"]) == ("16", "9")
    assert lines["frame_rate_num"] == str(project.settings.fps_num)
