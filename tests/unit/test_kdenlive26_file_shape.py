"""The writer's output matches what Kdenlive 26.08 saves itself, so the GUI
opens it without "Clip Problems" or "Incorrect composition" warnings and
with tracks and subtitles in place."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from kdenlive_mcp.core.assets.model import MediaIndex
from kdenlive_mcp.core.subtitles import ops as sub_ops
from kdenlive_mcp.core.timeline import ops
from kdenlive_mcp.core.timeline.model import new_project
from kdenlive_mcp.kdenlive.adapter.xml_parser import KdenliveXmlParser
from kdenlive_mcp.kdenlive.adapter.xml_writer import KdenliveXmlWriter


def _props(el: ET.Element) -> dict[str, str]:
    return {p.get("name"): p.text or "" for p in el.findall("property")}


@pytest.fixture
def written(tmp_path):
    project = new_project("Shape")
    seq = project.active_sequence()
    a1 = next(t for t in seq.audio_tracks() if t.name == "A1")
    ops.add_clip(project, seq.id, a1.id, position=0, in_point=0, out_point=60, clip_type="color")
    sub_ops.add_subtitle(project, seq.id, start_frame=0, end_frame=60, text="ทดสอบ")
    out = tmp_path / "shape.kdenlive"
    KdenliveXmlWriter(project, MediaIndex(index_path=None)).write(out)
    return project, out, ET.fromstring(out.read_text(encoding="utf-8"))


def _sequence(root: ET.Element) -> ET.Element:
    return next(t for t in root.findall("tractor") if "kdenlive:uuid" in _props(t))


def test_a1_is_the_audio_track_nearest_the_video_tracks(written):
    _, _, root = written
    by_id = {el.get("id"): el for el in root}
    track_tractors = [by_id[t.get("producer")] for t in _sequence(root).findall("track")[1:]]
    kinds = ["audio" if _props(t).get("kdenlive:audio_track") == "1" else "video" for t in track_tractors]
    assert kinds == ["audio", "audio", "video", "video"]
    a1_tractor = track_tractors[1]  # last audio track before V1
    a1_playlist = by_id[a1_tractor.findall("track")[0].get("producer")]
    assert a1_playlist.findall("entry"), "A1's clip must be in the tractor adjacent to V1"


def test_audio_track_order_round_trips(written):
    project, out, _ = written
    reparsed, _ = KdenliveXmlParser(out.read_text(encoding="utf-8"), source_path=out).parse_project()
    a1 = next(t for t in reparsed.sequences[0].audio_tracks() if t.index == 0)
    assert len(a1.clips) == 1


def test_background_compositing_is_marked_internal(written):
    _, _, root = written
    background = [t for t in _sequence(root).findall("transition") if _props(t).get("a_track") == "0"]
    assert len(background) == 4
    assert all(_props(t).get("internal_added") == "237" for t in background)


def test_sequence_is_a_bin_clip_referenced_from_main_bin(written):
    _, _, root = written
    seq = _sequence(root)
    assert _props(seq).get("kdenlive:producer_type") == "17"
    assert _props(seq).get("kdenlive:control_uuid")
    main_bin = root.find("playlist[@id='main_bin']")
    assert seq.get("id") in [e.get("producer") for e in main_bin.findall("entry")]
    children = list(root)
    assert children.index(main_bin) > children.index(seq), "main_bin must follow the tractor it references"


def test_subtitles_are_an_ass_file_listed_on_the_sequence(written):
    project, out, root = written
    ass = out.with_name(out.name + ".ass")
    assert "ทดสอบ" in ass.read_text(encoding="utf-8")
    assert ass.resolve().as_posix() in _props(_sequence(root))["kdenlive:sequenceproperties.subtitlesList"]
    reparsed, _ = KdenliveXmlParser(out.read_text(encoding="utf-8"), source_path=out).parse_project()
    assert [s.text for s in reparsed.sequences[0].subtitles] == ["ทดสอบ"]


def test_user_transition_precedes_internal_compositing(tmp_path):
    # MLT runs transitions in document order; after the upper track's
    # internal qtblend, a crossfade has nothing left to blend.
    from kdenlive_mcp.core.transitions import model as transitions

    project = new_project("Order")
    seq = project.active_sequence()
    v1, v2 = seq.video_tracks()
    a = ops.add_clip(project, seq.id, v1.id, position=0, in_point=0, out_point=120, clip_type="color")
    b = ops.add_clip(project, seq.id, v2.id, position=90, in_point=0, out_point=120, clip_type="color")
    t = transitions.crossfade(position=90, duration=30)
    t.clip_a_id, t.clip_b_id = a.id, b.id
    seq.transitions.append(t)
    out = tmp_path / "order.kdenlive"
    KdenliveXmlWriter(project, MediaIndex(index_path=None)).write(out)
    services = [
        (_props(x).get("mlt_service"), _props(x).get("internal_added"))
        for x in _sequence(ET.fromstring(out.read_text(encoding="utf-8"))).findall("transition")
    ]
    assert services[0] == (t.service, None)
    assert all(internal == "237" for _, internal in services[1:])


def test_color_clips_are_bin_clips(tmp_path):
    # Kdenlive 26 strips a placement with no bin reference on load.
    project = new_project("Colors")
    seq = project.active_sequence()
    v1, v2 = seq.video_tracks()
    for track, pos in ((v1, 0), (v2, 0), (v1, 60)):
        c = ops.add_clip(project, seq.id, track.id, position=pos, in_point=0, out_point=30, clip_type="color")
        c.color = "#ffffffff"
    out = tmp_path / "colors.kdenlive"
    KdenliveXmlWriter(project, MediaIndex(index_path=None)).write(out)
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    by_id = {el.get("id"): el for el in root}
    colors = [el for el in root.findall("producer") if _props(el).get("resource") == "0xffffffff"]
    assert all(_props(c).get("kdenlive:clip_type") == "2" and _props(c).get("kdenlive:control_uuid") for c in colors)
    assert len({_props(c)["kdenlive:id"] for c in colors}) == 1, "one bin clip per color"
    bin_refs = [e.get("producer") for e in root.find("playlist[@id='main_bin']").findall("entry")]
    assert sum(1 for c in colors if c.get("id") in bin_refs) == 1
    placements = [e for p in root.findall("playlist") if p.get("id") != "main_bin" for e in p.findall("entry")
                  if _props(by_id[e.get("producer")]).get("resource") == "0xffffffff"]
    assert len(placements) == 3 and len({e.get("producer") for e in placements}) == 3


def test_subtitle_house_style_from_project_metadata(tmp_path):
    project = new_project("Style")
    seq = project.active_sequence()
    sub_ops.add_subtitle(project, seq.id, start_frame=0, end_frame=30, text="hi")
    project.metadata.update({"subtitle_font": "Sarabun", "subtitle_bold": "1", "subtitle_box": "#1e293be6"})
    out = tmp_path / "style.kdenlive"
    KdenliveXmlWriter(project, MediaIndex(index_path=None)).write(out)
    style = next(l for l in out.with_name(out.name + ".ass").read_text(encoding="utf-8").splitlines()
                 if l.startswith("Style: Default,"))
    fields = style.split(",")
    assert fields[1] == "Sarabun" and fields[7] == "-1"   # font, bold
    assert fields[5] == fields[6] == "&H193B291E"         # navy box, 90% opaque


def test_clip_effects_carry_entry_in_out_and_kdenlive_identity(tmp_path):
    # Without in/out MLT times keyframes from the source's frame 0, so a clip
    # starting mid-source showed only its last keyframe; without kdenlive_id
    # Kdenlive hid the effect and dropped it on save.
    from kdenlive_mcp.core.keyframes import motion

    project = new_project("Fx")
    seq = project.active_sequence()
    clip = ops.add_clip(project, seq.id, seq.video_tracks()[0].id, position=0, in_point=183, out_point=300,
                        clip_type="color")
    motion.animate_scale(clip, 1920, 1080, [(0, 1.0), (60, 1.4)])
    out = tmp_path / "fx.kdenlive"
    KdenliveXmlWriter(project, MediaIndex(index_path=None)).write(out)
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    entry = next(e for p in root.findall("playlist") if p.get("id") != "main_bin" for e in p.findall("entry"))
    (flt,) = entry.findall("filter")
    assert (flt.get("in"), flt.get("out")) == (entry.get("in"), entry.get("out"))
    props = _props(flt)
    assert props["kdenlive_id"] == "qtblend"
    assert {"compositing", "distort", "rotate_anchor"} <= set(props)
    assert props["rect"].startswith("0=")  # keyframes stay relative to the clip
