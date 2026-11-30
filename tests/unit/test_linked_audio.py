"""A video clip's sound is written as Kdenlive's linked picture+sound pair.
Kdenlive 26 puts hide="audio" on every video track when it saves, so sound
left on a video track went silent after one save in the GUI (measured:
-21 dB source, -91 dB after a Kdenlive save)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

from kdenlive_mcp.core.assets.model import MediaAsset, MediaIndex
from kdenlive_mcp.core.timeline import ops
from kdenlive_mcp.core.timeline.model import EffectInstance, new_project
from kdenlive_mcp.kdenlive.adapter.xml_parser import KdenliveXmlParser
from kdenlive_mcp.kdenlive.adapter.xml_writer import KdenliveXmlWriter


def _props(el: ET.Element) -> dict[str, str]:
    return {p.get("name"): p.text or "" for p in el.findall("property")}


def _index(tmp_path, *, has_audio: bool) -> MediaIndex:
    media = tmp_path / "talk.mp4"
    media.write_bytes(b"")
    index = MediaIndex(index_path=None)
    index.upsert(MediaAsset(id="asset_talk", path=str(media), kind="video", duration=5.0,
                            has_audio=has_audio, has_video=True))
    return index


def _project_with_talk(volume: bool = False):
    project = new_project("AV")
    seq = project.active_sequence()
    v1 = seq.video_tracks()[0]
    clip = ops.add_clip(project, seq.id, v1.id, position=30, in_point=0, out_point=150,
                        asset_id="asset_talk", clip_type="video")
    if volume:
        clip.effects.append(EffectInstance(id="fx_vol", service="volume", display_name="Volume",
                                           params={"level": -6}))
    return project, clip


def _write(tmp_path, project, index):
    out = tmp_path / "av.kdenlive"
    KdenliveXmlWriter(project, index).write(out)
    return out, ET.fromstring(out.read_text(encoding="utf-8"))


def _track_entries(root: ET.Element) -> list[tuple[str, str | None, list[ET.Element]]]:
    by_id = {el.get("id"): el for el in root}
    seq = next(t for t in root.findall("tractor") if "kdenlive:uuid" in _props(t))
    rows = []
    for ref in seq.findall("track")[1:]:
        tractor = by_id[ref.get("producer")]
        kind = "audio" if _props(tractor).get("kdenlive:audio_track") == "1" else "video"
        first = tractor.findall("track")[0]
        rows.append((kind, first.get("hide"), by_id[first.get("producer")].findall("entry")))
    return rows


def test_sound_goes_to_a1_and_video_tracks_are_silent(tmp_path):
    project, _ = _project_with_talk(volume=True)
    _, root = _write(tmp_path, project, _index(tmp_path, has_audio=True))
    rows = _track_entries(root)  # A2, A1, V1, V2
    assert [(k, h) for k, h, _ in rows] == [("audio", "video"), ("audio", "video"), ("video", "audio"), ("video", "audio")]
    a1_entries, v1_entries = rows[1][2], rows[2][2]
    assert len(a1_entries) == 1 and len(v1_entries) == 1
    assert a1_entries[0].get("producer") != v1_entries[0].get("producer"), "each placement needs its own chain"
    assert [_props(f)["mlt_service"] for f in a1_entries[0].findall("filter")] == ["volume"]
    assert v1_entries[0].findall("filter") == []


def test_pair_is_an_avsplit_group(tmp_path):
    project, _ = _project_with_talk()
    _, root = _write(tmp_path, project, _index(tmp_path, has_audio=True))
    seq = next(t for t in root.findall("tractor") if "kdenlive:uuid" in _props(t))
    groups = json.loads(_props(seq)["kdenlive:sequenceproperties.groups"])
    assert groups == [{"type": "AVSplit", "children": [
        {"data": "1:30:-1", "leaf": "clip", "type": "Leaf"},  # A1 (track list: A2, A1, V1, V2)
        {"data": "2:30:-1", "leaf": "clip", "type": "Leaf"},  # V1
    ]}]


def test_round_trip_keeps_one_clip_with_its_sound(tmp_path):
    project, _ = _project_with_talk(volume=True)
    index = _index(tmp_path, has_audio=True)
    out, _ = _write(tmp_path, project, index)
    reparsed, _ = KdenliveXmlParser(out.read_text(encoding="utf-8"), source_path=out).parse_project()
    seq = reparsed.sequences[0]
    assert all(not t.clips for t in seq.audio_tracks())
    (clip,) = seq.video_tracks()[0].clips
    assert not clip.metadata.get("audio_detached")
    assert [e.service for e in clip.effects] == ["volume"]


def test_sound_deleted_in_kdenlive_stays_deleted(tmp_path):
    project, _ = _project_with_talk()
    index = _index(tmp_path, has_audio=True)
    out, root = _write(tmp_path, project, index)
    # Simulate the user deleting the sound part in Kdenlive.
    by_id = {el.get("id"): el for el in root}
    a1_playlist = by_id[by_id[_track_entries_ids(root)[1]].findall("track")[0].get("producer")]
    for child in list(a1_playlist):
        a1_playlist.remove(child)
    out.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")

    reparsed, reparsed_index = KdenliveXmlParser(out.read_text(encoding="utf-8"), source_path=out).parse_project()
    (clip,) = reparsed.sequences[0].video_tracks()[0].clips
    assert clip.metadata.get("audio_detached") is True
    _, rewritten = _write(tmp_path, reparsed, reparsed_index)
    assert all(not entries for kind, _, entries in _track_entries(rewritten) if kind == "audio")


def test_busy_a1_moves_sound_to_a2(tmp_path):
    project, _ = _project_with_talk()
    seq = project.active_sequence()
    a1 = next(t for t in seq.audio_tracks() if t.index == 0)
    ops.add_clip(project, seq.id, a1.id, position=0, in_point=0, out_point=60, clip_type="color")
    _, root = _write(tmp_path, project, _index(tmp_path, has_audio=True))
    rows = _track_entries(root)
    assert len(rows[0][2]) == 1, "A2 carries the talk clip's sound"


def test_silent_media_gets_no_audio_entry(tmp_path):
    project, _ = _project_with_talk()
    _, root = _write(tmp_path, project, _index(tmp_path, has_audio=False))
    assert all(not entries for kind, _, entries in _track_entries(root) if kind == "audio")


def _track_entries_ids(root: ET.Element) -> list[str]:
    seq = next(t for t in root.findall("tractor") if "kdenlive:uuid" in _props(t))
    return [t.get("producer") for t in seq.findall("track")[1:]]


def test_summary_names_the_track_carrying_a_clips_sound(tmp_path):
    from kdenlive_mcp.mcp_tools.tools._common import sequence_summary

    project, clip = _project_with_talk()
    summary = sequence_summary(project.active_sequence(), project, _index(tmp_path, has_audio=True))
    (v1_clip,) = summary["video_tracks"][0]["clips"]
    assert v1_clip["linked_audio_track"] == "A1"
    a1 = next(t for t in summary["audio_tracks"] if t["name"] == "A1")
    assert a1["linked_audio_from"] == [clip.id]
    assert "extra_audio_tracks_in_file" not in summary


def test_summary_reports_file_only_tracks_when_every_audio_track_is_busy(tmp_path):
    from kdenlive_mcp.mcp_tools.tools._common import sequence_summary

    project, clip = _project_with_talk()
    seq = project.active_sequence()
    for track in seq.audio_tracks():
        ops.add_clip(project, seq.id, track.id, position=0, in_point=0, out_point=300, clip_type="color")
    summary = sequence_summary(seq, project, _index(tmp_path, has_audio=True))
    assert summary["extra_audio_tracks_in_file"] == [{"name": "A3", "linked_audio_from": [clip.id]}]
