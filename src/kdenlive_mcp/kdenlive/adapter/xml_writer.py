"""Internal timeline model -> `.kdenlive` (MLT XML) writer.

Ground truth for every structural choice here was taken from real Kdenlive
26.04.3 project files (not guessed), specifically:

  - Every timeline track is a `<tractor>` wrapping exactly two `<playlist>`
    children (one carries the clips, the other is kept empty) -- this is
    Kdenlive's current on-disk track representation and is present on
    every track in every real project inspected, used or not.
  - The compositing chain always uses a_track="0" (the master tractor's
    background/black `producer0`) paired against b_track=<position of this
    track in the master tractor's track list>, with service "qtblend" for
    video tracks and "mix" for audio tracks. Kdenlive stacks video/audio
    tracks by chaining each one against the background rather than against
    each other pairwise.
  - `<chain>` (not `<producer>`) is used specifically for avformat media
    (audio/video files); still-image and generated producers (color,
    qimage, text-via-dynamictext) use plain `<producer>`.
  - Keyframed params on Kdenlive's Transform effect ("qtblend") use an
    "animation string" of `frame=value;frame=value;...`, where the "rect"
    param's value is "x y w h opacity" space-separated.

A video clip whose media has sound is written as Kdenlive's linked
"AVSplit" pair: the picture on its video track (every video track carries
hide="audio") and the sound as a second entry on an audio track. Kdenlive
26 forces hide="audio" onto video tracks when it saves, so sound left on a
video track goes silent after one save in the GUI. The internal model
keeps a single clip; the parser merges the pair back.
"""

from __future__ import annotations

import json
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

from kdenlive_mcp.core.assets.model import MediaAsset, MediaIndex
from kdenlive_mcp.core.keyframes.easing import sample_track
from kdenlive_mcp.core.timeline.linked_audio import allocate_linked_audio
from kdenlive_mcp.kdenlive.effects.catalog import get_default_catalog as get_effect_catalog
from kdenlive_mcp.core.timeline.model import (
    Clip, EffectInstance, KeyframeTrack, Project, Sequence, Track,
)
from kdenlive_mcp.core.timeline.timecode import frames_to_timecode
from kdenlive_mcp.errors import InvalidOperationError
from kdenlive_mcp.kdenlive.adapter.profiles import profile_description, profile_name_hint

MLT_VERSION = "7.9.0"


def _fmt_num(v: float | int) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    if float(v).is_integer():
        return str(int(v))
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return s or "0"


def _fmt_value(value) -> str:
    if isinstance(value, (tuple, list)):
        return " ".join(_fmt_num(v) for v in value)
    if isinstance(value, str):
        # Already text: a plugin/service id, a color, a pre-built animation
        # string round-tripped from an existing project, etc. -- only
        # numeric Python values go through _fmt_num's number formatting.
        return value
    return _fmt_num(value)


def _color_to_mlt(color: str | None) -> str:
    """Accepts "#RRGGBB" or "#RRGGBBAA"; returns MLT's 0xRRGGBBAA form."""
    if not color:
        return "0x000000ff"
    c = color.lstrip("#")
    if len(c) == 6:
        c += "ff"
    if len(c) != 8:
        raise InvalidOperationError(f"Invalid color '{color}', expected #RRGGBB or #RRGGBBAA")
    return f"0x{c}"


class _IdAllocator:
    def __init__(self):
        self._counters: dict[str, int] = {}
        self._next_bin_id = 2

    def next(self, prefix: str) -> str:
        n = self._counters.get(prefix, 0)
        self._counters[prefix] = n + 1
        return f"{prefix}{n}"

    def next_bin_id(self) -> int:
        val = self._next_bin_id
        self._next_bin_id += 1
        return val


_FALLBACK_AUDIO_SERVICES = frozenset({"volume", "dynamic_loudness", "panner", "audiolevel", "channelcopy", "mute"})
_audio_services_cache: frozenset[str] | None = None


def _audio_effect_services() -> frozenset[str]:
    """MLT services Kdenlive classes as audio effects (`type="audio"` in its
    effects/*.xml). Those filters belong on a clip's linked audio entry."""
    global _audio_services_cache
    if _audio_services_cache is not None:
        return _audio_services_cache
    import re

    from kdenlive_mcp.config import get_config

    services = set(_FALLBACK_AUDIO_SERVICES)
    effects_dir = get_config().kdenlive_effects_dir
    if effects_dir and Path(effects_dir).is_dir():
        for xml_file in Path(effects_dir).glob("*.xml"):
            head = xml_file.read_text(encoding="utf-8", errors="ignore")[:600]
            m = re.search(r"<effect\b[^>]*>", head)
            if m and 'type="audio"' in m.group(0):
                tag = re.search(r'\btag="([^"]+)"', m.group(0))
                if tag:
                    services.add(tag.group(1))
    _audio_services_cache = frozenset(services)
    return _audio_services_cache


def _sub(parent: ET.Element, tag: str, **attrs) -> ET.Element:
    el = ET.SubElement(parent, tag)
    for k, v in attrs.items():
        if v is None:
            continue
        el.set(k, str(v))
    return el


def _prop(parent: ET.Element, name: str, value=None) -> ET.Element:
    el = ET.SubElement(parent, "property", {"name": name})
    if value is not None:
        el.text = str(value)
    return el


class KdenliveXmlWriter:
    """Serializes a Project (+ its MediaIndex) into `.kdenlive` XML text."""

    def __init__(self, project: Project, media_index: MediaIndex, *, for_render: bool = False):
        """`for_render`: the file only feeds melt (render_engine), never
        Kdenlive, so subtitles may use a filter Kdenlive doesn't know."""
        self.project = project
        self.media_index = media_index
        self.for_render = for_render
        self.ids = _IdAllocator()
        self._asset_chain_id: dict[str, str] = {}  # asset_id -> the BIN's own dedicated chain (main_bin only)
        self._asset_bin_id: dict[str, int] = {}
        # asset_id -> a UUID shared by every producer/chain instance of that
        # asset (bin chain + every timeline placement). This, not
        # kdenlive:id, is what Kdenlive's own project loader actually keys
        # a timeline clip's "bin reference" validation on (meltBuilder.cpp:
        # reads kdenlive:control_uuid off the timeline clip's producer and
        # drops the clip if it's missing/invalid) -- confirmed against
        # Kdenlive's real source after a real project of ours got its
        # clips silently stripped on open without this property.
        self._asset_control_uuid: dict[str, str] = {}
        self._clip_placement_id: dict[str, str] = {}  # clip.id -> its own dedicated timeline producer/chain
        self._color_producer_id: dict[str, str] = {}
        self._folder_ids: dict[str, int] = {}  # folder name -> sequential kdenlive:folder.-1.<id>
        self._target_path: Path | None = None
        # Video clips whose media has sound are written the way Kdenlive
        # stores them: picture on the video track (hide="audio") plus a
        # linked audio entry on an audio track, tied by an AVSplit group.
        self._linked_audio: dict[str, tuple[Clip, Track]] = {}  # video clip id -> (clip, audio track carrying its sound)
        self._linked_audio_placement: dict[str, str] = {}  # video clip id -> its audio entry's producer
        self._generated_bin_entries: list[str] = []  # color/text bin producers listed in main_bin
        self._generated_bin_id: dict[str, int] = {}  # color/text clip id -> its bin clip's kdenlive:id

    def _folder_id_for(self, asset: MediaAsset) -> str:
        if not asset.folder:
            return "-1"
        if asset.folder not in self._folder_ids:
            self._folder_ids[asset.folder] = len(self._folder_ids)
        return str(self._folder_ids[asset.folder])

    # ------------------------------------------------------------ public -

    def to_string(self, *, target_path: Path | None = None) -> str:
        """`target_path` (the eventual .kdenlive location, if known) is
        needed to place the sibling <name>.kdenlive.srt subtitle file at
        the right path; without it (e.g. building an in-memory-only XML
        string) subtitles are silently omitted rather than guessing a path
        -- see _write_subtitles."""
        self._target_path = target_path
        root = self._build()
        ET.indent(root, space=" ")
        return ET.tostring(root, encoding="unicode", xml_declaration=False)

    def write(self, path: Path) -> None:
        xml_text = "<?xml version='1.0' encoding='utf-8'?>\n" + self.to_string(target_path=path) + "\n"
        path.write_text(xml_text, encoding="utf-8")

    # ----------------------------------------------------------- builder -

    def _build(self) -> ET.Element:
        project = self.project
        settings = project.settings

        project_dir = str(Path(project.path).resolve().parent) if project.path else str(Path.cwd())
        mlt = ET.Element("mlt", {
            "LC_NUMERIC": "C", "producer": "main_bin", "root": project_dir, "version": MLT_VERSION,
        })

        _sub(mlt, "profile",
             colorspace=settings.colorspace,
             description=profile_description(settings),
             display_aspect_den=settings.display_aspect_den,
             display_aspect_num=settings.display_aspect_num,
             frame_rate_den=settings.fps_den,
             frame_rate_num=settings.fps_num,
             height=settings.height,
             progressive="1" if settings.progressive else "0",
             sample_aspect_den=settings.sample_aspect_den,
             sample_aspect_num=settings.sample_aspect_num,
             width=settings.width)

        producer0 = _sub(mlt, "producer", id="producer0", **{"in": "00:00:00.000"}, out=frames_to_timecode(21600 * int(settings.fps), settings.fps))
        _prop(producer0, "length", "2147483647")
        _prop(producer0, "eof", "continue")
        _prop(producer0, "resource", "black")
        _prop(producer0, "aspect_ratio", "1")
        _prop(producer0, "mlt_service", "color")
        _prop(producer0, "kdenlive:playlistid", "black_track")
        _prop(producer0, "mlt_image_format", "rgba")

        sequence = project.active_sequence()
        if sequence is None:
            raise InvalidOperationError("Project has no active sequence to write")

        used_assets = self._collect_used_assets()
        for asset in used_assets:
            self._write_bin_producer(mlt, asset)

        extra_audio_tracks = self._allocate_linked_audio(sequence)
        self._write_text_and_color_producers(mlt)
        self._write_placement_producers(mlt, sequence)

        # Kdenlive's A1 is the audio track nearest the video tracks, so audio
        # goes into the master tractor highest-numbered first (A2, A1, V1, V2),
        # as in files Kdenlive 26 saves itself.
        audio_tracks = list(reversed([*sequence.audio_tracks(), *extra_audio_tracks]))
        track_tractor_id: dict[str, str] = {}

        for track in [*audio_tracks, *sequence.video_tracks()]:
            playlist_main = _sub(mlt, "playlist", id=self.ids.next("playlist"))
            self._write_track_clips(playlist_main, track, settings)
            playlist_companion = _sub(mlt, "playlist", id=self.ids.next("playlist"))

            tractor_id = self.ids.next("tractor")
            tractor = _sub(mlt, "tractor", id=tractor_id, **{"in": "00:00:00.000"})
            if track.track_type == "audio":
                _prop(tractor, "kdenlive:audio_track", "1")
            _prop(tractor, "kdenlive:trackheight", str(track.height))
            _prop(tractor, "kdenlive:timeline_active", "1")
            _prop(tractor, "kdenlive:collapsed", "0")
            _prop(tractor, "kdenlive:thumbs_format")
            _prop(tractor, "kdenlive:audio_rec")
            if track.locked:
                _prop(tractor, "kdenlive:locked_track", "1")
            # Video tracks never play sound; a clip's audio is its linked
            # entry on an audio track (see _allocate_linked_audio).
            hide = "video" if track.track_type == "audio" else "audio"
            _sub(tractor, "track", hide=hide, producer=playlist_main.get("id"))
            _sub(tractor, "track", hide=hide, producer=playlist_companion.get("id"))
            if track.track_type == "audio":
                self._write_audio_mix_filters(tractor, muted=track.muted)

            track_tractor_id[track.id] = tractor_id

        master_track_order = ["producer0"] + [track_tractor_id[t.id] for t in audio_tracks] \
            + [track_tractor_id[t.id] for t in sequence.video_tracks()]
        track_position: dict[str, int] = {"producer0": 0}
        for pos, t in enumerate(audio_tracks, start=1):
            track_position[t.id] = pos
        for pos, t in enumerate(sequence.video_tracks(), start=1 + len(audio_tracks)):
            track_position[t.id] = pos

        duration = max(1, sequence.duration())
        master = _sub(mlt, "tractor", id="{%s}" % _pad_uuid(project.id),
                       **{"in": "00:00:00.000"}, out=frames_to_timecode(duration, settings.fps))
        seq_uuid = master.get("id")
        _prop(master, "kdenlive:uuid", seq_uuid)
        _prop(master, "kdenlive:clipname", sequence.name)
        # A sequence is also a bin clip (producer_type 17). Without these and
        # a main_bin entry, Kdenlive 26 reports the sequence as "Unreferenced".
        _prop(master, "kdenlive:producer_type", "17")
        _prop(master, "kdenlive:control_uuid", "{%s}" % uuid.uuid4())
        _prop(master, "kdenlive:id", str(self.ids.next_bin_id()))
        _prop(master, "kdenlive:clip_type", "0")
        _prop(master, "kdenlive:folderid", "-1")
        _prop(master, "kdenlive:maxduration", str(duration))
        _prop(master, "kdenlive:sequenceproperties.hasAudio", "1" if sequence.audio_tracks() else "0")
        _prop(master, "kdenlive:sequenceproperties.hasVideo", "1" if sequence.video_tracks() else "0")
        _prop(master, "kdenlive:sequenceproperties.tracksCount", str(len(sequence.tracks) + len(extra_audio_tracks)))
        self._write_av_groups(master, sequence, track_position)
        _prop(master, "kdenlive:sequenceproperties.documentuuid", seq_uuid)
        _prop(master, "kdenlive:duration", frames_to_timecode(sequence.duration(), settings.fps))

        for pos, producer_ref in enumerate(master_track_order):
            _sub(master, "track", producer=producer_ref)

        # User transitions go before the internal compositing below: MLT runs
        # a tractor's transitions in document order, and once the upper
        # track's internal qtblend has composited it, a later crossfade has
        # nothing left to blend (verified with melt; Kdenlive saves this order).
        self._write_creative_transitions(master, sequence, track_position, settings)

        # internal_added=237 marks these as Kdenlive's own track compositing.
        # Without it Kdenlive treats them as user compositions, warns, and
        # adds a second internal set on top.
        for pos, track in enumerate(audio_tracks, start=1):
            t = _sub(master, "transition", id=self.ids.next("transition"))
            _prop(t, "a_track", "0")
            _prop(t, "b_track", str(pos))
            _prop(t, "mlt_service", "mix")
            _prop(t, "kdenlive_id", "mix")
            _prop(t, "internal_added", "237")
            _prop(t, "always_active", "1")
            _prop(t, "accepts_blanks", "1")
            _prop(t, "sum", "1")

        video_start = 1 + len(audio_tracks)
        for pos, track in enumerate(sequence.video_tracks(), start=video_start):
            t = _sub(master, "transition", id=self.ids.next("transition"))
            _prop(t, "a_track", "0")
            _prop(t, "b_track", str(pos))
            _prop(t, "compositing", "0")
            _prop(t, "distort", "0")
            _prop(t, "rotate_center", "0")
            _prop(t, "mlt_service", "qtblend")
            _prop(t, "kdenlive_id", "qtblend")
            _prop(t, "internal_added", "237")
            _prop(t, "always_active", "1")

        self._write_subtitles(master, sequence, settings)

        # main_bin follows the sequence tractor so its entry can reference it.
        main_bin = _sub(mlt, "playlist", id="main_bin")
        self._write_doc_properties(main_bin)
        for asset in used_assets:
            chain_id = self._asset_chain_id[asset.id]
            dur_frames = max(1, round(asset.duration * settings.fps_float)) if asset.duration else 1
            _sub(main_bin, "entry", producer=chain_id,
                 **{"in": "00:00:00.000"}, out=frames_to_timecode(dur_frames - 1, settings.fps))
        for pid in self._generated_bin_entries:
            _sub(main_bin, "entry", producer=pid, **{"in": "00:00:00.000"}, out=frames_to_timecode(14999, settings.fps))
        _sub(main_bin, "entry", producer=seq_uuid,
             **{"in": "00:00:00.000"}, out=frames_to_timecode(duration, settings.fps))

        self._write_project_tractor(mlt, master, sequence, settings)

        return mlt

    def _write_project_tractor(self, mlt: ET.Element, sequence_tractor: ET.Element,
                                sequence: Sequence, settings) -> None:
        """Kdenlive's document loader (ProjectItemModel::loadBinPlaylist)
        doesn't find main_bin by scanning the XML tree -- it fetches it via
        MLT's `xml_retain` mechanism off what it calls the "document
        tractor": one more outer <tractor kdenlive:projectTractor="1">
        wrapping the sequence tractor, always the LAST top-level element in
        the file (MLT XML's convention: the last top-level object is the
        default/entry producer). Without this wrapper and main_bin's own
        xml_retain=1 property, the bin is never populated at all, so every
        timeline clip fails Kdenlive's control_uuid-to-bin-clip resolution
        and gets silently stripped -- confirmed against a real project of
        ours doing exactly that, then against Kdenlive's real source
        (src/bin/projectitemmodel.cpp's loadBinPlaylist/loadTractorPlaylist)
        and a real file's own structure to find what was actually missing.
        """
        project_tractor = _sub(mlt, "tractor", id=self.ids.next("tractor"),
                                **{"in": "00:00:00.000"},
                                out=frames_to_timecode(max(1, sequence.duration()), settings.fps))
        _prop(project_tractor, "kdenlive:projectTractor", "1")
        _sub(project_tractor, "track", **{"in": "00:00:00.000"},
             out=frames_to_timecode(max(1, sequence.duration()), settings.fps),
             producer=sequence_tractor.get("id"))

    # ------------------------------------------------------- linked audio -

    def _allocate_linked_audio(self, sequence: Sequence) -> list[Track]:
        """Record which audio track carries each sounding video clip's sound
        (see core.timeline.linked_audio). Returns the file-only extra tracks."""
        placement, extra = allocate_linked_audio(sequence, self.media_index)
        clips = {c.id: c for t in sequence.video_tracks() for c in t.clips}
        self._linked_audio = {cid: (clips[cid], track) for cid, track in placement.items()}
        return extra

    def _write_av_groups(self, master: ET.Element, sequence: Sequence, track_position: dict[str, int]) -> None:
        """Kdenlive ties a clip's picture and sound with an "AVSplit" group.
        A leaf is "<track position, counted without the black background
        track>:<timeline frame>:-1", as in files Kdenlive 26 saves."""
        if not self._linked_audio:
            return
        video_track_of = {c.id: t for t in sequence.video_tracks() for c in t.clips}
        groups = []
        for clip_id, (clip, atrack) in self._linked_audio.items():
            leaves = [
                {"data": f"{track_position[atrack.id] - 1}:{clip.position}:-1", "leaf": "clip", "type": "Leaf"},
                {"data": f"{track_position[video_track_of[clip_id].id] - 1}:{clip.position}:-1", "leaf": "clip", "type": "Leaf"},
            ]
            groups.append({"children": leaves, "type": "AVSplit"})
        _prop(master, "kdenlive:sequenceproperties.groups", json.dumps(groups, indent=4) + "\n")

    def _write_subtitles(self, master: ET.Element, sequence: Sequence, settings) -> None:
        """Kdenlive 26 keeps subtitles in a sibling <name>.kdenlive.ass file.
        The GUI loads them from the sequence's `subtitlesList` property; the
        `avfilter.subtitles` filter burns them in when rendering. Both shapes
        are copied from a project Kdenlive 26.08.3 saved itself. Skipped when
        there is no known target path to place the sibling file next to (see
        to_string's target_path parameter)."""
        if not sequence.subtitles:
            return
        if self._target_path is not None:
            ass_path = Path(str(self._target_path) + ".ass")
        elif self.project.path:
            ass_path = Path(self.project.path + ".ass")
        else:
            return
        ass_path = ass_path.resolve()

        from kdenlive_mcp.core.subtitles.ass import format_ass
        # Optional house style, set with set_project_metadata:
        # subtitle_font, subtitle_bold ("1"/"0"), subtitle_box ("#RRGGBBAA"),
        # subtitle_size (px at 1080p).
        meta = self.project.metadata
        style = {"font": meta.get("subtitle_font", "Arial"),
                 "bold": str(meta.get("subtitle_bold", "0")).lower() in ("1", "true", "yes"),
                 "box": meta.get("subtitle_box", "#000000b0"),
                 "size": int(meta.get("subtitle_size", 52))}
        ass_path.write_text(
            format_ass(sequence.subtitles, settings.fps, width=settings.width, height=settings.height, **style),
            encoding="utf-8",
        )

        subtitles_list = json.dumps([{"file": ass_path.as_posix(), "id": 0, "name": "Subtitles"}], indent=4)
        _prop(master, "kdenlive:sequenceproperties.subtitlesList", subtitles_list + "\n")
        _prop(master, "kdenlive:sequenceproperties.globalSubtitleStyles", "[\n]\n")
        _prop(master, "kdenlive:sequenceproperties.hidesubtitle", "0")

        # Kdenlive's avfilter.subtitles lays text out with libass simple
        # shaping, which drops Thai tone marks stacked over a vowel (นี่ -> นี,
        # ครั้ง -> ครัง). Our own renders use avfilter.ass with complex shaping.
        # Saved projects keep avfilter.subtitles: Kdenlive 26 deletes an
        # avfilter.ass filter on load ("Clip Problems: Effect avfilter.ass
        # Remove") and rebuilds its own, so its own renders still drop them.
        flt = _sub(master, "filter", id=self.ids.next("filter"))
        if self.for_render:
            _prop(flt, "mlt_service", "avfilter.ass")
            _prop(flt, "av.shaping", "complex")
        else:
            _prop(flt, "mlt_service", "avfilter.subtitles")
        _prop(flt, "av.alpha", "1")
        _prop(flt, "internal_added", "237")
        _prop(flt, "av.filename", str(ass_path))
        _prop(flt, "kdenlive:locked", "0")

    def _write_creative_transitions(self, master: ET.Element, sequence: Sequence,
                                     track_position: dict[str, int], settings) -> None:
        """Emits transitions added via sequence.transitions (crossfade, wipe,
        etc. from core.transitions.model) -- distinct from the always-on
        background compositing transitions written above. Each one is
        bounded to its [position, position+duration) span via in/out, unlike
        the always_active background transitions."""
        for t in sequence.transitions:
            a_track = track_position.get(t.a_track) if t.a_track else None
            b_track = track_position.get(t.b_track) if t.b_track else None
            if a_track is None and t.clip_a_id:
                found = sequence.get_clip(t.clip_a_id)
                if found:
                    a_track = track_position.get(found[0].id)
            if b_track is None and t.clip_b_id:
                found = sequence.get_clip(t.clip_b_id)
                if found:
                    b_track = track_position.get(found[0].id)
            if a_track is None or b_track is None:
                raise InvalidOperationError(
                    f"Transition '{t.id}' could not resolve both tracks "
                    f"(a_track={t.a_track!r}, b_track={t.b_track!r}, "
                    f"clip_a_id={t.clip_a_id!r}, clip_b_id={t.clip_b_id!r})",
                )

            el = _sub(master, "transition", id=self.ids.next("transition"),
                      **{"in": frames_to_timecode(t.position, settings.fps)},
                      out=frames_to_timecode(max(t.position, t.position + t.duration - 1), settings.fps))
            _prop(el, "a_track", str(a_track))
            _prop(el, "b_track", str(b_track))
            _prop(el, "mlt_service", t.service)
            _prop(el, "kdenlive_id", t.service)
            for key, value in t.params.items():
                _prop(el, key, str(value))

    # ------------------------------------------------------------- bins --

    def _collect_used_assets(self) -> list[MediaAsset]:
        used_ids: set[str] = set()
        sequence = self.project.active_sequence()
        if sequence:
            for track in sequence.tracks:
                for clip in track.clips:
                    if clip.asset_id:
                        used_ids.add(clip.asset_id)
        assets = []
        for aid in used_ids:
            asset = self.media_index.get(aid)
            if asset is None:
                raise InvalidOperationError(f"Clip references unknown asset '{aid}'; it is not in the media index")
            assets.append(asset)
        return assets

    def _write_doc_properties(self, main_bin: ET.Element) -> None:
        settings = self.project.settings
        project = self.project
        _prop(main_bin, "xml", "was here")
        _prop(main_bin, "kdenlive:docproperties.audioChannels", str(settings.audio_channels))
        _prop(main_bin, "kdenlive:docproperties.documentid", project.id.replace("project_", ""))
        _prop(main_bin, "kdenlive:docproperties.kdenliveversion", "26.04.3")
        _prop(main_bin, "kdenlive:docproperties.profile", profile_name_hint(settings))
        _prop(main_bin, "kdenlive:docproperties.version", "1.1")
        _prop(main_bin, "kdenlive:docproperties.uuid", "{%s}" % _pad_uuid(project.id))
        sequence = project.active_sequence()
        if sequence:
            seq_uuid = "{%s}" % _pad_uuid(project.id)
            _prop(main_bin, "kdenlive:docproperties.opensequences", seq_uuid)
            _prop(main_bin, "kdenlive:docproperties.activetimeline", seq_uuid)
        for key, value in project.metadata.items():
            _prop(main_bin, f"kdenlive:docproperties.{key}", str(value))
        for folder_name, folder_id in self._folder_ids.items():
            _prop(main_bin, f"kdenlive:folder.-1.{folder_id}", folder_name)
        # Required for Kdenlive to find main_bin at all: it's fetched via
        # MLT's xml_retain mechanism off the final project tractor, not by
        # scanning the XML tree for <playlist id="main_bin">. See
        # _write_project_tractor for the other half of this.
        _prop(main_bin, "xml_retain", "1")

    def _write_bin_producer(self, mlt: ET.Element, asset: MediaAsset) -> None:
        settings = self.project.settings
        bin_id = self.ids.next_bin_id()
        control_uuid = "{%s}" % uuid.uuid4()
        self._asset_control_uuid[asset.id] = control_uuid

        if asset.kind == "image":
            producer_id = self.ids.next("producer")
            el = _sub(mlt, "producer", id=producer_id, **{"in": "00:00:00.000"},
                      out=frames_to_timecode(14999, settings.fps))
            _prop(el, "length", "15000")
            _prop(el, "eof", "pause")
            _prop(el, "resource", asset.path)
            _prop(el, "mlt_service", "qimage")
            _prop(el, "kdenlive:id", str(bin_id))
            _prop(el, "kdenlive:control_uuid", control_uuid)
            _prop(el, "kdenlive:clip_type", "5")
            self._asset_chain_id[asset.id] = producer_id
            self._asset_bin_id[asset.id] = bin_id
            return

        dur_frames = max(1, round(asset.duration * settings.fps_float)) if asset.duration else 1
        chain_id = self.ids.next("chain")
        el = _sub(mlt, "chain", id=chain_id, out=frames_to_timecode(dur_frames - 1, settings.fps))
        _prop(el, "length", str(dur_frames))
        _prop(el, "eof", "pause")
        _prop(el, "resource", asset.path)
        _prop(el, "mlt_service", "avformat-novalidate")
        _prop(el, "seekable", "1")
        if asset.has_video:
            _prop(el, "video_index", "0")
        else:
            _prop(el, "video_index", "-1")
        if asset.has_audio:
            _prop(el, "audio_index", "1" if asset.has_video else "0")
        else:
            _prop(el, "audio_index", "-1")
        _prop(el, "kdenlive:id", str(bin_id))
        _prop(el, "kdenlive:control_uuid", control_uuid)
        _prop(el, "kdenlive:folderid", self._folder_id_for(asset))
        if asset.size_bytes:
            _prop(el, "kdenlive:file_size", str(asset.size_bytes))
        self._asset_chain_id[asset.id] = chain_id
        self._asset_bin_id[asset.id] = bin_id

    def _write_placement_producers(self, mlt: ET.Element, sequence: Sequence) -> None:
        """Mints a dedicated chain/producer instance for every individual
        timeline clip placement that references a real asset, duplicating
        the bin chain's properties but as its own XML element.

        This mirrors what real Kdenlive projects always do: main_bin's
        clip entries reference their own producer instances, entirely
        separate from the ones actual timeline playlists reference for the
        same underlying asset (verified directly against a real project:
        a 6-clip project has 3 distinct chain elements per clip -- one for
        the bin, one for its video-track placement, one for its audio-track
        placement). Reusing a single shared chain everywhere (the original,
        simpler approach here) is valid MLT and melt loads it fine, but
        Kdenlive's own GUI project loader does an additional "does this
        timeline clip have a resolvable bin reference" check that a shared
        chain silently fails -- confirmed by hand: Kdenlive strips every
        clip from the timeline on load, with no error, when a chain is
        referenced from more than one playlist. So every clip placement
        gets its own dedicated element instead.
        """
        for track in sequence.tracks:
            for clip in track.clips:
                if not clip.asset_id or clip.clip_type not in ("video", "audio", "image"):
                    continue
                asset = self.media_index.get(clip.asset_id)
                if asset is None:
                    continue
                self._clip_placement_id[clip.id] = self._new_placement_producer(mlt, asset, clip.speed)
                if clip.id in self._linked_audio:
                    self._linked_audio_placement[clip.id] = self._new_placement_producer(mlt, asset, clip.speed)

    def _new_placement_producer(self, mlt: ET.Element, asset: MediaAsset, speed: float = 1.0) -> str:
        """speed != 1.0 wraps the placement in MLT's real `timewarp`
        producer (resource becomes "<speed>:<path>", mlt_service becomes
        "timewarp") -- confirmed by hand with melt that this producer's own
        in/out (and therefore the playlist entry referencing it) must be
        expressed in ITS OWN output frame space, i.e. source_frames/speed,
        not the raw source frame numbers; see _write_track_clips. Images
        have no meaningful playback speed, so this is skipped for them.
        """
        settings = self.project.settings
        bin_id = self._asset_bin_id[asset.id]
        control_uuid = self._asset_control_uuid[asset.id]
        warp = asset.kind != "image" and speed != 1.0

        if asset.kind == "image":
            producer_id = self.ids.next("producer")
            el = _sub(mlt, "producer", id=producer_id, **{"in": "00:00:00.000"},
                      out=frames_to_timecode(14999, settings.fps))
            _prop(el, "length", "15000")
            _prop(el, "eof", "pause")
            _prop(el, "resource", asset.path)
            _prop(el, "mlt_service", "qimage")
            _prop(el, "kdenlive:id", str(bin_id))
            _prop(el, "kdenlive:control_uuid", control_uuid)
            _prop(el, "kdenlive:clip_type", "5")
            return producer_id

        dur_frames = max(1, round(asset.duration * settings.fps_float)) if asset.duration else 1
        warped_dur_frames = max(1, round(dur_frames / abs(speed))) if warp else dur_frames
        chain_tag = "producer" if warp else "chain"
        chain_id = self.ids.next("producer" if warp else "chain")
        el = _sub(mlt, chain_tag, id=chain_id, out=frames_to_timecode(warped_dur_frames - 1, settings.fps))
        _prop(el, "length", str(warped_dur_frames))
        _prop(el, "eof", "pause")
        if warp:
            _prop(el, "resource", f"{speed:g}:{asset.path}")
            _prop(el, "mlt_service", "timewarp")
        else:
            _prop(el, "resource", asset.path)
            _prop(el, "mlt_service", "avformat-novalidate")
        _prop(el, "seekable", "1")
        _prop(el, "video_index", "0" if asset.has_video else "-1")
        _prop(el, "audio_index", ("1" if asset.has_video else "0") if asset.has_audio else "-1")
        _prop(el, "kdenlive:control_uuid", control_uuid)
        _prop(el, "kdenlive:id", str(bin_id))
        _prop(el, "kdenlive:folderid", self._folder_id_for(asset))
        if asset.size_bytes:
            _prop(el, "kdenlive:file_size", str(asset.size_bytes))
        return chain_id

    def _generated_producer(self, mlt: ET.Element, resource: str, bin_id: int, control_uuid: str,
                            text: str | None = None) -> str:
        """A color-service producer carrying Kdenlive's bin identity
        (clip_type 2 = color clip). Without kdenlive:id/control_uuid,
        Kdenlive 26 strips the placement on load ("Timeline clip without
        bin reference found and removed") -- seen on a real project."""
        settings = self.project.settings
        pid = self.ids.next("producer")
        el = _sub(mlt, "producer", id=pid, **{"in": "00:00:00.000"}, out=frames_to_timecode(14999, settings.fps))
        _prop(el, "length", "15000")
        _prop(el, "eof", "pause")
        _prop(el, "resource", resource)
        _prop(el, "aspect_ratio", "1")
        _prop(el, "mlt_service", "color")
        _prop(el, "mlt_image_format", "rgb")
        _prop(el, "kdenlive:id", str(bin_id))
        _prop(el, "kdenlive:control_uuid", control_uuid)
        _prop(el, "kdenlive:clip_type", "2")
        _prop(el, "kdenlive:duration", frames_to_timecode(15000, settings.fps))
        _prop(el, "kdenlive:folderid", "-1")
        if text is not None:
            flt = _sub(el, "filter", id=self.ids.next("filter"))
            _prop(flt, "argument", text)
            _prop(flt, "geometry", "0%,0%:100%,100%:100")
            _prop(flt, "family", "Sans")
            _prop(flt, "size", str(round(settings.height * 0.08)))
            _prop(flt, "weight", "500")
            _prop(flt, "fgcolour", "0xffffffff")
            _prop(flt, "olcolour", "0x000000ff")
            _prop(flt, "outline", "2")
            _prop(flt, "halign", "center")
            _prop(flt, "valign", "middle")
            _prop(flt, "mlt_service", "dynamictext")
        return pid

    def _write_text_and_color_producers(self, mlt: ET.Element) -> None:
        """Color and text clips become bin clips: one bin producer per
        color (or per text clip) listed in main_bin, plus a dedicated
        producer per placement -- the same "one instance per placement"
        rule as _write_placement_producers."""
        sequence = self.project.active_sequence()
        if not sequence:
            return
        bins: dict[tuple, tuple[int, str]] = {}
        for track in sequence.tracks:
            for clip in track.clips:
                if clip.clip_type not in ("color", "text"):
                    continue
                if clip.clip_type == "color":
                    resource, text, key = _color_to_mlt(clip.color), None, ("color", _color_to_mlt(clip.color))
                else:
                    resource, text, key = "0x00000000", clip.text_content or "", ("text", clip.id)
                if key not in bins:
                    bins[key] = (self.ids.next_bin_id(), "{%s}" % uuid.uuid4())
                    bin_pid = self._generated_producer(mlt, resource, *bins[key], text=text)
                    self._generated_bin_entries.append(bin_pid)
                bin_id, control_uuid = bins[key]
                pid = self._generated_producer(mlt, resource, bin_id, control_uuid, text=text)
                self._color_producer_id[f"__{clip.clip_type}__{clip.id}"] = pid
                self._generated_bin_id[clip.id] = bin_id

    def _producer_ref(self, clip: Clip) -> str:
        if clip.clip_type == "color":
            return self._color_producer_id[f"__color__{clip.id}"]
        if clip.clip_type == "text":
            return self._color_producer_id[f"__text__{clip.id}"]
        if clip.asset_id:
            return self._clip_placement_id[clip.id]
        raise InvalidOperationError(f"Clip '{clip.id}' has no asset and is not a color/text clip")

    # --------------------------------------------------------- playlists -

    def _write_track_clips(self, playlist: ET.Element, track: Track, settings) -> None:
        # (clip, is_linked_audio): this track's own clips plus the sound of
        # any video clips allocated to it.
        items = [(c, False) for c in track.clips]
        items += [(c, True) for c, t in self._linked_audio.values() if t.id == track.id]
        audio_services = _audio_effect_services()
        cursor = 0
        for clip, linked in sorted(items, key=lambda item: item[0].position):
            gap = clip.position - cursor
            if gap > 0:
                _sub(playlist, "blank", length=str(gap))
            elif gap < 0:
                raise InvalidOperationError(
                    f"Overlapping clips on track '{track.id}' at frame {clip.position}",
                )
            if linked:
                producer_ref = self._linked_audio_placement[clip.id]
                effects = [e for e in clip.effects if e.service in audio_services]
            elif clip.id in self._linked_audio:
                producer_ref = self._producer_ref(clip)
                effects = [e for e in clip.effects if e.service not in audio_services]
            else:
                producer_ref = self._producer_ref(clip)
                effects = clip.effects
            warped = bool(clip.asset_id) and clip.clip_type != "image" and clip.speed != 1.0
            if warped:
                # The referenced producer is a timewarp wrapper (see
                # _new_placement_producer); its own frame numbering is
                # source_frames/speed, confirmed by hand against melt --
                # the entry's in/out must be expressed in that space, not
                # raw source frame numbers.
                entry_in = round(clip.in_point / abs(clip.speed))
                entry_out = max(entry_in, round(clip.out_point / abs(clip.speed)) - 1)
            else:
                entry_in = clip.in_point
                entry_out = max(clip.in_point, clip.out_point - 1)
            entry = _sub(playlist, "entry", producer=producer_ref,
                         **{"in": frames_to_timecode(entry_in, settings.fps)},
                         out=frames_to_timecode(entry_out, settings.fps))
            bin_id = self._asset_bin_id.get(clip.asset_id) if clip.asset_id else self._generated_bin_id.get(clip.id)
            if bin_id is not None:
                _prop(entry, "kdenlive:id", str(bin_id))
            for effect in effects:
                if not effect.enabled and not effect.keyframed_params and not effect.params:
                    continue
                # in/out = the entry's: MLT times a filter's keyframes from
                # its own in point, so without them keyframes count from the
                # source's frame 0 and a clip that starts mid-source sees only
                # the last keyframe. Kdenlive writes clip effects this way.
                flt = _sub(entry, "filter", id=self.ids.next("filter"), **{"in": entry.get("in")}, out=entry.get("out"))
                self._keyframe_track_to_filter_props(flt, effect, settings)
            cursor = clip.end

    def _write_audio_mix_filters(self, tractor: ET.Element, *, muted: bool) -> None:
        f0 = _sub(tractor, "filter", id=self.ids.next("filter"))
        _prop(f0, "window", "75")
        _prop(f0, "max_gain", "20dB")
        _prop(f0, "channel_mask", "-1")
        _prop(f0, "mlt_service", "volume")
        _prop(f0, "internal_added", "237")
        _prop(f0, "disable", "0" if muted else "1")
        if muted:
            _prop(f0, "level", "-1000")

        f1 = _sub(tractor, "filter", id=self.ids.next("filter"))
        _prop(f1, "channel", "-1")
        _prop(f1, "mlt_service", "panner")
        _prop(f1, "internal_added", "237")
        _prop(f1, "start", "0.5")
        _prop(f1, "disable", "1")

        f2 = _sub(tractor, "filter", id=self.ids.next("filter"))
        _prop(f2, "iec_scale", "0")
        _prop(f2, "mlt_service", "audiolevel")
        _prop(f2, "internal_added", "237")
        _prop(f2, "dbpeak", "1")
        _prop(f2, "disable", "1")

    # ------------------------------------------------------------ effects

    def _keyframe_track_to_filter_props(self, flt: ET.Element, effect: EffectInstance, settings) -> None:
        for param_name, kf_track in effect.keyframed_params.items():
            sampled_track = KeyframeTrack(param_name=param_name, keyframes=sample_track(kf_track))
            anim = ";".join(f"{kf.frame}={_fmt_value(kf.value)}" for kf in sampled_track.keyframes)
            _prop(flt, param_name, anim)
        for param_name, value in effect.params.items():
            if param_name in effect.keyframed_params:
                continue
            _prop(flt, param_name, _fmt_value(value))
        kdenlive_id = effect.kdenlive_id or effect.service
        # Parameters Kdenlive's effect definition has and we left unset
        # (Transform: compositing, distort, rotate_anchor). Kdenlive adds
        # them on load and flags the project modified.
        definition = get_effect_catalog().get(kdenlive_id)
        written = set(effect.keyframed_params) | set(effect.params)
        for param in definition.parameters if definition else []:
            name, default = param.get("name"), param.get("default")
            if name and name not in written and default is not None and "%" not in str(default):
                _prop(flt, name, str(default))
        _prop(flt, "mlt_service", effect.service)
        _prop(flt, "kdenlive_id", kdenlive_id)
        if not effect.enabled:
            _prop(flt, "disable", "1")


def _pad_uuid(project_id: str) -> str:
    """Kdenlive sequence tractor ids are `{uuid}`-formatted; we don't need
    real UUID entropy here (new_id already used uuid4 hex), just the
    canonical 8-4-4-4-12 grouping so it looks/parses like one."""
    hexpart = (project_id.replace("project_", "").replace("seq_", "") + "0" * 32)[:32]
    return f"{hexpart[0:8]}-{hexpart[8:12]}-{hexpart[12:16]}-{hexpart[16:20]}-{hexpart[20:32]}"
