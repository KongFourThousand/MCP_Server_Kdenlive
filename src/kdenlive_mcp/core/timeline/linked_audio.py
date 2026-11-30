"""Where a video clip's own sound goes.

The model keeps a video clip whose media has sound as one clip. In the
.kdenlive file (and so in Kdenlive) that sound is a linked clip on an audio
track, the way Kdenlive stores it: Kdenlive mutes video tracks
(hide="audio") whenever it saves. This module picks that audio track, so the
writer and the tools that report it agree.
"""

from __future__ import annotations

from kdenlive_mcp.core.assets.model import MediaIndex
from kdenlive_mcp.core.timeline.model import Clip, Sequence, Track


def has_linked_audio(clip: Clip, media_index: MediaIndex) -> bool:
    if clip.clip_type != "video" or not clip.asset_id or clip.metadata.get("audio_detached"):
        return False
    asset = media_index.get(clip.asset_id)
    return bool(asset and asset.kind != "image" and asset.has_audio)


def allocate_linked_audio(sequence: Sequence, media_index: MediaIndex) -> tuple[dict[str, Track], list[Track]]:
    """Map each sounding video clip to an audio track free over its span:
    the one numbered like its video track (V1 -> A1) if free, else any free
    one, else a new track that exists only in the written file. Returns
    ({video clip id: audio track}, those new tracks)."""
    audio = list(sequence.audio_tracks())
    extra: list[Track] = []
    busy: dict[str, list[tuple[int, int]]] = {t.id: [(c.position, c.end) for c in t.clips] for t in audio}
    placement: dict[str, Track] = {}

    def free(track: Track, start: int, end: int) -> bool:
        return all(end <= s or start >= e for s, e in busy[track.id])

    for vtrack in sequence.video_tracks():
        for clip in vtrack.sorted_clips():
            if not has_linked_audio(clip, media_index):
                continue
            candidates = sorted([*audio, *extra], key=lambda t: (t.index != vtrack.index, t.index))
            target = next((t for t in candidates if free(t, clip.position, clip.end)), None)
            if target is None:
                n = len(audio) + len(extra)
                target = Track(id=f"linked_audio_{n}", index=n, track_type="audio", name=f"A{n + 1}")
                extra.append(target)
                busy[target.id] = []
            busy[target.id].append((clip.position, clip.end))
            placement[clip.id] = target
    return placement, extra
