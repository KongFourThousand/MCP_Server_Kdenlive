"""Snapshot storage for projects.

Upstream's .gitignore rule `snapshots/` also matched this source package, so
it never reached the repo. This is a local reimplementation of the four
methods snapshot_tools.py calls. Snapshots are JSON files under
Config.snapshots_dir/<project_id>/<snapshot_id>.json.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from kdenlive_mcp.config import get_config
from kdenlive_mcp.core.assets.model import MediaAsset, MediaIndex
from kdenlive_mcp.core.timeline.model import Project
from kdenlive_mcp.core.timeline.serialize import project_from_dict, project_to_dict
from kdenlive_mcp.errors import SnapshotNotFoundError


@dataclass
class SnapshotInfo:
    id: str
    project_id: str
    label: str
    created_at: float
    clip_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def _clip_count(project_dict: dict) -> int:
    return sum(
        len(track.get("clips", []))
        for seq in project_dict.get("sequences", [])
        for track in seq.get("tracks", [])
    )


class SnapshotManager:
    def __init__(self, root: Path | None = None):
        self._root = root

    @property
    def root(self) -> Path:
        return self._root or get_config().snapshots_dir

    def _dir(self, project_id: str) -> Path:
        return self.root / project_id

    def _load(self, project_id: str, snapshot_id: str) -> dict:
        path = self._dir(project_id) / f"{snapshot_id}.json"
        if not path.exists():
            raise SnapshotNotFoundError(
                f"Snapshot '{snapshot_id}' not found for project '{project_id}'",
                suggestion="Call list_snapshots to see available ids.",
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def create_snapshot(self, project: Project, media_index: MediaIndex, *, label: str = "") -> SnapshotInfo:
        project_dict = project_to_dict(project)
        info = SnapshotInfo(
            id=f"snap_{uuid.uuid4().hex[:10]}",
            project_id=project.id,
            label=label,
            created_at=time.time(),
            clip_count=_clip_count(project_dict),
        )
        payload = {
            "info": info.to_dict(),
            "project": project_dict,
            "media": [a.to_dict() for a in media_index.list()],
        }
        folder = self._dir(project.id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{info.id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return info

    def list_snapshots(self, project_id: str) -> list[SnapshotInfo]:
        folder = self._dir(project_id)
        if not folder.exists():
            return []
        infos = [
            SnapshotInfo(**json.loads(p.read_text(encoding="utf-8"))["info"])
            for p in folder.glob("snap_*.json")
        ]
        return sorted(infos, key=lambda i: i.created_at)

    def restore_snapshot(self, project_id: str, snapshot_id: str) -> tuple[Project, MediaIndex]:
        payload = self._load(project_id, snapshot_id)
        index = MediaIndex(None)
        for raw in payload.get("media", []):
            index.upsert(MediaAsset.from_dict(raw))
        return project_from_dict(payload["project"]), index

    def compare_snapshots(self, project_id: str, snapshot_id_a: str, snapshot_id_b: str) -> dict:
        a = self._load(project_id, snapshot_id_a)["project"]
        b = self._load(project_id, snapshot_id_b)["project"]

        def clips(p: dict) -> dict[str, dict]:
            return {
                c["id"]: c
                for seq in p.get("sequences", [])
                for track in seq.get("tracks", [])
                for c in track.get("clips", [])
            }

        ca, cb = clips(a), clips(b)
        return {
            "added_clips": sorted(set(cb) - set(ca)),
            "removed_clips": sorted(set(ca) - set(cb)),
            "changed_clips": sorted(k for k in set(ca) & set(cb) if ca[k] != cb[k]),
            "clip_count": {"a": len(ca), "b": len(cb)},
            "settings_changed": a.get("settings") != b.get("settings"),
        }
