"""Where one gig's files live.

Runtime data is `<media home>/crowd/<slug>/` so Studio sees the assets and deleting the folder removes the
night. `CROWD_DATA_ROOT` replaces `<media home>/crowd`: tests and `simulate` point it at a temp folder.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def data_root() -> Path:
    if root := os.environ.get("CROWD_DATA_ROOT"):
        return Path(root)
    media = os.environ.get("WZRD_MEDIA_ROOT")
    return (Path(media) if media else Path.home() / "WZRD" / "media") / "crowd"


def gig_folder(slug: str) -> Path:
    """A gig's seed `gig.yaml` + `brief.md`. A real gig belongs to its show: `<projects>/<show>/gigs/<slug>/`, kept out
    of git with the rest of the show (`WZRD_PROJECTS_ROOT` moves the projects root, as in WZRD). The repo's
    `crowd/gigs/<slug>/` holds the test gigs. `CROWD_GIGS_DIR` replaces both, for tests."""
    if root := os.environ.get("CROWD_GIGS_DIR"):
        return Path(root) / slug
    repo = Path(__file__).resolve().parents[3]
    projects = Path(os.environ.get("WZRD_PROJECTS_ROOT") or repo / "projects").expanduser()
    found = sorted(projects.glob(f"*/gigs/{slug}/gig.yaml"))
    if len(found) > 1:
        raise ValueError(f"gig {slug} is in more than one show: {', '.join(str(p.parent) for p in found)}")
    return found[0].parent if found else repo / "crowd" / "gigs" / slug


@dataclass(frozen=True)
class GigPaths:
    root: Path

    @classmethod
    def for_slug(cls, slug: str) -> GigPaths:
        return cls(data_root() / slug)

    @property
    def db(self) -> Path:
        return self.root / "gig.sqlite"

    @property
    def surface(self) -> Path:
        return self.root / "surface"

    @property
    def pieces(self) -> Path:
        return self.root / "pieces"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    def inbox(self, idea: str) -> Path:
        return self.root / "inbox" / idea

    def piece(self, idea: str) -> Path:
        return self.pieces / idea

    def run_log(self, idea: str) -> Path:
        return self.runs / f"{idea}.jsonl"

    def run_dir(self, run_id: int) -> Path:
        """A Maker's cwd: empty on purpose, so no repo `CLAUDE.md` is picked up."""
        return self.runs / f"run-{run_id}"

    def make(self) -> None:
        for folder in (self.root, self.surface, self.pieces, self.runs, self.root / "inbox"):
            folder.mkdir(parents=True, exist_ok=True)
