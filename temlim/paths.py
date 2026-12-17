"""Repository locations. Raw recordings are read-only; every derived output goes under results/."""
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent                                 # repository root
DATA = ROOT / "data"
LOCAL = ROOT / "Local"                         # per-workspace private configuration
RECORDINGS = DATA / "recordings"                  # development recordings, CSV exports (read-only)
LIBRARY = DATA / "library"                        # performer takes and models
OUT_ROOT = ROOT / "results" / "development"       # studies on the development recordings
EVALUATION_ROOT = ROOT / "results" / "evaluation" # recording scripts, link and latency tests, metrics

# Development recordings with a performer-declared order and rest-gate sections (ground truth).
GT_SESSIONS = ("F02", "F03", "P01", "P02")
# Development recordings without ground truth; used only as unlabelled training material.
UNLABELLED = ("F01b", "T01", "T02", "T03")


def recording_dir(session):
    name = session if session.startswith(("Live_", "Tutting_")) else f"Live_{session}"
    return RECORDINGS / name


def structure_file(session):
    return RECORDINGS / f"{session}_structure.json"
