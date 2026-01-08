from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Use absolute path to websocket_data
# This way FastAPI can find the files regardless of where it's started from
BASE = Path("/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/websocket_data")
DIRS = {
    "images": BASE / "images",
    "overlays": BASE / "overlays",
    "meshes": BASE / "meshes",
}

# Pattern for extracting frame number from filename
# Format: {camera_id}_track{track_id}_entry{entry_index}_frame{frame_num}.ext
FRAME_RE = re.compile(r"_frame(\d+)")

def extract_frame_no(name: str):
    """Extract frame number from filename"""
    m = FRAME_RE.search(name)
    return int(m.group(1)) if m else -1

@app.get("/files")
def list_files(
    camera_id: str,
    track_id: str,
    entry_index: int | None = None,
    kind: str = "overlays",      # images | overlays | meshes_bin | meshes_obj
    limit: int = 200,
):
    """
    List files for a specific camera, track, and entry combination.

    Args:
        camera_id: Camera identifier (e.g., "3", "cam1")
        track_id: Person tracking ID (e.g., "50")
        entry_index: Entry/session index (optional, if None returns all entries)
        kind: Type of files to retrieve
        limit: Maximum number of files to return

    Returns:
        JSON with count and list of filenames

    Example:
        /files?camera_id=3&track_id=50&entry_index=0&kind=overlays
        Returns files matching: 3_track50_entry0_frame*.jpg
    """
    if kind not in ("images", "overlays", "meshes_bin", "meshes_obj"):
        raise HTTPException(400, "bad kind")

    # Determine directory and file extension based on kind
    if kind == "images":
        root, ends = DIRS["images"], ".jpg"
    elif kind == "overlays":
        root, ends = DIRS["overlays"], "_overlay.jpg"
    elif kind == "meshes_bin":
        root, ends = DIRS["meshes"], ".bin"
    else:
        root, ends = DIRS["meshes"], ".obj"

    # Build filename prefix based on whether entry_index is specified
    # Pipeline generates: {camera_id}_track{track_id}_entry{entry_index}_frame{num}.ext
    if entry_index is None:
        # Match all entries for this camera and track
        prefix = f"{camera_id}_track{track_id}_entry"
    else:
        # Match specific entry
        prefix = f"{camera_id}_track{track_id}_entry{entry_index}_"

    # Find all matching files
    if not root.exists():
        return {"count": 0, "files": [], "error": f"Directory does not exist: {root}"}

    files = [p.name for p in root.glob(prefix + "*" + ends)]

    # Sort by frame number (ascending order)
    files.sort(key=extract_frame_no)

    return {
        "count": len(files),
        "files": files[:limit],
        "camera_id": camera_id,
        "track_id": track_id,
        "entry_index": entry_index,
        "kind": kind
    }

@app.get("/files/{kind}/{filename}")
def get_file(kind: str, filename: str):
    """
    Retrieve a specific file by filename.

    Args:
        kind: Type of file (images, overlays, meshes)
        filename: Name of the file

    Returns:
        The requested file

    Example:
        /files/overlays/3_track50_entry0_frame0001_overlay.jpg
    """
    if kind not in ("images", "overlays", "meshes"):
        raise HTTPException(400, "bad kind")

    path = DIRS[kind] / filename
    if not path.exists():
        raise HTTPException(404, "not found")

    return FileResponse(str(path))

@app.get("/")
def root():
    """API status endpoint"""
    return {
        "status": "running",
        "api": "frames_api",
        "version": "1.0",
        "endpoints": {
            "list_files": "/files?camera_id=X&track_id=Y&entry_index=Z&kind=overlays",
            "get_file": "/files/{kind}/{filename}"
        }
    }
