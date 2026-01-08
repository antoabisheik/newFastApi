"""
Optimized FastAPI - Returns compressed archives instead of individual file URLs
Efficient for Flutter/mobile apps
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import re
import zipfile
import io
import json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Use absolute path to websocket_data
BASE = Path("/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/websocket_data")
DIRS = {
    "images": BASE / "images",
    "overlays": BASE / "overlays",
    "meshes": BASE / "meshes",
}

FRAME_RE = re.compile(r"_frame(\d+)")

def extract_frame_no(name: str):
    """Extract frame number from filename"""
    m = FRAME_RE.search(name)
    return int(m.group(1)) if m else -1


def get_matching_files(camera_id: str, track_id: str, entry_index: int | None, kind: str):
    """Helper function to get matching files"""
    # Determine directory and file extension
    if kind == "images":
        root, ends = DIRS["images"], ".jpg"
    elif kind == "overlays":
        root, ends = DIRS["overlays"], "_overlay.jpg"
    elif kind == "meshes_bin":
        root, ends = DIRS["meshes"], ".bin"
    else:
        root, ends = DIRS["meshes"], ".obj"

    # Build filename prefix
    if entry_index is None:
        prefix = f"{camera_id}_track{track_id}_entry"
    else:
        prefix = f"{camera_id}_track{track_id}_entry{entry_index}_"

    # Find all matching files
    if not root.exists():
        return []

    files = [p for p in root.glob(prefix + "*" + ends)]
    files.sort(key=lambda x: extract_frame_no(x.name))

    return files


@app.get("/files")
def list_files(
    camera_id: str,
    track_id: str,
    entry_index: int | None = None,
    kind: str = "overlays",
    limit: int = 200,
):
    """List files (original endpoint - kept for compatibility)"""
    if kind not in ("images", "overlays", "meshes_bin", "meshes_obj"):
        raise HTTPException(400, "bad kind")

    files = get_matching_files(camera_id, track_id, entry_index, kind)

    return {
        "count": len(files),
        "files": [f.name for f in files[:limit]],
        "camera_id": camera_id,
        "track_id": track_id,
        "entry_index": entry_index,
        "kind": kind
    }


@app.get("/download/zip")
def download_zip(
    camera_id: str,
    track_id: str,
    entry_index: int | None = None,
    kind: str = "overlays",
):
    """
    Download all matching files as a single ZIP archive

    This is MUCH more efficient than downloading individual files!

    Example:
        /download/zip?camera_id=cam_3&track_id=124&entry_index=1&kind=meshes_bin

    Returns: ZIP file containing all matching .bin files
    """
    if kind not in ("images", "overlays", "meshes_bin", "meshes_obj"):
        raise HTTPException(400, "bad kind")

    files = get_matching_files(camera_id, track_id, entry_index, kind)

    if not files:
        raise HTTPException(404, "No files found")

    # Create ZIP in memory
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in files:
            # Add file to ZIP with just the filename (no full path)
            zip_file.write(file_path, arcname=file_path.name)

    # Reset buffer position
    zip_buffer.seek(0)

    # Generate filename
    zip_filename = f"{camera_id}_track{track_id}_entry{entry_index}_{kind}.zip"

    # Return ZIP as streaming response
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename={zip_filename}",
            "X-File-Count": str(len(files))
        }
    )


@app.get("/download/manifest")
def download_with_manifest(
    camera_id: str,
    track_id: str,
    entry_index: int | None = None,
    kind: str = "overlays",
):
    """
    Returns a manifest JSON with file metadata + base64 encoded small files
    OR download URLs for larger files

    Best for: Mixed content (some files embedded, large files as URLs)

    Example response:
    {
        "camera_id": "cam_3",
        "track_id": 124,
        "entry_index": 1,
        "kind": "meshes_bin",
        "total_count": 25,
        "files": [
            {
                "filename": "cam_3_track124_entry1_frame0001.bin",
                "frame_number": 1,
                "size": 20784,
                "data": "base64encodeddata...",  // For small files
                "url": null
            },
            {
                "filename": "cam_3_track124_entry1_frame0002.bin",
                "frame_number": 2,
                "size": 20928,
                "data": null,
                "url": "/files/meshes/cam_3_track124_entry1_frame0002.bin"  // For large files
            }
        ]
    }
    """
    import base64

    if kind not in ("images", "overlays", "meshes_bin", "meshes_obj"):
        raise HTTPException(400, "bad kind")

    files = get_matching_files(camera_id, track_id, entry_index, kind)

    if not files:
        raise HTTPException(404, "No files found")

    # Determine if files should be embedded or linked
    MAX_EMBED_SIZE = 100 * 1024  # 100KB - embed files smaller than this

    manifest = {
        "camera_id": camera_id,
        "track_id": track_id,
        "entry_index": entry_index,
        "kind": kind,
        "total_count": len(files),
        "files": []
    }

    kind_path_map = {
        "images": "images",
        "overlays": "overlays",
        "meshes_bin": "meshes",
        "meshes_obj": "meshes"
    }

    for file_path in files:
        file_size = file_path.stat().st_size
        frame_num = extract_frame_no(file_path.name)

        file_info = {
            "filename": file_path.name,
            "frame_number": frame_num,
            "size": file_size,
        }

        # Embed small files as base64
        if file_size <= MAX_EMBED_SIZE:
            with open(file_path, 'rb') as f:
                file_data = base64.b64encode(f.read()).decode('utf-8')
            file_info["data"] = file_data
            file_info["url"] = None
        else:
            # Large files get download URL
            file_info["data"] = None
            file_info["url"] = f"/files/{kind_path_map[kind]}/{file_path.name}"

        manifest["files"].append(file_info)

    return manifest


@app.get("/download/batch")
def download_batch(
    camera_id: str,
    track_id: str,
    entry_index: int | None = None,
    include_overlays: bool = True,
    include_meshes: bool = True,
    include_images: bool = False,
):
    """
    Download multiple file types in a single ZIP archive

    Perfect for getting everything at once!

    Example:
        /download/batch?camera_id=cam_3&track_id=124&entry_index=1&include_overlays=true&include_meshes=true

    Returns: ZIP with folder structure:
        overlays/
            cam_3_track124_entry1_frame0001_overlay.jpg
            ...
        meshes/
            cam_3_track124_entry1_frame0001.bin
            ...
    """
    zip_buffer = io.BytesIO()
    total_files = 0

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add overlays
        if include_overlays:
            files = get_matching_files(camera_id, track_id, entry_index, "overlays")
            for file_path in files:
                zip_file.write(file_path, arcname=f"overlays/{file_path.name}")
                total_files += 1

        # Add meshes
        if include_meshes:
            files = get_matching_files(camera_id, track_id, entry_index, "meshes_bin")
            for file_path in files:
                zip_file.write(file_path, arcname=f"meshes/{file_path.name}")
                total_files += 1

        # Add images (optional, usually large)
        if include_images:
            files = get_matching_files(camera_id, track_id, entry_index, "images")
            for file_path in files:
                zip_file.write(file_path, arcname=f"images/{file_path.name}")
                total_files += 1

    if total_files == 0:
        raise HTTPException(404, "No files found")

    zip_buffer.seek(0)
    zip_filename = f"{camera_id}_track{track_id}_entry{entry_index}_complete.zip"

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename={zip_filename}",
            "X-Total-Files": str(total_files)
        }
    )


@app.get("/files/{kind}/{filename}")
def get_file(kind: str, filename: str):
    """Get individual file (kept for compatibility)"""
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
        "api": "frames_api_optimized",
        "version": "2.0",
        "endpoints": {
            "list_files": "/files?camera_id=X&track_id=Y&entry_index=Z&kind=overlays",
            "download_zip": "/download/zip?camera_id=X&track_id=Y&entry_index=Z&kind=meshes_bin (RECOMMENDED)",
            "download_manifest": "/download/manifest?camera_id=X&track_id=Y&entry_index=Z&kind=overlays",
            "download_batch": "/download/batch?camera_id=X&track_id=Y&entry_index=Z&include_overlays=true&include_meshes=true",
            "get_file": "/files/{kind}/{filename}"
        },
        "recommendations": {
            "flutter_mobile": "Use /download/zip for best performance",
            "web_app": "Use /download/manifest for progressive loading",
            "bulk_download": "Use /download/batch to get everything at once"
        }
    }
