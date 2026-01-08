# Quick Start: Frames API Integration

## TL;DR

Your pipeline generates files like: `3_track50_entry0_frame0001_overlay.jpg`

FastAPI now serves them correctly. No pipeline changes needed!

## Setup (2 steps)

### 1. Start FastAPI Server
```bash
cd /path/to/CameraHMR/FastApi
uvicorn frames_api:app --host 0.0.0.0 --port 8000
```

### 2. Add to Django settings.py
```python
FRAMES_API_URL = "http://192.168.0.107:8000"
```

## Django View Changes

Add these lines to your `SessionFramesView`:

```python
# After getting camera_id, track_id from ExerciseLog
entry_index = getattr(latest_log, "entry_index", 0)
frames_api_url = getattr(settings, "FRAMES_API_URL", "http://192.168.0.107:8000")

# Add to response
return Response({
    # ... existing fields ...
    "entry_index": entry_index,
    "frames_api_url": f"{frames_api_url}/files?camera_id={camera_id}&track_id={track_id}&entry_index={entry_index}&kind=overlays"
})
```

## Frontend Usage

```javascript
// 1. Get session from Django
const session = await fetch('/api/session-frames/', {
    method: 'POST',
    body: JSON.stringify({ email, name })
}).then(r => r.json());

// 2. Fetch frames from FastAPI
const frames = await fetch(session.frames_api_url).then(r => r.json());

// 3. Display frames
frames.files.forEach(filename => {
    const imgUrl = `${session.frames_api_url.split('?')[0]}/overlays/${filename}`;
    // Use imgUrl in <img> tag
});
```

## API Examples

### List Frames
```bash
# Get all overlay frames for camera 3, track 50, entry 0
curl "http://localhost:8000/files?camera_id=3&track_id=50&entry_index=0&kind=overlays"
```

### Get Specific Frame
```bash
# Download a specific frame
curl "http://localhost:8000/files/overlays/3_track50_entry0_frame0001_overlay.jpg" -o frame.jpg
```

### Available Kinds
- `images` - Original frames
- `overlays` - SMPL overlay (default)
- `meshes_bin` - Binary mesh files
- `meshes_obj` - OBJ mesh files

## File Format Reference

**Pipeline generates:**
```
{camera_id}_track{track_id}_entry{entry_index}_frame{number}.ext
```

**Examples:**
- `3_track50_entry0_frame0001.jpg` (image)
- `3_track50_entry0_frame0001_overlay.jpg` (overlay)
- `3_track50_entry0_frame0001.bin` (mesh)

**Important:** Use `camera_id="3"` in API calls, NOT `"cam_3"`

## Full Documentation

See [DJANGO_FASTAPI_INTEGRATION_GUIDE.md](DJANGO_FASTAPI_INTEGRATION_GUIDE.md) for:
- Complete Django view example
- React component example
- Troubleshooting guide
- API reference
