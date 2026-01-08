# Django FastAPI Integration Guide

## Problem Analysis

Your current system has these components:
1. **WebSocket Pipeline** - Generates SMPL mesh files with format: `{camera_id}_track{track_id}_entry{entry_index}_frame{num}.ext`
2. **FastAPI Server** - Lists and serves these files
3. **Django View (`SessionFramesView`)** - Returns session metadata including `camera_id`, `track_id`, and `entry_index`

The issue was that the FastAPI wasn't correctly matching the pipeline's filename format.

## What Was Fixed

### FastAPI Changes ([frames_api.py](FastApi/frames_api.py))

✅ **Removed timestamp parsing** (pipeline doesn't generate timestamps)
✅ **Simplified filename matching** to match actual pipeline output
✅ **Added better error handling** and debug info
✅ **Documented the expected format**

**Current filename format from pipeline:**
```
{camera_id}_track{track_id}_entry{entry_index}_frame{frame_num}.ext
```

**Examples:**
- `3_track50_entry0_frame0001.jpg` (image)
- `3_track50_entry0_frame0001_overlay.jpg` (overlay)
- `3_track50_entry0_frame0001.obj` (mesh OBJ)
- `3_track50_entry0_frame0001.bin` (mesh binary)

## Django View Update

Your current `SessionFramesView` returns the right data, but you need to ensure the **frontend knows how to fetch frames**.

### Current Django Response (Good!)

```python
return Response({
    "email": email,
    "name": name,
    "session_id": session_id,
    "camera_id": camera_id,        # ✅ This is correct
    "track_id": int(track_id),     # ✅ This is correct
    "ws_url": ws_url,
    "subscribe": subscribe_payload,
    "picked_from_log_id": getattr(latest_log, "id", None),
    "picked_from_log_created_at": str(getattr(latest_log, "created_at", None)),
}, status=200)
```

### Enhanced Django View (Recommended)

Add FastAPI URL and frame fetching info to help the frontend:

```python
class SessionFramesView(APIView):
    """
    POST {email, name, session_id?} ->
      resolve session ->
      find latest ExerciseLog for this person in this session window ->
      return ws_url + subscribe payload + frames API info
    """

    def post(self, request):
        email = (request.data.get("email") or "").strip()
        name  = (request.data.get("name") or "").strip()
        session_id_in = (request.data.get("session_id") or "").strip()

        if not email or not name:
            return Response({"detail": "email and name are required"}, status=400)

        # -------------------------
        # 1) Resolve session
        # -------------------------
        if session_id_in:
            try:
                sid = uuid.UUID(session_id_in)
            except (ValueError, TypeError):
                return Response({"detail": "session_id must be a valid UUID"}, status=400)

            session = (
                WorkoutSession.objects
                .filter(id=sid, email=email, name__iexact=name)
                .first()
            )
            if not session:
                return Response({"detail": "session not found for this email+name+session_id"}, status=404)
        else:
            session = (
                WorkoutSession.objects
                .filter(email=email, name__iexact=name)
                .order_by("-created_at", "-id")
                .first()
            )
            if not session:
                return Response({"detail": "No session found for this email+name"}, status=404)

        session_id = str(session.id)

        # -------------------------
        # 2) Build time window
        # -------------------------
        session_start = session.created_at
        if session_start is None:
            session_start = timezone.now() - timedelta(minutes=30)

        if timezone.is_naive(session_start):
            session_start = timezone.make_aware(session_start, timezone.get_current_timezone())

        session_end = timezone.now() + timedelta(seconds=5)

        # -------------------------
        # 3) Find latest ExerciseLog in session window
        # -------------------------
        qs = ExerciseLog.objects.filter(
            created_at__gte=session_start,
            created_at__lte=session_end,
        )

        if hasattr(ExerciseLog, "person_name"):
            qs = qs.filter(person_name__iexact=name)

        latest_log = qs.order_by("-created_at", "-id").first()

        if not latest_log:
            return Response({
                "detail": "No ExerciseLog found in this session window yet",
                "session_id": session_id,
                "session_start": str(session_start),
                "now": str(timezone.now()),
                "hint": "Start the exercise pipeline so it writes ExerciseLog rows AFTER session start."
            }, status=404)

        camera_id = getattr(latest_log, "camera_id", None)
        track_id  = getattr(latest_log, "track_id", None)

        # NEW: Get entry_index if available
        entry_index = getattr(latest_log, "entry_index", 0)  # Default to 0 if not present

        if camera_id is None or track_id is None:
            return Response({"detail": "Latest ExerciseLog missing camera_id/track_id"}, status=500)

        # -------------------------
        # 4) Return websocket info + frames API info
        # -------------------------
        ws_url = getattr(settings, "WS_SERVER_URL", "ws://192.168.0.107:8765")

        # NEW: FastAPI frames server URL
        frames_api_url = getattr(settings, "FRAMES_API_URL", "http://192.168.0.107:8000")

        subscribe_payload = {
            "type": "subscribe",
            "session_id": session_id,
            "email": email,
            "name": name,
            "camera_id": camera_id,
            "track_id": int(track_id),
        }

        # NEW: Build frames API query URL
        frames_query_url = (
            f"{frames_api_url}/files?"
            f"camera_id={camera_id}&"
            f"track_id={track_id}&"
            f"entry_index={entry_index}&"
            f"kind=overlays"
        )

        return Response({
            "email": email,
            "name": name,
            "session_id": session_id,
            "camera_id": camera_id,
            "track_id": int(track_id),
            "entry_index": entry_index,  # NEW

            # WebSocket connection
            "ws_url": ws_url,
            "subscribe": subscribe_payload,

            # NEW: Frames API info
            "frames_api": {
                "base_url": frames_api_url,
                "list_frames_url": frames_query_url,
                "get_frame_url_pattern": f"{frames_api_url}/files/{{kind}}/{{filename}}",
                "available_kinds": ["images", "overlays", "meshes_bin", "meshes_obj"]
            },

            # Debug info
            "picked_from_log_id": getattr(latest_log, "id", None),
            "picked_from_log_created_at": str(getattr(latest_log, "created_at", None)),
        }, status=200)
```

### Add to Django settings.py

```python
# WebSocket Server
WS_SERVER_URL = "ws://192.168.0.107:8765"

# FastAPI Frames Server
FRAMES_API_URL = "http://192.168.0.107:8000"
```

## Frontend Integration

### Step 1: Call Django API to Get Session Info

```javascript
// Call your Django endpoint
const response = await fetch('http://your-django-server/api/session-frames/', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify({
        email: 'user@example.com',
        name: 'John Doe',
        session_id: 'optional-uuid'  // Optional
    })
});

const data = await response.json();

/*
Response will be:
{
  "email": "user@example.com",
  "name": "John Doe",
  "session_id": "uuid-here",
  "camera_id": "3",
  "track_id": 50,
  "entry_index": 0,
  "ws_url": "ws://192.168.0.107:8765",
  "subscribe": {...},
  "frames_api": {
    "base_url": "http://192.168.0.107:8000",
    "list_frames_url": "http://192.168.0.107:8000/files?camera_id=3&track_id=50&entry_index=0&kind=overlays",
    "get_frame_url_pattern": "http://192.168.0.107:8000/files/{kind}/{filename}",
    "available_kinds": ["images", "overlays", "meshes_bin", "meshes_obj"]
  }
}
*/
```

### Step 2: Fetch Available Frames

```javascript
// Get list of available frames
const framesResponse = await fetch(data.frames_api.list_frames_url);
const framesData = await framesResponse.json();

console.log(`Found ${framesData.count} frames`);
console.log('Files:', framesData.files);

/*
Response will be:
{
  "count": 42,
  "files": [
    "3_track50_entry0_frame0001_overlay.jpg",
    "3_track50_entry0_frame0002_overlay.jpg",
    "3_track50_entry0_frame0003_overlay.jpg",
    ...
  ],
  "camera_id": "3",
  "track_id": "50",
  "entry_index": 0,
  "kind": "overlays"
}
*/
```

### Step 3: Display Frames

```javascript
// Display frames in a gallery or video player
const frameContainer = document.getElementById('frame-container');

framesData.files.forEach((filename, index) => {
    const imgUrl = `${data.frames_api.base_url}/files/overlays/${filename}`;

    const img = document.createElement('img');
    img.src = imgUrl;
    img.alt = `Frame ${index + 1}`;
    img.className = 'frame-thumbnail';

    frameContainer.appendChild(img);
});
```

### Step 4: Query Different File Types

```javascript
// Get different types of files
const baseUrl = data.frames_api.base_url;
const { camera_id, track_id, entry_index } = data;

// Get original images
const imagesUrl = `${baseUrl}/files?camera_id=${camera_id}&track_id=${track_id}&entry_index=${entry_index}&kind=images`;

// Get overlay images (with SMPL mesh rendered)
const overlaysUrl = `${baseUrl}/files?camera_id=${camera_id}&track_id=${track_id}&entry_index=${entry_index}&kind=overlays`;

// Get 3D mesh files (.bin compressed)
const meshBinUrl = `${baseUrl}/files?camera_id=${camera_id}&track_id=${track_id}&entry_index=${entry_index}&kind=meshes_bin`;

// Get 3D mesh files (.obj)
const meshObjUrl = `${baseUrl}/files?camera_id=${camera_id}&track_id=${track_id}&entry_index=${entry_index}&kind=meshes_obj`;
```

### Complete React Example

```jsx
import React, { useEffect, useState } from 'react';

function SessionFramesViewer({ email, name, sessionId }) {
    const [sessionData, setSessionData] = useState(null);
    const [frames, setFrames] = useState([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);

    useEffect(() => {
        async function fetchSessionAndFrames() {
            try {
                // 1. Get session info from Django
                const sessionRes = await fetch('http://your-django/api/session-frames/', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email, name, session_id: sessionId })
                });

                if (!sessionRes.ok) {
                    throw new Error(`Session API error: ${sessionRes.status}`);
                }

                const sessionData = await sessionRes.json();
                setSessionData(sessionData);

                // 2. Fetch frames list from FastAPI
                const framesRes = await fetch(sessionData.frames_api.list_frames_url);

                if (!framesRes.ok) {
                    throw new Error(`Frames API error: ${framesRes.status}`);
                }

                const framesData = await framesRes.json();
                setFrames(framesData.files);
                setLoading(false);

            } catch (err) {
                console.error('Error:', err);
                setError(err.message);
                setLoading(false);
            }
        }

        fetchSessionAndFrames();
    }, [email, name, sessionId]);

    if (loading) return <div>Loading frames...</div>;
    if (error) return <div>Error: {error}</div>;
    if (!sessionData) return <div>No session data</div>;

    return (
        <div>
            <h2>Session Frames for {sessionData.name}</h2>
            <p>Camera: {sessionData.camera_id}, Track: {sessionData.track_id}</p>
            <p>Found {frames.length} frames</p>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '10px' }}>
                {frames.map((filename, idx) => {
                    const imgUrl = `${sessionData.frames_api.base_url}/files/overlays/${filename}`;
                    return (
                        <div key={idx}>
                            <img
                                src={imgUrl}
                                alt={`Frame ${idx + 1}`}
                                style={{ width: '100%', height: 'auto' }}
                            />
                            <p style={{ fontSize: '12px' }}>Frame {idx + 1}</p>
                        </div>
                    );
                })}
            </div>
        </div>
    );
}

export default SessionFramesViewer;
```

## API Reference

### FastAPI Endpoints

#### GET `/files`

List files for a specific camera/track/entry combination.

**Query Parameters:**
- `camera_id` (required): Camera identifier (e.g., "3", "cam1")
- `track_id` (required): Person tracking ID (e.g., "50")
- `entry_index` (optional): Entry/session index. If omitted, returns all entries
- `kind` (optional, default="overlays"): Type of files
  - `"images"` - Original frames (.jpg)
  - `"overlays"` - SMPL overlay images (_overlay.jpg)
  - `"meshes_bin"` - Compressed binary meshes (.bin)
  - `"meshes_obj"` - OBJ mesh files (.obj)
- `limit` (optional, default=200): Maximum number of files to return

**Example Request:**
```bash
GET /files?camera_id=3&track_id=50&entry_index=0&kind=overlays&limit=100
```

**Example Response:**
```json
{
  "count": 42,
  "files": [
    "3_track50_entry0_frame0001_overlay.jpg",
    "3_track50_entry0_frame0002_overlay.jpg"
  ],
  "camera_id": "3",
  "track_id": "50",
  "entry_index": 0,
  "kind": "overlays"
}
```

#### GET `/files/{kind}/{filename}`

Retrieve a specific file.

**Path Parameters:**
- `kind`: Type of file (images, overlays, meshes)
- `filename`: Name of the file

**Example Request:**
```bash
GET /files/overlays/3_track50_entry0_frame0001_overlay.jpg
```

**Response:** Binary file content (image or mesh file)

## Testing

### 1. Start FastAPI Server

```bash
cd FastApi
uvicorn frames_api:app --reload --host 0.0.0.0 --port 8000
```

### 2. Test API Directly

```bash
# Check server is running
curl http://localhost:8000/

# List overlay frames
curl "http://localhost:8000/files?camera_id=3&track_id=50&entry_index=0&kind=overlays" | jq

# Download a specific frame
curl "http://localhost:8000/files/overlays/3_track50_entry0_frame0001_overlay.jpg" --output test_frame.jpg
```

### 3. Test from Frontend

```javascript
// Browser console test
fetch('http://localhost:8000/files?camera_id=3&track_id=50&entry_index=0&kind=overlays')
  .then(r => r.json())
  .then(data => console.log(data));
```

## Troubleshooting

### Issue: No frames returned (count: 0)

**Check 1: Verify files exist**
```bash
ls -la websocket_data/overlays/
```

**Check 2: Verify filename pattern**
Files should match: `{camera_id}_track{track_id}_entry{entry_index}_frame{num}_overlay.jpg`

**Check 3: Verify camera_id matches**
```bash
# If your files are: 3_track50_entry0_frame0001_overlay.jpg
# Use camera_id=3 (not "cam3" or "cam_3")
curl "http://localhost:8000/files?camera_id=3&track_id=50&entry_index=0&kind=overlays"
```

### Issue: 404 Not Found

The `websocket_data/` folder must be in the same directory where you run the FastAPI server.

```bash
# Run from the directory containing websocket_data/
cd /path/to/CameraHMR/
uvicorn FastApi.frames_api:app --reload
```

### Issue: CORS errors in browser

The FastAPI server already has CORS enabled for all origins. If you still see CORS errors:

1. Check browser console for the exact error
2. Verify the FastAPI server is actually running
3. Try accessing from a different browser or incognito mode

## Summary

✅ **Pipeline unchanged** - Still generates: `{camera_id}_track{track_id}_entry{entry_index}_frame{num}.ext`
✅ **FastAPI fixed** - Now correctly matches pipeline format
✅ **Django enhanced** - Returns frames API info to frontend
✅ **Frontend ready** - Can query and display frames easily

**Key Points:**
- Camera ID format: Use just the ID (e.g., "3"), not "cam_3"
- Entry index: Available in `ExerciseLog` model, defaults to 0
- File types: Choose between images, overlays, or meshes
- No timestamps: Files are sorted by frame number, not time
