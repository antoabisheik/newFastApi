# WebSocket SMPL Pipeline Analysis

## Overview
The `websocket_smpl_pipeline.py` creates SMPL meshes in **real-time** for **multi-person** tracking scenarios.

## Key Features

### 1. **Real-Time Processing** ✅
Yes, this pipeline processes SMPL meshes in real-time:
- Receives frames via WebSocket
- Processes them immediately through the SMPL model
- Returns compressed mesh data

### 2. **Multi-Person Support** ✅
The updated code now supports **multi-person tracking**:
- Uses `track_id` from JSON to identify different people
- Can process multiple people simultaneously (each with unique track_id)
- Organizes data separately for each tracked person

### 3. **Person Detection Method** 📦
The pipeline uses **bbox from JSON data** (NOT YOLO detection):
- **Primary**: Uses `bbox` field from `reid_result` JSON
- **Fallback**: Only uses YOLO/Detectron2 if bbox is missing
- This allows you to track specific persons based on your ReID system

### 4. **Data Organization** 📁

#### Automatic Archiving on Startup 🗄️
When the server starts, it automatically:
1. Checks if `websocket_data/` folder exists with any data
2. If found, moves the entire folder to `websocket_data_archive/session_YYYYMMDD_HHMMSS/`
3. Creates fresh `websocket_data/` folder for the new session

This ensures:
- ✅ No data loss from previous sessions
- ✅ Clean start for each new session
- ✅ Historical data preserved with timestamps

#### Folder Structure
Files are stored based on **track_id** and **entry_index**:
```
websocket_data/                    # Current session data
├── track_98/
│   ├── entry_0/
│   │   ├── images/
│   │   │   └── frame_000001_*.jpg
│   │   ├── meshes/
│   │   │   ├── mesh_000001.obj
│   │   │   └── mesh_000001.bin (compressed)
│   │   └── overlays/
│   │       └── overlay_000001.jpg
│   ├── entry_1/
│   │   └── ...
├── track_99/
│   └── ...

websocket_data_archive/            # Archived sessions
├── session_20260105_143022/
│   └── track_98/
│       └── ...
├── session_20260105_150513/
│   └── track_99/
│       └── ...
```

## Detailed Timing Breakdown ⏱️

The updated code provides timestamps for **each process**:

### Timing Metrics (in milliseconds):

1. **Image Save**: Time to save received frame to disk
2. **RGB Conversion**: Time to convert BGR to RGB color space
3. **Detection**: Time for person detection (0ms if using JSON bbox)
4. **BBox Conversion**: Time to convert bbox to SMPL format
5. **SMPL Estimation**: ⚡ **CORE INFERENCE** - Main neural network processing
6. **OBJ + Compress**: Time to save mesh and compress it
7. **Overlay Render**: Time to render mesh overlay on image
8. **TOTAL**: Complete processing time + FPS calculation

### Example Output:
```
======================================================================
📸 Frame 1 | Camera: cam_1 | Entry: 0
   👤 Track ID: 98 | Person: shahidh | Similarity: 0.638
   🏋️  Exercise: Bicep Curl (1.00) | Reps: 4 reps (0.64)
   📦 BBox from JSON: [144, 381, 425, 713]
======================================================================
  📥 Saved image: frame_000001_20260105_143022_123456.jpg (5.2ms)
  ✓ Using bbox from JSON (with padding): (134, 371, 435, 723)
  🔄 Running SMPL estimation...
     ⚡ SMPL inference: 245.8ms
     💾 OBJ save + compress: 18.3ms
  🎨 Saved overlay: overlay_000001.jpg (156.7ms)

⏱️  TIMING BREAKDOWN:
  • Image save:        5.2ms
  • RGB conversion:    1.3ms
  • Detection:         0.0ms (✓ Used JSON bbox)
  • BBox conversion:   0.1ms
  • SMPL estimation:   245.8ms  ⚡ CORE INFERENCE
  • OBJ + compress:    18.3ms
  • Overlay render:    156.7ms
  • ────────────────────────────────────
  • TOTAL:             427.4ms (2.3 FPS)
  📂 Saved to: track_98/entry_0/
```

## JSON Input Format

The pipeline expects this JSON structure:
```json
{
  "camera_id": "cam_1",
  "entry_index": 0,
  "reid_result": {
    "track_id": 98,
    "person_name": "shahidh",
    "bbox": [144, 381, 425, 713],
    "exercise": "Bicep Curl (1.00)",
    "reps": "4 reps (0.64)",
    "similarity": 0.6378435299253791
  },
  "frame": "<base64_encoded_image>"
}
```

## Performance Considerations

### Typical Processing Time:
- **Fast scenario** (GPU): ~200-400ms per frame (2.5-5 FPS)
- **Slow scenario** (CPU): ~1000-2000ms per frame (0.5-1 FPS)

### Bottlenecks:
1. **SMPL Estimation**: Usually 60-70% of total time
2. **Overlay Rendering**: 20-35% of total time
3. **I/O Operations**: 5-10% of total time

### Optimization Tips:
- Use GPU for faster SMPL inference
- Disable overlay rendering if not needed
- Use smaller YOLO model (already using yolov8n.pt - nano)
- Reduce image resolution before processing

## Multi-Person Workflow

The pipeline can handle multiple people simultaneously:

1. **Your ReID system** detects and tracks people
2. **For each person**, send a separate WebSocket message with:
   - Unique `track_id`
   - Person's `bbox`
   - Exercise/reps information
3. **Pipeline processes** each person separately
4. **Data is stored** in separate folders per track_id

## Advantages of Using JSON bbox

✅ **No detection overhead** - Saves 50-200ms per frame
✅ **Consistent tracking** - Uses your ReID system's tracking
✅ **Multi-person ready** - Can track multiple people by track_id
✅ **Exercise-aware** - Associates SMPL mesh with exercise data

## Summary

| Feature | Status | Details |
|---------|--------|---------|
| Real-time Processing | ✅ Yes | Processes frames as they arrive |
| Multi-person Support | ✅ Yes | Uses track_id for separation |
| Detection Method | 📦 JSON bbox | Primary: JSON, Fallback: YOLO |
| Timing Breakdown | ⏱️ Complete | All processes timestamped |
| Storage Organization | 📁 Track-based | track_{id}/entry_{idx}/ |
| Performance | 🚀 2-5 FPS | GPU recommended for real-time |
