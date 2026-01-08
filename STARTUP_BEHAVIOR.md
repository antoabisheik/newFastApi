# WebSocket SMPL Pipeline - Startup Behavior

## Automatic Data Archiving 🗄️

### What Happens on Server Startup?

When you run `python websocket_smpl_pipeline.py`, the server will:

1. **Check for existing data** in `websocket_data/` folder
2. **Archive old data** if found:
   - Creates `websocket_data_archive/` folder (if not exists)
   - Moves entire `websocket_data/` to `websocket_data_archive/session_YYYYMMDD_HHMMSS/`
   - Creates fresh `websocket_data/` folder
3. **Initialize models** and start WebSocket server

### Example Console Output

```bash
$ python websocket_smpl_pipeline.py

📦 Archiving old data...
   Moving: ./websocket_data → ./websocket_data_archive/session_20260105_143022
   ✓ Archived successfully!
🚀 Initializing models...
   ✓ YOLO model loaded: yolov8n.pt
   ✓ Detectron2 loaded
✅ Models initialized in 3.45s

======================================================================
🚀 WebSocket SMPL Pipeline Server
======================================================================
📁 Storage folder: ./websocket_data
📁 Images folder: ./websocket_data/received_images
📁 Output folder: ./websocket_data/smpl_output
🌐 WebSocket: ws://0.0.0.0:8765
🆔 Session ID: 20260105_143030
======================================================================

✅ Server started, waiting for connections...
```

### Benefits

✅ **No Data Loss**: All previous session data is safely archived
✅ **Clean Sessions**: Each server restart starts with fresh folders
✅ **Easy Tracking**: Archived sessions are timestamped
✅ **No Manual Cleanup**: Automatic archiving handles everything

### Folder Structure After Multiple Runs

```
project/
├── websocket_smpl_pipeline.py
├── websocket_data/                      # Current active session
│   ├── track_98/
│   ├── track_99/
│   └── ...
└── websocket_data_archive/              # All archived sessions
    ├── session_20260105_100000/         # First run (10:00 AM)
    │   ├── track_45/
    │   └── track_67/
    ├── session_20260105_120000/         # Second run (12:00 PM)
    │   ├── track_98/
    │   └── track_101/
    └── session_20260105_143022/         # Third run (2:30 PM)
        └── track_99/
```

### Archive Behavior Summary

| Scenario | Behavior |
|----------|----------|
| First run ever | No archiving (no existing data) |
| Restart with existing data | Moves `websocket_data/` to archive |
| Restart with empty folder | No archiving (empty folder) |
| Archive fails | Attempts to delete old data |

### Managing Archives

You can:
- **Keep all archives**: Useful for historical analysis
- **Delete old archives**: Free up disk space manually when needed
- **Process archives**: Use the same folder structure as active data

### Disk Space Considerations

Each session stores:
- Original images (~100-500 KB per frame)
- SMPL meshes as OBJ (~1-2 MB per frame)
- Compressed meshes (~10-50 KB per frame)
- Overlay images (~200-600 KB per frame)

**Example**: 100 frames = ~180-380 MB per session

**Recommendation**: Periodically clean old archives or store only compressed meshes.
