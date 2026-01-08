# Processing Flags Configuration

## Overview

The WebSocket SMPL pipeline supports granular control over which files are saved during processing. This allows you to optimize performance and storage based on your needs.

## Configuration Flags

Edit these flags in [websocket_smpl_pipeline.py](websocket_smpl_pipeline.py) (lines 60-63):

```python
# Processing Configuration
ENABLE_IMAGE_SAVE = True         # Save received images
ENABLE_OBJ_SAVE = True           # Save .obj mesh files
ENABLE_BIN_SAVE = True           # Save .bin compressed files
ENABLE_OVERLAY_RENDER = False    # Render and save overlay visualizations
```

## Filename Format

All files now use the format: `camID_trackID_entryID_frameNumber.ext`

**Example filenames:**
- `cam1_track3_entry0_frame0001.jpg` - Received image
- `cam1_track3_entry0_frame0001.obj` - SMPL mesh (text format)
- `cam1_track3_entry0_frame0001.bin` - SMPL mesh (compressed binary)
- `cam1_track3_entry0_frame0001_overlay.jpg` - Overlay visualization

This format makes it easy to:
- Identify which camera captured the frame
- Track specific people across frames
- Distinguish between different entries for the same track
- Sort frames chronologically

## Flag Details

### 1. ENABLE_IMAGE_SAVE
**Default:** `True`

Controls whether received images are saved to disk.

- **When enabled**: Saves all received frames as JPG images
- **When disabled**: Skips image saving (images are still processed in memory)
- **Performance gain**: ~3ms per frame
- **Storage saved**: ~100-300KB per frame
- **Use case**: Disable if you only need mesh data, not the source images

### 2. ENABLE_OBJ_SAVE
**Default:** `True`

Controls whether SMPL meshes are saved as text-based OBJ files.

- **When enabled**: Saves human-readable .obj files with vertex coordinates
- **When disabled**: Skips .obj file creation (mesh is still generated in memory)
- **Performance gain**: ~15-20ms per frame
- **Storage saved**: ~200-400KB per frame
- **Use case**: Disable if you only need binary format or don't need mesh files at all

**OBJ file format example:**
```obj
# Camera cam_1 | Track 3 | Entry 0 | Frame 1
# Generated at 2026-01-05 14:30:22

v 0.123 0.456 0.789
v 0.234 0.567 0.890
...
```

### 3. ENABLE_BIN_SAVE
**Default:** `True`

Controls whether SMPL meshes are saved as compressed binary files.

- **When enabled**: Saves compressed .bin files (LZMA compressed, 16-bit integers)
- **When disabled**: Skips .bin file creation
- **Performance gain**: ~15-20ms per frame
- **Storage saved**: ~20-25KB per frame (much smaller than OBJ)
- **Use case**: Disable if you only need OBJ format or don't need mesh files at all

**Binary format details:**
- Vertices quantized to 16-bit integers (3 decimal places precision)
- LZMA compression with maximum preset (9)
- Typical compression ratio: ~20KB vs ~300KB for OBJ

### 4. ENABLE_OVERLAY_RENDER
**Default:** `False`

Controls whether overlay visualizations are rendered and saved.

- **When enabled**: Renders SMPL mesh over the original image
- **When disabled**: Skips rendering (saves significant time)
- **Performance gain**: ~200-250ms per frame (largest impact!)
- **Storage saved**: ~100-300KB per frame
- **Use case**: Enable for debugging/visualization, disable for production batch processing

## Performance Comparison

### All Enabled (Maximum Quality)
```
⏱️  TIMING BREAKDOWN:
  • Image save:           3.2ms
  • RGB conversion:       0.4ms
  • Detection:            0.0ms (✓ Used JSON bbox)
  • BBox conversion:      0.0ms
  • SMPL estimation:    650.0ms  ⚡ CORE INFERENCE
  • OBJ + compress:      44.4ms
  • Overlay render:     211.2ms
  • ────────────────────────────────────
  • TOTAL:              909.2ms (1.1 FPS)
```

**Output:** 4 files per frame (jpg, obj, bin, overlay)

### Only BIN + Image (Optimal for Production)
```python
ENABLE_IMAGE_SAVE = True
ENABLE_OBJ_SAVE = False
ENABLE_BIN_SAVE = True
ENABLE_OVERLAY_RENDER = False
```

```
⏱️  TIMING BREAKDOWN:
  • Image save:           3.2ms
  • RGB conversion:       0.4ms
  • Detection:            0.0ms (✓ Used JSON bbox)
  • BBox conversion:      0.0ms
  • SMPL estimation:    650.0ms  ⚡ CORE INFERENCE
  • OBJ + compress:      22.0ms  (only BIN)
  • Overlay render:       0.0ms
  • ────────────────────────────────────
  • TOTAL:              675.6ms (1.5 FPS)  ← 35% FASTER!
```

**Output:** 2 files per frame (jpg, bin)
**Performance gain:** ~235ms per frame (35% faster!)

### Mesh Only (No Storage)
```python
ENABLE_IMAGE_SAVE = False
ENABLE_OBJ_SAVE = False
ENABLE_BIN_SAVE = False
ENABLE_OVERLAY_RENDER = False
```

```
⏱️  TIMING BREAKDOWN:
  • Image save:           0.0ms
  • RGB conversion:       0.4ms
  • Detection:            0.0ms (✓ Used JSON bbox)
  • BBox conversion:      0.0ms
  • SMPL estimation:    650.0ms  ⚡ CORE INFERENCE
  • OBJ + compress:       0.0ms
  • Overlay render:       0.0ms
  • ────────────────────────────────────
  • TOTAL:              650.4ms (1.5 FPS)  ← FASTEST!
```

**Output:** No files saved (only in-memory processing)
**Performance gain:** ~260ms per frame (40% faster!)
**Use case:** Real-time processing without storage, or when sending data via network

## Recommended Configurations

### 1. Development/Debugging
```python
ENABLE_IMAGE_SAVE = True
ENABLE_OBJ_SAVE = True
ENABLE_BIN_SAVE = True
ENABLE_OVERLAY_RENDER = True
```
**Purpose:** Maximum visibility, all outputs for verification

### 2. Production (Balanced)
```python
ENABLE_IMAGE_SAVE = True
ENABLE_OBJ_SAVE = False
ENABLE_BIN_SAVE = True
ENABLE_OVERLAY_RENDER = False
```
**Purpose:** Save images + compact mesh format, maximum performance

### 3. Real-time Processing
```python
ENABLE_IMAGE_SAVE = False
ENABLE_OBJ_SAVE = False
ENABLE_BIN_SAVE = False
ENABLE_OVERLAY_RENDER = False
```
**Purpose:** Pure processing, no disk I/O overhead

### 4. Visualization Only
```python
ENABLE_IMAGE_SAVE = True
ENABLE_OBJ_SAVE = False
ENABLE_BIN_SAVE = False
ENABLE_OVERLAY_RENDER = True
```
**Purpose:** Save source images and visualizations for presentations

## Storage Requirements

### Per 1000 Frames

| Configuration | Storage Required | Files Created |
|--------------|------------------|---------------|
| All enabled | ~600-1200 MB | 4000 files |
| Image + BIN only | ~120-320 MB | 2000 files |
| BIN only | ~20-25 MB | 1000 files |
| No storage | 0 MB | 0 files |

## Startup Display

When you start the server, you'll see the current configuration:

```
======================================================================
🚀 WebSocket SMPL Pipeline Server (Multi-threaded)
======================================================================
📁 Storage folder: ./websocket_data
📁 Images folder: ./websocket_data/images
📁 Meshes folder: ./websocket_data/meshes
📁 Overlays folder: ./websocket_data/overlays
🌐 WebSocket: ws://0.0.0.0:8765
🆔 Session ID: 20260105_143022
🧵 Thread Pool: 4 workers

⚙️  Processing Configuration:
   📸 Image Save:      ✅ ENABLED
   📄 OBJ Save:        ✅ ENABLED
   📦 BIN Save:        ✅ ENABLED
   🎨 Overlay Render:  ❌ DISABLED (~200-250ms saved)
======================================================================
```

## Processing Output Examples

### All Files Saved:
```
  📥 Saved image: cam1_track3_entry0_frame0001.jpg (3.2ms)
     💾 Mesh save: cam1_track3_entry0_frame0001.obj + cam1_track3_entry0_frame0001.bin (44.4ms, 21520 bytes)
  🎨 Saved overlay: cam1_track3_entry0_frame0001_overlay.jpg (211.2ms)
```

### Only BIN Saved:
```
  ⏭️  Image saving disabled
     💾 Mesh save: cam1_track3_entry0_frame0001.bin (22.0ms, 21520 bytes)
  ⏭️  Overlay rendering disabled
```

### No Files Saved:
```
  ⏭️  Image saving disabled
  ⏭️  Mesh file saving disabled
  ⏭️  Overlay rendering disabled
```

## How to Change Configuration

1. Open [websocket_smpl_pipeline.py](websocket_smpl_pipeline.py)
2. Navigate to lines 60-63 (Processing Configuration section)
3. Set flags to `True` or `False` as needed
4. Save the file
5. Restart the WebSocket server

The changes will be reflected in the startup display and processing logs.
