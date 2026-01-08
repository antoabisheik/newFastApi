"""
Test script for frames_api.py
Creates sample files and tests the API endpoints
"""

import os
import shutil
from pathlib import Path

# Create test data structure
def setup_test_data():
    """Create sample files for testing"""
    print("Setting up test data...")

    base = Path("./websocket_data")
    if base.exists():
        print(f"  ℹ️  Backing up existing data...")
        if Path("./websocket_data_backup").exists():
            shutil.rmtree("./websocket_data_backup")
        shutil.copytree(base, "./websocket_data_backup")
        shutil.rmtree(base)

    # Create directory structure
    dirs = {
        "images": base / "images",
        "overlays": base / "overlays",
        "meshes": base / "meshes",
    }

    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)

    # Create sample files
    test_cases = [
        # camera_id, track_id, entry_index, frame_nums
        ("3", "50", 0, [1, 2, 3, 4, 5]),
        ("3", "50", 1, [1, 2]),
        ("3", "99", 0, [1, 2, 3]),
        ("1", "50", 0, [1]),
    ]

    total_files = 0
    for camera_id, track_id, entry_idx, frames in test_cases:
        for frame_num in frames:
            base_name = f"{camera_id}_track{track_id}_entry{entry_idx}_frame{frame_num:04d}"

            # Create image
            img_file = dirs["images"] / f"{base_name}.jpg"
            img_file.write_text(f"Image: {base_name}")
            total_files += 1

            # Create overlay
            overlay_file = dirs["overlays"] / f"{base_name}_overlay.jpg"
            overlay_file.write_text(f"Overlay: {base_name}")
            total_files += 1

            # Create mesh files
            obj_file = dirs["meshes"] / f"{base_name}.obj"
            obj_file.write_text(f"OBJ: {base_name}")
            total_files += 1

            bin_file = dirs["meshes"] / f"{base_name}.bin"
            bin_file.write_bytes(b"BIN DATA")
            total_files += 1

    print(f"  ✅ Created {total_files} test files")
    print(f"  📁 Data location: {base.absolute()}")
    return True


def cleanup_test_data():
    """Remove test data and restore backup if exists"""
    print("\nCleaning up test data...")

    base = Path("./websocket_data")
    backup = Path("./websocket_data_backup")

    if base.exists():
        shutil.rmtree(base)
        print("  ✅ Removed test data")

    if backup.exists():
        shutil.copytree(backup, base)
        shutil.rmtree(backup)
        print("  ✅ Restored original data")
    else:
        print("  ℹ️  No backup to restore")


def test_api_manually():
    """Print test commands for manual API testing"""
    print("\n" + "="*70)
    print("MANUAL API TEST COMMANDS")
    print("="*70)
    print("\nStart the server first:")
    print("  uvicorn frames_api:app --reload --host 0.0.0.0 --port 8000")
    print("\nThen run these commands in another terminal:\n")

    tests = [
        {
            "name": "1. Check server status",
            "cmd": "curl http://localhost:8000/"
        },
        {
            "name": "2. List overlays for camera 3, track 50, entry 0",
            "cmd": "curl \"http://localhost:8000/files?camera_id=3&track_id=50&entry_index=0&kind=overlays\""
        },
        {
            "name": "3. List all entries for camera 3, track 50",
            "cmd": "curl \"http://localhost:8000/files?camera_id=3&track_id=50&kind=overlays\""
        },
        {
            "name": "4. List images for camera 3, track 50, entry 0",
            "cmd": "curl \"http://localhost:8000/files?camera_id=3&track_id=50&entry_index=0&kind=images\""
        },
        {
            "name": "5. Get specific overlay file",
            "cmd": "curl \"http://localhost:8000/files/overlays/3_track50_entry0_frame0001_overlay.jpg\""
        },
        {
            "name": "6. List binary meshes",
            "cmd": "curl \"http://localhost:8000/files?camera_id=3&track_id=50&entry_index=0&kind=meshes_bin\""
        },
        {
            "name": "7. List OBJ meshes",
            "cmd": "curl \"http://localhost:8000/files?camera_id=3&track_id=50&entry_index=0&kind=meshes_obj\""
        },
    ]

    for test in tests:
        print(f"# {test['name']}")
        print(f"{test['cmd']}\n")

    print("="*70)


def show_file_structure():
    """Display the created file structure"""
    print("\n" + "="*70)
    print("CREATED FILE STRUCTURE")
    print("="*70)

    base = Path("./websocket_data")
    if not base.exists():
        print("No test data created yet!")
        return

    for root, dirs, files in os.walk(base):
        level = root.replace(str(base), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in sorted(files)[:10]:  # Show first 10 files per directory
            print(f'{subindent}{file}')
        if len(files) > 10:
            print(f'{subindent}... and {len(files) - 10} more files')

    print("="*70)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "cleanup":
        cleanup_test_data()
        sys.exit(0)

    print("="*70)
    print("FRAMES API TEST SETUP")
    print("="*70)

    # Setup test data
    if setup_test_data():
        show_file_structure()
        test_api_manually()

        print("\n" + "="*70)
        print("EXPECTED RESULTS")
        print("="*70)
        print("\nTest 2 should return:")
        print("  • count: 5")
        print("  • files: 3_track50_entry0_frame0001_overlay.jpg, ...frame0002..., etc.")
        print("\nTest 3 should return:")
        print("  • count: 7 (5 from entry0 + 2 from entry1)")
        print("\nTest 5 should return:")
        print("  • File content: 'Overlay: 3_track50_entry0_frame0001'")
        print("\n" + "="*70)
        print("\nTo cleanup test data and restore original:")
        print("  python test_api.py cleanup")
        print("="*70)
