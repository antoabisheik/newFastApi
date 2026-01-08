
import subprocess
import time
import os
import glob

# Ask user for exercise name
exercise_name = input("Enter the exercise name: ").strip().replace(" ", "_")
exercise_folder = os.path.join(os.getcwd(), exercise_name)

# Create the exercise folder if it doesn't exist
if not os.path.exists(exercise_folder):
    os.makedirs(exercise_folder)
    print(f"Created folder: {exercise_folder}")

# Get the highest existing recording number
existing_files = glob.glob(os.path.join(exercise_folder, f"{exercise_name}_*.mp4"))
existing_numbers = [int(f.split("_")[-1].split(".")[0]) for f in existing_files if f.split("_")[-1].split(".")[0].isdigit()]
next_number = max(existing_numbers) + 1 if existing_numbers else 1

# List of camera IPs
# camera_ips = ["101", "108", "106", "115", "107", "103", "113", "105"]
camera_ips = ["124"]

# Prepare RTSP URLs and Output Filenames
rtsp_urls = [f"rtsp://admin:admin%40123@192.168.0.{ip}:554/stream3" for ip in camera_ips]
output_files = [os.path.join(exercise_folder, f"{exercise_name}_{next_number + i}.mp4") for i in range(len(camera_ips))]

# Introduce a 5-second delay before starting the recording
print("⏳ Recording will start in:")
for i in range(5, 0, -1):
    print(f"{i} seconds...")
    time.sleep(1)

print("Starting recording now...")

# Common FFmpeg options to fix timestamp issues
ffmpeg_options = [
    "-rtsp_transport", "tcp",  # Use TCP (more stable than UDP)
    "-fflags", "+genpts",  # Generate correct timestamps
    "-vsync", "cfr",  # Enforce constant frame rate
    "-r", "10",  # Set frame rate to 10 FPS
    "-c:v", "libx264",  # Encode with H.264 (fixes compatibility)
    "-preset", "fast",  # Optimize speed
    "-t", "500"  # Record for 30 seconds
]

# Start Recording Each RTSP Stream
processes = []
for i, rtsp_url in enumerate(rtsp_urls):
    command = ["ffmpeg", "-i", rtsp_url] + ffmpeg_options + [output_files[i]]
    print(f"Starting recording for {rtsp_url} -> {output_files[i]}")
    p = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    processes.append(p)

# Wait for all recordings to complete
for p in processes:
    p.wait()

print("✅ Recording completed for all cameras!")