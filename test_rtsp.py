import cv2
from urllib.parse import quote

def extract_rtsp_cap(show_cap=True):
    username = quote("admin")
    password = quote("admin@123")
    ip = "192.168.0.101"

    # Try different stream paths: "stream1", "h264_stream", "Streaming/Channels/101"
    rtsp_url = f"rtsp://{username}:{password}@{ip}:554/h264_stream"

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print(f"❌ Failed to connect: {rtsp_url}")
        return None
    
    print("✅ Camera connected!")

    if show_cap:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame.")
                break
            
            cv2.imshow("TP-Link Stream", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    return cap


#  Call function
if __name__ == "__main__":
    extract_rtsp_cap(show_cap=True)
