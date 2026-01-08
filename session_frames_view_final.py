"""
Final SessionFramesView - Returns bin files and overlay files for matching track/cam/entry
Copy this code into your views.py
"""

from rest_framework.views import APIView
from rest_framework.response import Response
from django.conf import settings
from django.utils import timezone
from datetime import timedelta
import uuid
import requests


class SessionFramesView(APIView):
    """
    POST {email, name, session_id?} ->
      Returns bin files (meshes) and overlays for the user's session
    """

    def post(self, request):
        email = (request.data.get("email") or "").strip()
        name = (request.data.get("name") or "").strip()
        session_id_in = (request.data.get("session_id") or "").strip()

        if not email or not name:
            return Response({"detail": "email and name are required"}, status=400)

        # Import models (add this at the top of your actual views.py)
        from .models import WorkoutSession, ExerciseLog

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
                return Response(
                    {"detail": "session not found for this email+name+session_id"},
                    status=404
                )
        else:
            session = (
                WorkoutSession.objects
                .filter(email=email, name__iexact=name)
                .order_by("-created_at", "-id")
                .first()
            )
            if not session:
                return Response(
                    {"detail": "No session found for this email+name"},
                    status=404
                )

        session_id = str(session.id)

        # -------------------------
        # 2) Build time window
        # -------------------------
        session_start = session.created_at
        if session_start is None:
            session_start = timezone.now() - timedelta(minutes=30)

        if timezone.is_naive(session_start):
            session_start = timezone.make_aware(
                session_start,
                timezone.get_current_timezone()
            )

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
            }, status=404)

        camera_id = getattr(latest_log, "camera_id", None)
        track_id = getattr(latest_log, "track_id", None)
        entry_index = getattr(latest_log, "entry_index", 0)

        if camera_id is None or track_id is None:
            return Response(
                {"detail": "Latest ExerciseLog missing camera_id/track_id"},
                status=500
            )

        # -------------------------
        # 4) Get server URLs
        # -------------------------
        # WebSocket server (port 8765) - for real-time streaming
        ws_url = getattr(settings, "WS_SERVER_URL", "ws://192.168.0.107:8765")

        # FastAPI server (port 8000) - for fetching saved files
        frames_api_url = getattr(settings, "FRAMES_API_URL", "http://192.168.0.107:8000")

        # Use camera_id as-is (don't remove "cam_" prefix)
        # Your files are named: cam_3_track4_entry1_frame0001.bin
        # So we need to keep the "cam_" prefix
        clean_camera_id = str(camera_id)

        # -------------------------
        # 5) Fetch bin files and overlays from FastAPI
        # -------------------------

        # Fetch bin files (compressed meshes)
        bin_files = []
        bin_urls = []
        try:
            bin_list_url = (
                f"{frames_api_url}/files?"
                f"camera_id={clean_camera_id}&"
                f"track_id={track_id}&"
                f"entry_index={entry_index}&"
                f"kind=meshes_bin"
            )
            response = requests.get(bin_list_url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                bin_files = data.get("files", [])
                bin_urls = [
                    f"{frames_api_url}/files/meshes/{filename}"
                    for filename in bin_files
                ]
        except Exception as e:
            print(f"Error fetching bin files: {e}")

        # Fetch overlay files
        overlay_files = []
        overlay_urls = []
        try:
            overlay_list_url = (
                f"{frames_api_url}/files?"
                f"camera_id={clean_camera_id}&"
                f"track_id={track_id}&"
                f"entry_index={entry_index}&"
                f"kind=overlays"
            )
            response = requests.get(overlay_list_url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                overlay_files = data.get("files", [])
                overlay_urls = [
                    f"{frames_api_url}/files/overlays/{filename}"
                    for filename in overlay_files
                ]
        except Exception as e:
            print(f"Error fetching overlay files: {e}")

        # -------------------------
        # 5) Return response with files
        # -------------------------
        return Response({
            "email": email,
            "name": name,
            "session_id": session_id,
            "camera_id": camera_id,
            "track_id": int(track_id),
            "entry_index": entry_index,

            # Bin files (compressed meshes)
            "bin_files": {
                "count": len(bin_files),
                "filenames": bin_files,
                "download_urls": bin_urls,
            },

            # Overlay files (SMPL rendered on images)
            "overlay_files": {
                "count": len(overlay_files),
                "filenames": overlay_files,
                "download_urls": overlay_urls,
            },

            # WebSocket info (for real-time streaming)
            "websocket": {
                "url": ws_url,
                "subscribe_payload": {
                    "type": "subscribe",
                    "session_id": session_id,
                    "email": email,
                    "name": name,
                    "camera_id": camera_id,
                    "track_id": int(track_id),
                }
            },

            # FastAPI base URL for reference
            "frames_api_base_url": frames_api_url,

        }, status=200)
