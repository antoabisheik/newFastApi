"""
Enhanced SessionFramesView that fetches actual files from FastAPI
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
      resolve session ->
      find latest ExerciseLog ->
      fetch files from FastAPI ->
      return ws_url + subscribe payload + files list
    """

    def post(self, request):
        email = (request.data.get("email") or "").strip()
        name = (request.data.get("name") or "").strip()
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
                "hint": "Start the exercise pipeline so it writes ExerciseLog rows AFTER session start."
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
        # 4) Fetch files from FastAPI
        # -------------------------
        ws_url = getattr(settings, "WS_SERVER_URL", "ws://192.168.0.107:8765")
        frames_api_url = getattr(settings, "FRAMES_API_URL", "http://192.168.0.107:8000")

        # IMPORTANT: Remove "cam_" prefix if it exists in camera_id
        # FastAPI expects just the number (e.g., "3" not "cam_3")
        clean_camera_id = camera_id.replace("cam_", "") if isinstance(camera_id, str) else camera_id

        # Fetch different file types
        files_data = {}
        file_types = ["overlays", "meshes_bin", "images"]  # Add the types you need

        for kind in file_types:
            try:
                list_url = (
                    f"{frames_api_url}/files?"
                    f"camera_id={clean_camera_id}&"
                    f"track_id={track_id}&"
                    f"entry_index={entry_index}&"
                    f"kind={kind}"
                )

                response = requests.get(list_url, timeout=5)

                if response.status_code == 200:
                    data = response.json()
                    files_data[kind] = {
                        "count": data.get("count", 0),
                        "files": data.get("files", []),
                        "download_urls": [
                            f"{frames_api_url}/files/{kind}/{filename}"
                            for filename in data.get("files", [])
                        ]
                    }
                else:
                    files_data[kind] = {
                        "count": 0,
                        "files": [],
                        "download_urls": [],
                        "error": f"FastAPI returned status {response.status_code}"
                    }
            except requests.exceptions.RequestException as e:
                files_data[kind] = {
                    "count": 0,
                    "files": [],
                    "download_urls": [],
                    "error": f"Failed to fetch from FastAPI: {str(e)}"
                }

        # -------------------------
        # 5) Build subscribe payload
        # -------------------------
        subscribe_payload = {
            "type": "subscribe",
            "session_id": session_id,
            "email": email,
            "name": name,
            "camera_id": camera_id,
            "track_id": int(track_id),
        }

        # -------------------------
        # 6) Return comprehensive response
        # -------------------------
        return Response({
            "session_info": {
                "email": email,
                "name": name,
                "session_id": session_id,
                "camera_id": camera_id,
                "track_id": int(track_id),
                "entry_index": entry_index,
            },

            # WebSocket connection
            "websocket": {
                "url": ws_url,
                "subscribe_payload": subscribe_payload,
            },

            # Files organized by type
            "files": files_data,

            # Summary
            "summary": {
                "total_overlays": files_data.get("overlays", {}).get("count", 0),
                "total_meshes": files_data.get("meshes_bin", {}).get("count", 0),
                "total_images": files_data.get("images", {}).get("count", 0),
            },

            # Debug info
            "debug": {
                "picked_from_log_id": getattr(latest_log, "id", None),
                "picked_from_log_created_at": str(getattr(latest_log, "created_at", None)),
                "fastapi_base_url": frames_api_url,
            }
        }, status=200)


# Import your models at the top of your actual views.py
# from .models import WorkoutSession, ExerciseLog
