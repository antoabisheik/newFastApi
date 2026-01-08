"""
Optimized SessionFramesView - Returns ZIP download URLs instead of individual file URLs
Much more efficient for Flutter apps
"""

from rest_framework.views import APIView
from rest_framework.response import Response
from django.conf import settings
from django.utils import timezone
from datetime import timedelta
import uuid


class SessionFramesView(APIView):
    """
    POST {email, name, session_id?} ->
      Returns ZIP download URLs for efficient bulk file transfer
    """

    def post(self, request):
        email = (request.data.get("email") or "").strip()
        name = (request.data.get("name") or "").strip()
        session_id_in = (request.data.get("session_id") or "").strip()

        if not email or not name:
            return Response({"detail": "email and name are required"}, status=400)

        from .models import WorkoutSession, ExerciseLog

        # -------------------------
        # 1) Resolve session
        # -------------------------
        if session_id_in:
            try:
                sid = uuid.UUID(session_id_in)
            except (ValueError, TypeError):
                return Response({"detail": "session_id must be a valid UUID"}, status=400)

            session = WorkoutSession.objects.filter(
                id=sid, email=email, name__iexact=name
            ).first()

            if not session:
                return Response(
                    {"detail": "session not found for this email+name+session_id"},
                    status=404
                )
        else:
            session = WorkoutSession.objects.filter(
                email=email, name__iexact=name
            ).order_by("-created_at", "-id").first()

            if not session:
                return Response(
                    {"detail": "No session found for this email+name"},
                    status=404
                )

        session_id = str(session.id)

        # -------------------------
        # 2) Build time window
        # -------------------------
        session_start = session.created_at or timezone.now() - timedelta(minutes=30)

        if timezone.is_naive(session_start):
            session_start = timezone.make_aware(
                session_start,
                timezone.get_current_timezone()
            )

        session_end = timezone.now() + timedelta(seconds=5)

        # -------------------------
        # 3) Find latest ExerciseLog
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
        # 4) Build download URLs (optimized)
        # -------------------------
        ws_url = getattr(settings, "WS_SERVER_URL", "ws://192.168.0.107:8765")
        frames_api_url = getattr(settings, "FRAMES_API_URL", "http://192.168.0.107:8000")

        clean_camera_id = str(camera_id)

        # Build efficient download URLs
        download_urls = {
            # Single ZIP with all overlays
            "overlays_zip": (
                f"{frames_api_url}/download/zip?"
                f"camera_id={clean_camera_id}&"
                f"track_id={track_id}&"
                f"entry_index={entry_index}&"
                f"kind=overlays"
            ),

            # Single ZIP with all mesh .bin files
            "meshes_zip": (
                f"{frames_api_url}/download/zip?"
                f"camera_id={clean_camera_id}&"
                f"track_id={track_id}&"
                f"entry_index={entry_index}&"
                f"kind=meshes_bin"
            ),

            # Batch download (everything in one ZIP)
            "complete_zip": (
                f"{frames_api_url}/download/batch?"
                f"camera_id={clean_camera_id}&"
                f"track_id={track_id}&"
                f"entry_index={entry_index}&"
                f"include_overlays=true&"
                f"include_meshes=true"
            ),

            # Manifest with embedded small files (progressive loading)
            "manifest": (
                f"{frames_api_url}/download/manifest?"
                f"camera_id={clean_camera_id}&"
                f"track_id={track_id}&"
                f"entry_index={entry_index}&"
                f"kind=meshes_bin"
            ),
        }

        # -------------------------
        # 5) Return optimized response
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

            # WebSocket for real-time streaming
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

            # Efficient download URLs
            "downloads": download_urls,

            # Recommendations
            "recommended_approach": {
                "flutter_mobile": "Use downloads.complete_zip for best performance (single request)",
                "progressive_ui": "Use downloads.manifest to show files as they load",
                "overlays_only": "Use downloads.overlays_zip",
                "meshes_only": "Use downloads.meshes_zip"
            },

            # FastAPI base URL for reference
            "frames_api_base_url": frames_api_url,

        }, status=200)
