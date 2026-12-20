"""
main.py – FastAPI backend for Starbase Vision Attendance.

Endpoints:
  GET  /healthz                      – DB + model health check
  POST /api/enroll                   – Enroll an employee with 3‑6 face photos
  GET  /api/employees                – List all enrolled employees + embedding counts
  GET  /api/attendance/today         – Today's daily_attendance_summary
  GET  /api/reviews/pending          – Pending flagged reviews
  POST /api/reviews/{id}/resolve     – Approve or reject a flagged review
  Static: /snapshots/*               – Serve data/flagged_captures/
"""

import io
import logging
import shutil
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import psycopg2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis

from config import INFERENCE_DEVICE
from database import get_conn

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENROLLED_DIR = PROJECT_ROOT / "data" / "enrolled_photos"
FLAGGED_DIR = PROJECT_ROOT / "data" / "flagged_captures"
ENROLLED_DIR.mkdir(parents=True, exist_ok=True)
FLAGGED_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# InsightFace singleton (shared with vision-worker so embeddings are compatible)
# ---------------------------------------------------------------------------
_face_app: FaceAnalysis | None = None


def _load_face_app() -> FaceAnalysis:
    if INFERENCE_DEVICE == "cuda":
        model_name = "buffalo_l"
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ctx_id = 0
        det_size = (640, 640)
    else:  # cpu
        model_name = "buffalo_sc"
        providers = ["CPUExecutionProvider"]
        ctx_id = -1
        det_size = (320, 320)
    logging.info(f"Loading InsightFace model '{model_name}' on '{INFERENCE_DEVICE}'")
    app = FaceAnalysis(name=model_name, providers=providers, ctx_id=ctx_id, det_size=det_size)
    app.prepare(ctx_id=ctx_id)
    logging.info("InsightFace model ready.")
    return app


def get_face_app() -> FaceAnalysis:
    global _face_app
    if _face_app is None:
        raise HTTPException(status_code=503, detail="Face engine not ready")
    return _face_app


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _face_app
    _face_app = _load_face_app()
    yield
    _face_app = None
    logging.info("Face engine unloaded.")


# ---------------------------------------------------------------------------
# App + CORS
# ---------------------------------------------------------------------------
app = FastAPI(title="Starbase Vision Attendance API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files for flagged captures
app.mount("/snapshots", StaticFiles(directory=str(FLAGGED_DIR)), name="snapshots")


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def _decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes to a BGR numpy array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/healthz")
def healthz():
    """Return 200 if DB is reachable and face model is loaded."""
    db_ok = False
    try:
        conn = get_conn()
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        conn.close()
        db_ok = True
    except Exception as exc:
        logging.error(f"DB health check failed: {exc}")

    model_ok = _face_app is not None
    if not db_ok or not model_ok:
        raise HTTPException(status_code=503, detail={
            "db": db_ok, "model": model_ok
        })
    return {"status": "ok", "db": True, "model": True, "inference_device": INFERENCE_DEVICE}


@app.post("/api/enroll")
async def enroll(
    erp_emp_code: str = Form(...),
    full_name: str = Form(...),
    branch_name: str = Form(...),
    photos: list[UploadFile] = File(...),
):
    """Enroll an employee with 3–6 face photos."""
    if not (3 <= len(photos) <= 6):
        raise HTTPException(status_code=422, detail="Provide between 3 and 6 photos.")

    face_app = get_face_app()
    embeddings: list[tuple[np.ndarray, str]] = []  # (embedding, angle_tag)
    photo_dir = ENROLLED_DIR / erp_emp_code
    photo_dir.mkdir(parents=True, exist_ok=True)

    for idx, upload in enumerate(photos):
        raw = await upload.read()
        try:
            img = _decode_image(raw)
        except ValueError:
            raise HTTPException(status_code=422, detail=f"Photo {idx + 1} could not be decoded.")
        rgb = img[:, :, ::-1]
        faces = face_app.get(rgb)
        if len(faces) != 1:
            raise HTTPException(
                status_code=422,
                detail=f"Photo {idx + 1} must contain exactly 1 face (found {len(faces)}).",
            )
        # Save raw JPEG for future re-indexing
        dest = photo_dir / f"{idx + 1:02d}_{upload.filename or 'photo.jpg'}"
        dest.write_bytes(raw)

        emb = _l2_norm(faces[0].embedding.astype(np.float32))
        angle_tag = f"angle_{idx + 1}"
        embeddings.append((emb, angle_tag))

    # Upsert employee + replace embeddings
    try:
        conn = get_conn()
        conn.autocommit = False
        with conn.cursor() as cur:
            # Upsert employee
            cur.execute(
                """
                INSERT INTO employees (erp_emp_code, full_name, branch_name)
                VALUES (%s, %s, %s)
                ON CONFLICT (erp_emp_code) DO UPDATE
                    SET full_name = EXCLUDED.full_name,
                        branch_name = EXCLUDED.branch_name,
                        is_active = TRUE
                RETURNING id;
                """,
                (erp_emp_code, full_name, branch_name),
            )
            emp_id = cur.fetchone()[0]

            # Replace face embeddings
            cur.execute("DELETE FROM face_embeddings WHERE employee_id = %s;", (emp_id,))
            for emb, angle_tag in embeddings:
                cur.execute(
                    """
                    INSERT INTO face_embeddings (employee_id, embedding, angle_tag)
                    VALUES (%s, %s, %s);
                    """,
                    (emp_id, emb, angle_tag),
                )
        conn.commit()
        conn.close()
    except Exception as exc:
        logging.error(f"Enroll DB error: {exc}")
        raise HTTPException(status_code=500, detail="Database error during enrollment.")

    logging.info(f"Enrolled {erp_emp_code} ({full_name}) with {len(embeddings)} embeddings")
    return {
        "erp_emp_code": erp_emp_code,
        "full_name": full_name,
        "embeddings_stored": len(embeddings),
    }


@app.get("/api/employees")
def list_employees():
    """List all active employees with their embedding counts."""
    try:
        conn = get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT e.id, e.erp_emp_code, e.full_name, e.branch_name,
                       e.is_active, COUNT(fe.id) AS embedding_count
                FROM employees e
                LEFT JOIN face_embeddings fe ON fe.employee_id = e.id
                GROUP BY e.id
                ORDER BY e.full_name;
                """
            )
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
        conn.close()
    except Exception as exc:
        logging.error(f"list_employees error: {exc}")
        raise HTTPException(status_code=500, detail="Database error.")

    return [dict(zip(cols, r)) for r in rows]


@app.get("/api/attendance/today")
def attendance_today():
    """Return today's attendance summary (Asia/Dhaka timezone)."""
    try:
        conn = get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT erp_emp_code, full_name, branch_name, work_date,
                       first_in, last_out, total_detections
                FROM daily_attendance_summary
                WHERE work_date = (NOW() AT TIME ZONE 'Asia/Dhaka')::DATE
                ORDER BY first_in;
                """
            )
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
        conn.close()
    except Exception as exc:
        logging.error(f"attendance_today error: {exc}")
        raise HTTPException(status_code=500, detail="Database error.")

    result = []
    for r in rows:
        row = dict(zip(cols, r))
        # Serialize datetimes / dates to ISO strings for JSON
        for k, v in row.items():
            if hasattr(v, "isoformat"):
                row[k] = v.isoformat()
        result.append(row)
    return result


@app.get("/api/reviews/pending")
def reviews_pending():
    """List pending flagged reviews joined with suggested employee info."""
    try:
        conn = get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT fr.id, fr.suggested_employee_id, fr.camera_id, fr.confidence,
                       fr.snapshot_path, fr.status, fr.captured_at,
                       e.erp_emp_code, e.full_name, e.branch_name
                FROM flagged_reviews fr
                LEFT JOIN employees e ON e.id = fr.suggested_employee_id
                WHERE fr.status = 'pending'
                ORDER BY fr.captured_at DESC;
                """
            )
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
        conn.close()
    except Exception as exc:
        logging.error(f"reviews_pending error: {exc}")
        raise HTTPException(status_code=500, detail="Database error.")

    result = []
    for r in rows:
        row = dict(zip(cols, r))
        # Build a usable snapshot URL from the filename
        snap = Path(row["snapshot_path"]).name if row["snapshot_path"] else None
        row["snapshot_url"] = f"/snapshots/{snap}" if snap else None
        for k, v in row.items():
            if hasattr(v, "isoformat"):
                row[k] = v.isoformat()
        result.append(row)
    return result


@app.post("/api/reviews/{review_id}/resolve")
def resolve_review(review_id: int, payload: dict):
    """
    Resolve a flagged review.
    Body: {"action": "approve" | "reject"}
    """
    action: str = payload.get("action", "")
    if action not in ("approve", "reject"):
        raise HTTPException(status_code=422, detail="action must be 'approve' or 'reject'.")

    try:
        conn = get_conn()
        conn.autocommit = False
        with conn.cursor() as cur:
            # Fetch the review
            cur.execute(
                """
                SELECT id, suggested_employee_id, camera_id, confidence, captured_at, status
                FROM flagged_reviews
                WHERE id = %s;
                """,
                (review_id,),
            )
            row = cur.fetchone()
            if row is None:
                conn.close()
                raise HTTPException(status_code=404, detail="Review not found.")
            review = dict(zip([d[0] for d in cur.description], row))
            if review["status"] != "pending":
                conn.close()
                raise HTTPException(status_code=409, detail=f"Review is already '{review['status']}'.")

            if action == "approve":
                if review["suggested_employee_id"] is None:
                    conn.close()
                    raise HTTPException(status_code=422, detail="Cannot approve – no suggested employee.")
                # Insert a verified attendance event using the original capture timestamp
                cur.execute(
                    """
                    INSERT INTO attendance_events (employee_id, camera_id, confidence, event_time)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (
                        review["suggested_employee_id"],
                        review["camera_id"],
                        review["confidence"],
                        review["captured_at"],
                    ),
                )
                cur.execute(
                    "UPDATE flagged_reviews SET status = 'approved' WHERE id = %s;",
                    (review_id,),
                )
            else:  # reject
                cur.execute(
                    "UPDATE flagged_reviews SET status = 'rejected' WHERE id = %s;",
                    (review_id,),
                )
        conn.commit()
        conn.close()
    except HTTPException:
        raise
    except Exception as exc:
        logging.error(f"resolve_review error: {exc}")
        raise HTTPException(status_code=500, detail="Database error.")

    return {"review_id": review_id, "action": action, "status": "ok"}

