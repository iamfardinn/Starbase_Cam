# c:\Games\Starbase CAM\vision-worker\worker.py
import os
import time
import signal
import logging
import cv2
import numpy as np
import psycopg2
import redis
from pathlib import Path
from config import (
    CAMERA_SOURCE,
    CAMERA_ID,
    HEADLESS_MODE,
    POSTGRES_USER,
    POSTGRES_PASSWORD,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PORT,
    REDIS_HOST,
    REDIS_PORT,
)
from camera_stream import VideoStream
from face_engine import detect_and_embed

# ----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler()],
)

# ----------------------------------------------------------------------
# DB / Redis helpers
def get_pg_conn():
    return psycopg2.connect(
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
    )

redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

# ----------------------------------------------------------------------
FLAGGED_DIR = Path(__file__).resolve().parents[1] / "data" / "flagged_captures"
FLAGGED_DIR.mkdir(parents=True, exist_ok=True)

def cosine_similarity(v1, v2):
    return np.dot(v1, v2)

def fetch_best_match(conn, embedding):
    """Return (employee_id, erp_emp_code, similarity) for the nearest embedding.
    pgvector returns cosine distance via the `<=>` operator; we convert to similarity.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT employee_id, erp_emp_code,
                   1 - (embedding <=> %s)::float / 2 AS similarity
            FROM face_embeddings
            ORDER BY embedding <=> %s
            LIMIT 1;
            """,
            (embedding.tobytes(), embedding.tobytes()),
        )
        row = cur.fetchone()
        if row:
            return row[0], row[1], row[2]
    return None, None, 0.0

def save_flagged_crop(frame, bbox, cam_id):
    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2]
    ts = int(time.time() * 1000)
    filename = f"{cam_id}_{ts}.jpg"
    out_path = FLAGGED_DIR / filename
    cv2.imwrite(str(out_path), crop)
    return str(out_path)

# ----------------------------------------------------------------------
stop_requested = False

def signal_handler(sig, frame):
    global stop_requested
    stop_requested = True
    logging.info("Shutdown signal received – stopping worker…")

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def main_loop():
    # Initialise video stream
    stream = VideoStream(CAMERA_SOURCE)

    pg_conn = None
    while not stop_requested:
        # Ensure DB connection
        if pg_conn is None:
            try:
                pg_conn = get_pg_conn()
                pg_conn.autocommit = True
                logging.info("PostgreSQL connection established")
            except Exception as e:
                logging.error(f"Postgres connection failed: {e}")
                time.sleep(2)
                continue

        frame = stream.read()
        if frame is None:
            time.sleep(0.1)
            continue

        detections = detect_and_embed(frame)
        for det in detections:
            emb = det["embedding"]
            bbox = det["bbox"]
            emp_id, emp_code, sim = fetch_best_match(pg_conn, emb)

            # ---------- Three‑Tier Confidence Gate ----------
            if sim > 0.65 and emp_id is not None:
                # Tier 1 – Verified
                lock_key = f"att_lock:{CAMERA_ID}:{emp_id}"
                acquired = redis_client.set(lock_key, "1", ex=300, nx=True)
                if acquired:
                    with pg_conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO attendance_events (employee_id, camera_id, confidence)
                            VALUES (%s, %s, %s);
                            """,
                            (emp_id, CAMERA_ID, sim),
                        )
                    logging.info(f"✅ Verified {emp_code} (sim={sim:.3f}) – lock acquired")
                else:
                    logging.debug(f"🔒 Duplicate lock for {emp_code} – skipping")
            elif 0.45 <= sim <= 0.65 and emp_id is not None:
                # Tier 2 – Borderline (review)
                crop_path = save_flagged_crop(frame, bbox, CAMERA_ID)
                with pg_conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO flagged_reviews (suggested_employee_id, camera_id, confidence, snapshot_path)
                        VALUES (%s, %s, %s, %s);
                        """,
                        (emp_id, CAMERA_ID, sim, crop_path),
                    )
                logging.info(f"⚠️ Borderline {emp_code} (sim={sim:.3f}) – saved {crop_path}")
            else:
                # Tier 3 – Unknown / Guest
                logging.debug(f"❓ Unknown face (sim={sim:.3f}) – ignored")

            # Visual feedback when not headless
            if not HEADLESS_MODE:
                label = (
                    "Match" if sim > 0.65 else ("Review" if 0.45 <= sim <= 0.65 else "Unknown")
                )
                color = (
                    (0, 255, 0) if label == "Match" else (
                        (0, 255, 255) if label == "Review" else (0, 0, 255)
                    )
                )
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{label} {sim:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

        # Show window if applicable
        if not HEADLESS_MODE:
            cv2.imshow("Starbase Vision Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_requested = True
                break

        # 4 FPS loop
        time.sleep(0.25)

    # Cleanup
    stream.stop()
    if pg_conn:
        pg_conn.close()
    if not HEADLESS_MODE:
        cv2.destroyAllWindows()
    logging.info("Worker stopped cleanly.")

if __name__ == "__main__":
    main_loop()

