-- ═══════════════════════════════════════════════════════════════
-- Starbase Vision Attendance — Database Initialization
-- ═══════════════════════════════════════════════════════════════

-- ── Extensions ───────────────────────────────────────────────────
CREATE EXTENSION IF NOT EXISTS vector;


-- ── Table: employees ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS employees (
    id          SERIAL PRIMARY KEY,
    erp_emp_code VARCHAR(50)  UNIQUE NOT NULL,
    full_name    VARCHAR(120) NOT NULL,
    branch_name  VARCHAR(80)  NOT NULL,
    is_active    BOOLEAN      DEFAULT TRUE,
    created_at   TIMESTAMPTZ  DEFAULT NOW()
);


-- ── Table: face_embeddings ───────────────────────────────────────
CREATE TABLE IF NOT EXISTS face_embeddings (
    id          SERIAL PRIMARY KEY,
    employee_id INT          NOT NULL REFERENCES employees(id) ON DELETE CASCADE,
    embedding   vector(512)  NOT NULL,
    angle_tag   VARCHAR(30)  NOT NULL,
    created_at  TIMESTAMPTZ  DEFAULT NOW()
);

-- HNSW index for fast approximate cosine-similarity search
CREATE INDEX IF NOT EXISTS face_embeddings_embedding_hnsw_idx
    ON face_embeddings
    USING hnsw (embedding vector_cosine_ops);


-- ── Table: attendance_events ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS attendance_events (
    id          BIGSERIAL PRIMARY KEY,
    employee_id INT          NOT NULL REFERENCES employees(id) ON DELETE CASCADE,
    camera_id   VARCHAR(50)  NOT NULL,
    confidence  REAL         NOT NULL,
    event_time  TIMESTAMPTZ  DEFAULT NOW(),
    erp_synced  BOOLEAN      DEFAULT FALSE
);


-- ── Table: flagged_reviews ────────────────────────────────────────
CREATE TABLE IF NOT EXISTS flagged_reviews (
    id                   BIGSERIAL PRIMARY KEY,
    suggested_employee_id INT         REFERENCES employees(id) ON DELETE SET NULL,
    camera_id            VARCHAR(50)  NOT NULL,
    confidence           REAL         NOT NULL,
    snapshot_path        TEXT         NOT NULL,
    status               VARCHAR(20)  DEFAULT 'pending',
    captured_at          TIMESTAMPTZ  DEFAULT NOW()
);


-- ── View: daily_attendance_summary ───────────────────────────────
CREATE OR REPLACE VIEW daily_attendance_summary AS
SELECT
    e.erp_emp_code,
    e.full_name,
    e.branch_name,
    (ae.event_time AT TIME ZONE 'Asia/Dhaka')::DATE AS work_date,
    MIN(ae.event_time)                               AS first_in,
    MAX(ae.event_time)                               AS last_out,
    COUNT(*)                                         AS total_detections
FROM attendance_events ae
JOIN employees e ON e.id = ae.employee_id
GROUP BY
    e.erp_emp_code,
    e.full_name,
    e.branch_name,
    (ae.event_time AT TIME ZONE 'Asia/Dhaka')::DATE;

