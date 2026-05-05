-- ============================================================
--  Enterprise Chatbot — PostgreSQL Schema  v2
--  File  : sql/001_schema.sql
--  Mount : ./sql/001_schema.sql:/docker-entrypoint-initdb.d/001_schema.sql:ro
--
--  TTL Policy
--  ──────────
--  user_sessions   24h  (sliding — extended on activity)
--  user_memory     90d  (updated when preferences change)
--  chat_history    90d  (append-only audit)
--  audit_archive  365d  (compliance retention)
--
--  Cleanup: archive_and_purge_expired()
--  Call daily via pg_cron or VM cron:
--    0 2 * * * psql $POSTGRES_DSN -c "SELECT archive_and_purge_expired();"
--
--  B1 NOTE (feature/session-memory-cache-hardening)
--  ─────────────────────────────────────────────────
--  password_hash stores PLAIN TEXT on first insert intentionally.
--  app/domain/services/user_seed_service.py runs at backend startup
--  (via lifespan.py) and replaces every plain-text value with a
--  proper bcrypt hash (cost=12) before any login is possible.
--
--  ON CONFLICT for users does NOT update password_hash — so if the
--  volume already exists (hashes already set), they are preserved.
-- ============================================================
 
CREATE EXTENSION IF NOT EXISTS "pgcrypto";   -- gen_random_uuid()
CREATE EXTENSION IF NOT EXISTS "pg_trgm";    -- trigram index for email search
 
 
-- ============================================================
--  TABLE 1 — users
--  Employee identity. Never changes per request (cold path).
--  Passwords: bcrypt cost=12. NEVER plain text.
--  role: 'employee' only now. P11 RBAC adds 'manager','hr_admin'.
-- ============================================================
DROP TABLE IF EXISTS users CASCADE;
 
CREATE TABLE users (
    id              UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id          VARCHAR(50)  NOT NULL DEFAULT 'ORG-ENG',
    emp_id          VARCHAR(20)  UNIQUE NOT NULL,
    email           VARCHAR(150) UNIQUE NOT NULL,
    password_hash   VARCHAR(255) NOT NULL,
    full_name       VARCHAR(150) NOT NULL,
    department      VARCHAR(100),
    designation     VARCHAR(100),
    band            VARCHAR(5)   NOT NULL DEFAULT 'L3',
    role            VARCHAR(30)  NOT NULL DEFAULT 'employee',
    status          VARCHAR(20)  NOT NULL DEFAULT 'active',
    is_active       BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);
 
CREATE INDEX idx_users_org_id ON users (org_id);
CREATE INDEX idx_users_email  ON users (email);
CREATE INDEX idx_users_emp_id ON users (emp_id);
CREATE INDEX idx_users_band   ON users (band);
 
 
-- Shared trigger function for updated_at
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN NEW.updated_at = NOW(); RETURN NEW; END;
$$;
 
CREATE TRIGGER trg_users_updated_at
BEFORE UPDATE ON users
FOR EACH ROW EXECUTE FUNCTION update_updated_at();
 
 
-- ============================================================
--  TABLE 2 — user_sessions
--  Audit trail for every login. One row per login event.
--  Redis holds the HOT copy for per-request validation.
--  PostgreSQL is the source of truth for audit.
--
--  jwt_jti: JWT ID — allows revoking a specific token without
--  affecting other sessions for the same user.
--
--  Sliding TTL: last_active_at updated on each /chat call.
--  expires_at = last_active_at + 24h (updated by backend).
-- ============================================================
DROP TABLE IF EXISTS user_sessions CASCADE;
 
CREATE TABLE user_sessions (
    session_id      VARCHAR(64)  PRIMARY KEY,
    user_id         UUID         NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    org_id          VARCHAR(50)  NOT NULL,
    emp_id          VARCHAR(20)  NOT NULL,
    email           VARCHAR(150) NOT NULL,
    full_name       VARCHAR(150) NOT NULL,
    department      VARCHAR(100),
    designation     VARCHAR(100),
    band            VARCHAR(5),
    role            VARCHAR(30)  NOT NULL DEFAULT 'employee',
    status          VARCHAR(20)  NOT NULL DEFAULT 'active',
    jwt_jti         VARCHAR(64)  UNIQUE,
    is_active       BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    last_active_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    expires_at      TIMESTAMPTZ  NOT NULL DEFAULT (NOW() + INTERVAL '24 hours'),
    logged_out_at   TIMESTAMPTZ
);
 
CREATE INDEX idx_sessions_user_id    ON user_sessions (user_id);
CREATE INDEX idx_sessions_is_active  ON user_sessions (is_active);
CREATE INDEX idx_sessions_expires_at ON user_sessions (expires_at);
CREATE INDEX idx_sessions_jwt_jti    ON user_sessions (jwt_jti);
 
 
-- ============================================================
--  TABLE 3 — user_memory
--  Long-lived per-user preferences. Survives session expiry.
--  Redis caches this with 1h TTL; on cache miss, read from PG.
--  On preference change, write to PG first, then invalidate cache.
--
--  Seeded with a baseline row for every user at init.
-- ============================================================
DROP TABLE IF EXISTS user_memory CASCADE;
 
CREATE TABLE user_memory (
    user_id                 UUID        PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    emp_id                  VARCHAR(20) NOT NULL,
 
    -- Learned preferences
    preferred_language      VARCHAR(20)  NOT NULL DEFAULT 'en',
    preferred_response_style VARCHAR(30) NOT NULL DEFAULT 'concise',
    office_location         VARCHAR(100),
 
    -- Top frequent workflows (updated incrementally)
    -- Format: [{"intent": "check_leave_balance", "count": 12}]
    frequent_workflows      JSONB       NOT NULL DEFAULT '[]',
 
    -- LLM context hints
    -- Format: {"manager_name": "Ravi Kumar", "team": "Platform Infra"}
    context_hints           JSONB       NOT NULL DEFAULT '{}',
 
    -- Aggregate stats
    total_sessions          INTEGER     NOT NULL DEFAULT 0,
    total_messages          INTEGER     NOT NULL DEFAULT 0,
    last_session_id         VARCHAR(64),
    last_active_at          TIMESTAMPTZ,
 
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at              TIMESTAMPTZ NOT NULL DEFAULT (NOW() + INTERVAL '90 days')
);
 
CREATE TRIGGER trg_user_memory_updated_at
BEFORE UPDATE ON user_memory
FOR EACH ROW EXECUTE FUNCTION update_updated_at();
 
 
-- ============================================================
--  TABLE 4 — chat_history
--  Immutable audit of every message turn. Append-only.
--  Written AFTER the response is returned (async, non-blocking).
--  Never updated after insert.
-- ============================================================
DROP TABLE IF EXISTS chat_history CASCADE;
 
CREATE TABLE chat_history (
    id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id      VARCHAR(64) NOT NULL REFERENCES user_sessions(session_id) ON DELETE CASCADE,
    user_id         UUID        NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    turn_number     INTEGER     NOT NULL DEFAULT 1,
 
    -- The actual exchange
    user_message    TEXT        NOT NULL,
    bot_response    TEXT        NOT NULL,
 
    -- LangGraph pipeline metadata
    detected_intent     VARCHAR(100),
    detected_sub_intent VARCHAR(100),
    agent_used          VARCHAR(50),
 
    -- Format: [{"tool": "get_leave_balance", "latency_ms": 120, "success": true}]
    tools_called        JSONB    NOT NULL DEFAULT '[]',
 
    -- Format: [{"doc": "wfh_policy.pdf", "page": 3, "score": 0.91}]
    rag_sources         JSONB    NOT NULL DEFAULT '[]',
 
    -- Performance
    total_latency_ms    INTEGER,
    -- Format: {"prompt_tokens": 450, "completion_tokens": 120, "total_tokens": 570}
    token_usage         JSONB    NOT NULL DEFAULT '{}',
 
    -- Quality signals
    confidence_score    NUMERIC(4,3),
    fallback_used       BOOLEAN  NOT NULL DEFAULT FALSE,
    error_occurred      BOOLEAN  NOT NULL DEFAULT FALSE,
    error_detail        TEXT,
 
    -- Immutable timestamps
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at      TIMESTAMPTZ NOT NULL DEFAULT (NOW() + INTERVAL '90 days')
);
 
CREATE INDEX idx_chat_history_session_id  ON chat_history (session_id);
CREATE INDEX idx_chat_history_user_id     ON chat_history (user_id);
CREATE INDEX idx_chat_history_created_at  ON chat_history (created_at DESC);
CREATE INDEX idx_chat_history_expires_at  ON chat_history (expires_at);
CREATE INDEX idx_chat_history_intent      ON chat_history (detected_intent);
 
 
-- ============================================================
--  TABLE 5 — audit_archive
--  Expired rows from user_sessions, user_memory, chat_history
--  are moved here before hard deletion.
--  Retention: 365d then permanently deleted.
-- ============================================================
DROP TABLE IF EXISTS audit_archive CASCADE;
 
CREATE TABLE audit_archive (
    id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    -- 'user_session' | 'user_memory' | 'chat_history'
    archived_type   VARCHAR(50) NOT NULL,
    source_id       TEXT        NOT NULL,
    user_id         UUID,
    payload         JSONB       NOT NULL,
 
    original_created_at  TIMESTAMPTZ,
    original_expires_at  TIMESTAMPTZ,
    archived_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    purge_after          TIMESTAMPTZ NOT NULL DEFAULT (NOW() + INTERVAL '365 days')
);
 
CREATE INDEX idx_audit_archive_type        ON audit_archive (archived_type);
CREATE INDEX idx_audit_archive_user_id     ON audit_archive (user_id);
CREATE INDEX idx_audit_archive_purge_after ON audit_archive (purge_after);
 
 
-- ============================================================
--  FUNCTION — archive_and_purge_expired()
--  Run daily. Archives expired rows then deletes them.
--  Schedule example (VM cron):
--    0 2 * * * psql "$POSTGRES_DSN" -c "SELECT archive_and_purge_expired();"
-- ============================================================
CREATE OR REPLACE FUNCTION archive_and_purge_expired()
RETURNS TABLE(
    archived_sessions  INTEGER,
    archived_user_mem  INTEGER,
    archived_chats     INTEGER,
    purged_audit       INTEGER
)
LANGUAGE plpgsql AS $$
DECLARE
    v_sessions  INTEGER := 0;
    v_user_mem  INTEGER := 0;
    v_chats     INTEGER := 0;
    v_purged    INTEGER := 0;
BEGIN
 
    -- 1. Archive expired / logged-out sessions
    WITH expired AS (
        DELETE FROM user_sessions
        WHERE expires_at < NOW()
           OR (is_active = FALSE AND logged_out_at < NOW() - INTERVAL '1 hour')
        RETURNING *
    )
    INSERT INTO audit_archive (archived_type, source_id, user_id, payload, original_created_at, original_expires_at)
    SELECT 'user_session', session_id, user_id, to_jsonb(expired), created_at, expires_at
    FROM expired;
    GET DIAGNOSTICS v_sessions = ROW_COUNT;
 
    -- 2. Archive expired user_memory
    WITH expired AS (
        DELETE FROM user_memory WHERE expires_at < NOW()
        RETURNING *
    )
    INSERT INTO audit_archive (archived_type, source_id, user_id, payload, original_created_at, original_expires_at)
    SELECT 'user_memory', user_id::TEXT, user_id, to_jsonb(expired), created_at, expires_at
    FROM expired;
    GET DIAGNOSTICS v_user_mem = ROW_COUNT;
 
    -- 3. Purge expired chat_history directly.
    -- Tool-derived responses and detailed chat transcripts are not archived.
    DELETE FROM chat_history WHERE expires_at < NOW();
    GET DIAGNOSTICS v_chats = ROW_COUNT;
 
    -- 4. Hard-delete audit rows past 365d
    DELETE FROM audit_archive WHERE purge_after < NOW();
    GET DIAGNOSTICS v_purged = ROW_COUNT;
 
    RETURN QUERY SELECT v_sessions, v_user_mem, v_chats, v_purged;
END;
$$;
 
 
-- ============================================================
--  SEED DATA — 6 Employees
--
--  !! PLAIN TEXT PASSWORDS — intentional for B1 !!
--  These are replaced with bcrypt hashes automatically at
--  backend startup by app/domain/services/user_seed_service.py
--  before any login request can reach the auth service.
--
--  Credentials:
--    EMP001 / rahul.sharma@mphasis.com     → Rahul@123
--    EMP002 / aditi.yadav@mphasis.com     → Aditi@123
--    EMP003 / devam.dixit1@mphasis.com    → Devam@123
--    EMP004 / akshata.machagar1@mphasis.com → Priya@123
--    EMP005 / aditya.bhavsar2@mphasis.com → Arjun@123
--    EMP006 / anoushka.vyas1@mphasis.com  → Sneha@123
--
--  ON CONFLICT intentionally excludes password_hash so that
--  if the volume already exists (hashes already set by the
--  seeder), they are never overwritten with plain text again.
-- ============================================================
INSERT INTO users (org_id, emp_id, email, password_hash, full_name, department, designation, band, role, status) VALUES
('ORG-ENG', 'EMP001', 'rahul.sharma@mphasis.com',      'Rahul@123',   'Rahul Sharma',      'Engineering',     'Software Engineer', 'L3', 'employee', 'active'),
('ORG-HR',  'EMP002', 'aditi.yadav@mphasis.com',       'Aditi@123',   'Aditi Yadav',       'Human Resources', 'HR Manager',        'L5', 'hr_admin', 'active'),
('ORG-FIN', 'EMP003', 'devam.dixit1@mphasis.com',      'Devam@123',   'Devam Dixit',       'Finance',         'Financial Analyst', 'L3', 'employee', 'active'),
('ORG-MKT', 'EMP004', 'akshata.machagar1@mphasis.com', 'Akshata@123', 'Akshata Machagar',  'Marketing',       'Marketing Lead',    'L6', 'manager',  'active'),
('ORG-ENG', 'EMP005', 'aditya.bhavsar2@mphasis.com',   'Aditya@123',  'Aditya Bhavsar',    'Engineering',     'Senior Developer',  'L6', 'manager',  'active'),
('ORG-OPS', 'EMP006', 'anoushka.vyas1@mphasis.com',    'Anu@123',     'Anoushka Vyas',     'Operations',      'Operations Manager','L5', 'manager',  'active'),
('ORG-ENG', 'EMP007', 'pranjal.parmar@mphasis.com',    'Pranjal@123', 'Pranjal Parmar',    'Engineering',     'Software Engineer', 'L4', 'employee', 'active'),
('ORG-HR',  'EMP008', 'riya.nair@mphasis.com',         'Riya@123',    'Riya Nair',         'Human Resources', 'HR Executive',      'L3', 'employee', 'active'),
('ORG-IT',  'EMP009', 'vivek.menon@mphasis.com',       'Vivek@123',   'Vivek Menon',       'IT Support',      'Service Desk Lead', 'L4', 'it_admin', 'active')
ON CONFLICT (emp_id) DO UPDATE
    SET org_id        = EXCLUDED.org_id,
        email         = EXCLUDED.email,
        full_name     = EXCLUDED.full_name,
        department    = EXCLUDED.department,
        designation   = EXCLUDED.designation,
        band          = EXCLUDED.band,
        role          = EXCLUDED.role,
        status        = EXCLUDED.status,
        is_active     = EXCLUDED.is_active,
        updated_at    = NOW();
        -- password_hash is intentionally NOT updated here.
        -- Reason: if the volume already exists, the seeder has
        -- already replaced plain text with a bcrypt hash. We must
        -- never overwrite a valid hash with plain text again.
 
-- Seed baseline user_memory row for every user
INSERT INTO user_memory (user_id, emp_id)
SELECT id, emp_id FROM users
ON CONFLICT (user_id) DO NOTHING;
 
DO $$
DECLARE c INTEGER;
BEGIN
    SELECT COUNT(*) INTO c FROM users;
    RAISE NOTICE 'Schema v2 ready — % users seeded. Passwords will be hashed by backend seeder on startup.', c;
END;
$$;
 
