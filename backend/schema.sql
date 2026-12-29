-- Cloudflare D1 schema for Leave a Little Light
-- Stores ONLY anonymous star coordinates and appearance (zero PII).
CREATE TABLE IF NOT EXISTS stars (
  id TEXT PRIMARY KEY,
  nx REAL NOT NULL CHECK (nx >= 0.02 AND nx <= 0.98),
  ny REAL NOT NULL CHECK (ny >= 0.04 AND ny <= 0.96),
  r  REAL NOT NULL DEFAULT 2.5,
  color TEXT NOT NULL DEFAULT '#fff6df',
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stars_created ON stars(created_at DESC);
