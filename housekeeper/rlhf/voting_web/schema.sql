CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  token TEXT NOT NULL UNIQUE,              -- private to the participant's browser, never exported
  participant TEXT NOT NULL,               -- anonymous random id
  profile TEXT NOT NULL CHECK (profile IN ('independent','companion')),
  vote_type TEXT NOT NULL CHECK (vote_type IN ('real','test')),
  target INTEGER NOT NULL,
  created_at REAL NOT NULL,
  completed_at REAL);
CREATE TABLE IF NOT EXISTS presentations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id INTEGER NOT NULL REFERENCES sessions(id),
  position INTEGER NOT NULL,
  set_name TEXT NOT NULL, pair_id TEXT NOT NULL, scenario_id TEXT NOT NULL,
  left_trajectory TEXT NOT NULL, right_trajectory TEXT NOT NULL,
  UNIQUE (session_id, pair_id));
CREATE TABLE IF NOT EXISTS judgments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  presentation_id INTEGER NOT NULL UNIQUE REFERENCES presentations(id),
  choice TEXT NOT NULL CHECK (choice IN ('left','right','equal','unsure')),
  response_ms INTEGER, watched_fully INTEGER NOT NULL, answered_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS idx_sessions_participant ON sessions(participant);
