
CREATE TABLE IF NOT EXISTS user (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL  
);

-- Table to store fertilizer recommendation history for each user
CREATE TABLE IF NOT EXISTS recommendation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    temperature REAL,
    humidity REAL,
    moisture REAL,
    nitrogen REAL,
    phosphorus REAL,
    potassium REAL,
    soil_type TEXT,
    crop_type TEXT,
    recommendation TEXT,
    confidence REAL,
    FOREIGN KEY(user_id) REFERENCES user(id) ON DELETE CASCADE
);
