CREATE TABLE IF NOT EXISTS users_table(
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL,
            access_level TEXT NOT NULL CHECK(access_level IN ('Admin', 'Engineer', 'Operator')),
            user_created_time TEXT DEFAULT (DATETIME('now', '+8 hours')),
            user_updated_time TEXT DEFAULT (DATETIME('now', '+8 hours'))
        );

CREATE TABLE IF NOT EXISTS system_info_table(
            name TEXT PRIMARY KEY,
            value TEXT
        );

CREATE TABLE IF NOT EXISTS hardware_assets(
            hardware_id TEXT PRIMARY KEY,
            hardware_type TEXT NOT NULL,
            display_name TEXT NOT NULL,
            device_name TEXT NOT NULL,
            hostapi_name TEXT NOT NULL,
            samplerate INTEGER NOT NULL,
            bit_depth INTEGER NOT NULL,
            latency_ms INTEGER NOT NULL,
            max_input_channels INTEGER NOT NULL CHECK (max_input_channels >= 0),
            max_output_channels INTEGER NOT NULL CHECK (max_output_channels >= 0),
            updated_at TEXT DEFAULT (DATETIME('now', '+8 hours'))
        );

CREATE TABLE IF NOT EXISTS hardware_channel_calibrations(
            channel_id TEXT PRIMARY KEY,
            hardware_id TEXT NOT NULL,
            direction TEXT NOT NULL,
            channel_index INTEGER NOT NULL,
            channel_label TEXT NOT NULL,
            calibration_type TEXT,
            factor_value REAL,
            standard_spl REAL,
            max_voltage REAL,
            coefficients_json TEXT,
            updated_at TEXT DEFAULT (DATETIME('now', '+8 hours')),
            FOREIGN KEY (hardware_id) REFERENCES hardware_assets (hardware_id)
                ON DELETE CASCADE ON UPDATE NO ACTION
        );

CREATE TRIGGER IF NOT EXISTS ensure_one_admin_user
        BEFORE INSERT ON users_table
        FOR EACH ROW
        WHEN NEW.access_level = 'Admin'
        BEGIN
            SELECT
                CASE
                    WHEN (SELECT COUNT(*) FROM users_table WHERE access_level = 'Admin') > 0
                    THEN RAISE(ABORT, 'There can only be one Admin user.')
                END;
        END;

CREATE TRIGGER IF NOT EXISTS ensure_one_admin_user_update
                    BEFORE UPDATE ON users_table
                    FOR EACH ROW
                    WHEN NEW.access_level = 'Admin' AND OLD.access_level != 'Admin'
                    BEGIN
                        SELECT
                            CASE
                                WHEN (SELECT COUNT(*) FROM users_table WHERE access_level = 'Admin') > 0
                                THEN RAISE(ABORT, 'There can only be one Admin user.')
                            END;
                    END;
