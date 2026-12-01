CREATE TABLE IF NOT EXISTS audio_data_table(
            audio_data_id TEXT PRIMARY KEY,
            file_path TEXT NOT NULL UNIQUE,
            product_model TEXT NOT NULL,
            sample_rate INTEGER NOT NULL CHECK (sample_rate > 0),
            record_date DATETIME NOT NULL,
            labels TEXT,
            barcode TEXT,
            stimulus_id TEXT,
            FOREIGN KEY (stimulus_id) REFERENCES stimulus_signal_table (stimulus_id) ON DELETE NO ACTION ON UPDATE NO ACTION
        );

CREATE TABLE IF NOT EXISTS stimulus_signal_table(
            stimulus_id TEXT PRIMARY KEY,
            stimulus_method TEXT NOT NULL,
            stimulus_type TEXT NOT NULL,
            repeat_times INTEGER NOT NULL CHECK (repeat_times > 0),
            start_freq INTEGER DEFAULT NULL CHECK (start_freq >= 10),
            stop_freq INTEGER DEFAULT NULL CHECK (stop_freq >= 10 AND stop_freq <= 24000),
            sample_rate INTEGER NOT NULL CHECK (sample_rate > 0),
            total_time INTEGER NOT NULL CHECK (total_time > 0),
            num_steps INTEGER DEFAULT NULL CHECK (num_steps >= 0),
            voltage_type TEXT NOT NULL DEFAULT 'RMS',
            voltage REAL NOT NULL DEFAULT 1.0,
            is_default INTEGER NOT NULL CHECK (is_default IN (0, 1)),
            stimulus_name TEXT,
            stimulus_metadata_json TEXT
        );

CREATE TABLE IF NOT EXISTS training_model_table(
            model_id TEXT PRIMARY KEY,
            model_name TEXT NOT NULL UNIQUE,
            model_path TEXT NOT NULL UNIQUE,
            config_path TEXT NOT NULL,
            input_dim TEXT NOT NULL,
            output_dim INTEGER NOT NULL,
            accuracy REAL CHECK (accuracy >= 0 and accuracy <= 1),
            update_date DATETIME NOT NULL,
            model_description TEXT
        );
