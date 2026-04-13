CREATE TABLE IF NOT EXISTS logs (
    id SERIAL PRIMARY KEY,
    text TEXT NOT NULL,
    model1_label TEXT,
    model1_prob FLOAT,
    model2_label TEXT,
    model2_prob FLOAT,
    model3_label TEXT,
    model3_prob FLOAT,
    created_at TIMESTAMP DEFAULT NOW()
);