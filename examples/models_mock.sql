-- Offline mock model presets for examples/ (used with examples/mock_llm.py).
-- Two tiers with different pricing let trace, runs, and max_cost_usd reflect multi-model routing.

INSERT OR REPLACE INTO models (id, provider, model_name, base_url, api_key_env, config)
VALUES
    (
        'default', 'mock', 'mock-fast',
        'http://127.0.0.1:8765/v1', NULL,
        '{"input_cost_per_1m": 0.20, "output_cost_per_1m": 0.80}'
    ),
    (
        'strong', 'mock', 'mock-strong',
        'http://127.0.0.1:8765/v1', NULL,
        '{"input_cost_per_1m": 2.00, "output_cost_per_1m": 8.00}'
    );

INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', 'default');
