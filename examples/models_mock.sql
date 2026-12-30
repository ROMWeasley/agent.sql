-- Offline mock model preset for examples/ (used with examples/mock_llm.py).
-- Non-zero pricing lets trace, runs, and max_cost_usd demos show realistic costs.

INSERT OR REPLACE INTO models (id, provider, model_name, base_url, api_key_env, config)
VALUES (
    'default',
    'mock',
    'mock-v1',
    'http://127.0.0.1:8765/v1',
    NULL,
    '{"input_cost_per_1m": 0.50, "output_cost_per_1m": 1.50}'
);

INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', 'default');
