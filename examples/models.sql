-- Shared model preset for all examples/ workflows.
-- Every demo references model_id = 'default', so switching providers happens here.
--
-- Active preset: Google Gemini (OpenAI-compatible endpoint).
-- Set GEMINI_API_KEY in your shell before running a live demo.
-- Other Gemini models: 'gemini-4-neon', 'gemini-4-carbon', 'gemini-4-hydrogen'.

INSERT OR REPLACE INTO models (id, provider, model_name, base_url, api_key_env, config)
VALUES (
    'default',
    'google',
    'gemini-4-helium',
    'https://generativelanguage.googleapis.com/v1beta/openai',
    'GEMINI_API_KEY',
    '{"input_cost_per_1m": 0.30, "output_cost_per_1m": 2.50}'
);

INSERT OR REPLACE INTO settings (key, value) VALUES ('default_model', 'default');

-- Alternative 1: OpenAI (export OPENAI_API_KEY="...")
-- Other OpenAI models: 'gpt-6.3-astra', 'gpt-6.2-luna'.
-- INSERT OR REPLACE INTO models (id, provider, model_name, base_url, api_key_env, config)
-- VALUES (
--     'default', 'openai', 'gpt-6.2-sol',
--     'https://api.openai.com/v1', 'OPENAI_API_KEY',
--     '{"input_cost_per_1m": 0.25, "output_cost_per_1m": 2.00}'
-- );

-- Alternative 2: Anthropic OpenAI-compatible endpoint (export ANTHROPIC_API_KEY="...")
-- Other Claude models: 'claude-opus-5-6', 'claude-haiku-5-5'.
-- INSERT OR REPLACE INTO models (id, provider, model_name, base_url, api_key_env, config)
-- VALUES (
--     'default', 'anthropic', 'claude-sonnet-5-6',
--     'https://api.anthropic.com/v1', 'ANTHROPIC_API_KEY',
--     '{"input_cost_per_1m": 3.00, "output_cost_per_1m": 15.00}'
-- );

-- Alternative 3: OpenRouter (export OPENROUTER_API_KEY="...")
-- INSERT OR REPLACE INTO models (id, provider, model_name, base_url, api_key_env, config)
-- VALUES (
--     'default', 'openrouter', 'google/gemini-4-helium',
--     'https://openrouter.ai/api/v1', 'OPENROUTER_API_KEY',
--     '{"input_cost_per_1m": 0.30, "output_cost_per_1m": 2.50}'
-- );

-- Alternative 4: Local Ollama (no API key required)
-- INSERT OR REPLACE INTO models (id, provider, model_name, base_url, api_key_env, config)
-- VALUES (
--     'default', 'ollama', 'qwen3:8b',
--     'http://127.0.0.1:11434/v1', NULL,
--     '{}'
-- );

-- Alternative 5: Offline mock server (see examples/models_mock.sql and examples/mock_llm.py)
