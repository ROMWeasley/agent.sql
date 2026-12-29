-- Finalize a run row after the kernel cursor closes.
-- Bound parameters: :run_id (int), :status (text), :result (JSON text or NULL), :usage (JSON text), :messages (JSON array text or NULL).
UPDATE runs
SET
    status      = :status,
    result      = CASE WHEN :result IS NOT NULL THEN json(:result) END,
    usage       = json(:usage),
    messages    = CASE WHEN :messages IS NOT NULL THEN json(:messages) END,
    finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
WHERE id = :run_id;
