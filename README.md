# HealForge

HealForge reads a failing pull request, collects source and CI evidence, and asks a configured model for a candidate patch. Verification can use Docker or a configured remote sandbox.

## Run the offline verification suite

Use the root application for development. In a Python 3.12 virtual environment, run `python -m pip install -r requirements.txt`, then `python -m pytest -q`. Start the local interface with `python -m uvicorn app.main:app --host 127.0.0.1`. The health endpoint is `/api/health`. Provider and sandbox tests use doubles. External model quality, repository writes and hosted execution require separate evaluation.

The privacy checks cover changed-file patches, rename metadata, pull-request text, check output and source snippets. Recognized token formats are redacted before model context is returned. Pattern matching cannot detect every confidential identifier. Use a repository approved for the configured provider.

## Source layout

- `app/main.py` defines the HTTP API.
- `app/context.py` selects diagnostic evidence.
- `app/ai.py` handles model responses.
- `app/runner.py` and `app/verifier.py` prepare and verify candidate changes.
- `tests/` contains offline tests. `static/` serves the FastAPI interface. `public/` contains assets for static hosting.

Copy `.env.example` to `.env` for local configuration. Keep provider credentials out of Git. See [SECURITY.md](SECURITY.md) for execution and publishing controls.

## Implementation flow

```mermaid
flowchart TD
    P["Pull-request metadata"] --> C["Filtered diagnostic context"]
    S["Source and check output"] --> C
    C --> D["Model diagnosis"]
    D --> R["Candidate patch"]
    R --> V["Sandbox verification"]
```
