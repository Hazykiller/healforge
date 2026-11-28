from app.context import build_context
from app.security import is_safe_repo_path


def test_all_evidence_channels_are_filtered():
    marker = "ghp_" + "Z" * 36
    context = build_context({"body": marker}, [
        {"filename": "config.py", "patch": marker},
        {"filename": ".env", "patch": "private fixture"},
        {"filename": "new.txt", "previous_filename": ".env", "patch": "old fixture"},
    ], [{"output": {"text": marker}}], {"config.py": marker})
    assert marker not in context
    assert "private fixture" not in context
    assert "old fixture" not in context
    assert "[REDACTED_GITHUB_TOKEN]" in context


def test_repository_metadata_is_protected():
    assert not is_safe_repo_path(".git/config")
    assert not is_safe_repo_path(".")
