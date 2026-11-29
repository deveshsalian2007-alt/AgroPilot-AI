"""Tests for scripts/secret_scan.py and the git hooks.

Fake credentials are assembled at run time so this file itself never
contains a string that looks like a real key.

Run:  python -m pytest scripts/test_secret_scan.py -q
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import secret_scan  # noqa: E402

FAKE_AWS_ID = "AKIA" + "Q3EGRT5YHB7KLM2N"
FAKE_AWS_SECRET = "wJalrXUtnFEMI" + "K7MDENGbPxRfiCYzq9Lm0aB1x2Y"  # secret-scan: allow (test fixture)
FAKE_GH = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


def _rules(text: str) -> set[str]:
    return {f.rule for f in secret_scan.scan_text(text, "x")}


def test_detects_aws_access_key_id():
    assert "aws-access-key-id" in _rules(f"key = '{FAKE_AWS_ID}'")


def test_detects_aws_secret_assignment():
    assert "aws-secret-access-key" in _rules(f"aws_secret_access_key = {FAKE_AWS_SECRET}")
    assert "aws-secret-access-key" in _rules(f'AWS_SECRET_ACCESS_KEY="{FAKE_AWS_SECRET}"')


def test_detects_private_key_and_tokens():
    assert "private-key-block" in _rules("-----BEGIN RSA " + "PRIVATE KEY-----")
    assert "github-token" in _rules(f"token: {FAKE_GH}")
    assert "generic-secret-env-line" in _rules("BEDROCK_API_TOKEN=s3cr3tValue123")


def test_placeholders_and_allow_marker_pass():
    assert not _rules("AWS_SECRET_ACCESS_KEY=your-secret-here")
    assert not _rules("AWS_ACCESS_KEY_ID=AKIA" + "IOSFODNN7EXAMPLE")
    assert not _rules(f"key = '{FAKE_AWS_ID}'  # secret-scan: allow")
    assert not _rules("password = os.environ['DB_PASSWORD']")
    assert not _rules("BEDROCK_MODEL_ID=")


def test_blocked_filenames():
    for name in [".env", "backend-amit/.env.production", "prod.env", "deploy/key.pem",
                 "home/.aws/credentials", "credentials.csv", "admin_accessKeys.csv",
                 "infra/terraform.tfstate", "id_ed25519"]:
        assert secret_scan.blocked_filename(name), name
    for name in [".env.example", "README.md", "id_ed25519.pub", "infra/dev.tfvars.example",
                 "geospatial-snehendu/agropilot_geo/stac.py"]:
        assert not secret_scan.blocked_filename(name), name


@pytest.fixture()
def temp_repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}

    def git(*args, check=True):
        return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=check)

    git("init", "-q", "-b", "main")
    (repo / "scripts").mkdir()
    shutil.copy(SCRIPTS / "secret_scan.py", repo / "scripts" / "secret_scan.py")
    shutil.copytree(REPO / ".githooks", repo / ".githooks")
    git("config", "core.hooksPath", ".githooks")
    (repo / "README.md").write_text("hello\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    return repo, git


def test_pre_commit_hook_blocks_env_file(temp_repo):
    repo, git = temp_repo
    (repo / ".env").write_text("AWS_REGION=ap-south-1\n")
    git("add", "-f", ".env")
    result = git("commit", "-m", "oops", check=False)
    assert result.returncode != 0
    assert "blocked-filename" in result.stderr


def test_pre_commit_hook_blocks_aws_key_in_code(temp_repo):
    repo, git = temp_repo
    (repo / "app.py").write_text(f"KEY_ID = '{FAKE_AWS_ID}'\n")
    git("add", "app.py")
    result = git("commit", "-m", "oops", check=False)
    assert result.returncode != 0
    assert "aws-access-key-id" in result.stderr


def test_pre_commit_hook_allows_clean_commit(temp_repo):
    repo, git = temp_repo
    (repo / "app.py").write_text("import os\nREGION = os.environ.get('AWS_REGION')\n")
    git("add", "app.py")
    assert git("commit", "-q", "-m", "clean", check=False).returncode == 0


def test_pre_push_blocks_commit_made_with_no_verify(temp_repo, tmp_path):
    repo, git = temp_repo
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    git("remote", "add", "origin", str(remote))
    git("push", "-q", "origin", "main")
    (repo / "cfg.txt").write_text(f"aws_secret_access_key = {FAKE_AWS_SECRET}\n")
    git("add", "cfg.txt")
    git("commit", "-q", "--no-verify", "-m", "sneaky")
    result = git("push", "origin", "main", check=False)
    assert result.returncode != 0
    assert "aws-secret-access-key" in result.stderr
