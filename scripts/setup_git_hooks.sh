#!/bin/sh
# Run once after cloning (works in Git Bash on Windows, macOS and Linux).
set -e
cd "$(git rev-parse --show-toplevel)"
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit .githooks/pre-push 2>/dev/null || true
echo "Secret-scanning hooks enabled for this clone (core.hooksPath=.githooks)."
python3 scripts/secret_scan.py --all 2>/dev/null || python scripts/secret_scan.py --all
