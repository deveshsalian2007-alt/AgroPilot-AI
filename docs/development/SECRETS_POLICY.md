# Secrets Policy — AgroPilot AI

No AWS access keys, `.env` files, API tokens, private keys or credential files may ever be committed to this repository. The repo is public, and bots scrape GitHub for AWS keys within minutes of a push.

## Four layers of protection

| Layer | What it does | Where |
|---|---|---|
| 1. `.gitignore` | Stops `git add .` from picking up `.env`, `*.pem`, `*.key`, `credentials*`, AWS console key CSVs, `.aws/`, Terraform state, raster outputs | `.gitignore` |
| 2. Pre-commit hook | Scans staged files; blocks the commit if it finds a forbidden file name or a credential pattern (AWS key ID/secret/session token, GitHub/Google/OpenAI/Anthropic/HF/Slack/Stripe/Telegram tokens, private-key blocks, passwords in URLs, `*_SECRET=`/`*_TOKEN=` lines) | `.githooks/pre-commit` → `scripts/secret_scan.py --staged` |
| 3. Pre-push hook | Rescans every commit about to be pushed, catching commits made with `--no-verify` | `.githooks/pre-push` → `scripts/secret_scan.py --push` |
| 4. CI + GitHub | Workflow runs the scanner on all files and full history, plus Gitleaks, on every push and PR. GitHub push protection (repo owner setting) rejects known key formats server-side | `.github/workflows/secret-scan.yml`, repo Settings |

## One-time setup (every member, every clone)

```bash
sh scripts/setup_git_hooks.sh        # Git Bash on Windows, macOS or Linux
```

That runs `git config core.hooksPath .githooks` and scans the current tree. Hooks need Python 3 on PATH.

**Repo owner only:** Settings → Advanced Security (or "Code security") → enable **Secret Protection** and **Push protection**. Both are free for public repositories.

## Where credentials go instead

| Context | Use |
|---|---|
| Your laptop | `aws configure sso` (or `aws configure`). Keys live in `~/.aws/`, outside the repo. Select with `AWS_PROFILE` in your local `.env`. |
| Lambda / EC2 / ECS | An IAM execution role with least-privilege policies. Code calls `boto3.client(...)` with no keys. |
| GitHub Actions deploys | OIDC role assumption (`aws-actions/configure-aws-credentials` with `role-to-assume`) or repository secrets. |
| Other API keys (Bedrock, messaging) | Local `.env` (git-ignored) or AWS Secrets Manager / SSM Parameter Store in deployment. |

`.env.example` documents variable **names** with placeholder values only.

The geospatial engine (`geospatial-snehendu/`) needs **no credentials at all**. Sentinel-2 is read from the public AWS Open Data bucket, and Sentinel-1 RTC from Microsoft Planetary Computer, which issues anonymous read tokens at run time that are never written to disk or git.

## If a key leaks

1. **Deactivate/rotate it immediately** in the provider console (IAM → Users → Security credentials → Deactivate, then delete). Deleting the commit is not enough: the key is already public.
2. Check CloudTrail and Billing for unexpected activity, and tell the team.
3. Remove the file from the repo, add it to `.gitignore`, then commit.
4. If needed, purge history with `git filter-repo`. This rewrites shared history, so coordinate with the whole team first.

## Running the scanner manually

```bash
python scripts/secret_scan.py --all       # current files
python scripts/secret_scan.py --history   # every commit on every branch
python -m pytest scripts/test_secret_scan.py -q
```

False positive: add the comment `secret-scan: allow` on that line, or use an obvious placeholder (`your-key-here`). Never use that comment to commit a real secret.
