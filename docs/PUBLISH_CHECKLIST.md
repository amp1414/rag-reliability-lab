# Public repository publishing checklist

These checks are safeguards, not a guarantee that the repository contains no secrets. Review files before making the initial commit and before each future push.

1. **Keep secrets out of the repository entirely.** Use environment variables or a local `.env`, never literals in code, examples, test fixtures, screenshots, logs, or issue comments. Do not share tokens in chat either.
2. **Verify the root `.gitignore` before `git add`.** It excludes `.env` variants, raw data/results, the local virtual environment, archives, model weights, and cache files. Ignore rules do not remove files already committed in Git history.
3. **Stage an explicit allowlist** (`scripts/*.py`, `tests/*.py`, selected requirements, README, and `.gitignore`) instead of `git add .` for the initial public commit.
4. **Review the complete staged file list** with `git diff --cached --name-only`, then `git diff --cached --stat`; for text contents use `git diff --cached` and review potential credentials, personal identifiers, dataset samples, absolute paths, and license notices.
5. **Run a staged-content secret scanner** if available (e.g. Gitleaks), and inspect GitHub's secret scanning and push-protection settings. Generic scanners and GitHub detection do not catch all secrets.
6. **Verify tests**, then commit and push. Confirm the repo contains only intended files by browsing its GitHub file list after publication.
7. **Never commit raw RAGTruth data, model weights, or local training results unintentionally.** Add small, sanitized reproducibility summaries under `docs/` if needed.
8. **If a credential is ever committed:** revoke/rotate it immediately. Deleting the file in a later commit does not remove it from Git history.

For initial Windows PowerShell setup:

```powershell
# Inside the existing project folder, after installing the new README and .gitignore:
git init -b main
git add .gitignore README.md docs/PUBLISH_CHECKLIST.md
git add scripts/*.py tests/*.py
git add requirements-audit.txt requirements-qlora.txt requirements-semantic.txt
# An old local backup; do not publish it:


git status --short
git diff --cached --name-only
git diff --cached --check
# Optionally inspect all staged content (do not paste any discovered secrets online):
git diff --cached
```

If the staged file list contains anything unexpected, unstage it before committing:

```powershell
git restore --staged -- path/to/unwanted-file
```

Create a **new, empty, public** GitHub repository named `rag-reliability-lab` under your account, without automatically generating a README, gitignore, or license. After checking the staged files:

```powershell
git commit -m "Initial reproducible RAGTruth verifier research pipeline"
git remote add origin https://github.com/amp1414/rag-reliability-lab.git
git push -u origin main
```

If a push is blocked by secret protection, investigate and remove the sensitive value; do not bypass the alert just to proceed.

To verify the completed local experiment has not been changed by the publishing preparation:

```powershell
& ".\.venv\Scripts\python.exe" scripts/freeze_qa_protocol.py verify
& ".\.venv\Scripts\python.exe" -m pytest -q
```
