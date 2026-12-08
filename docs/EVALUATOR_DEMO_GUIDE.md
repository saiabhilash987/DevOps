# Evaluator Demo & Setup Guide (3-Role DevOps & MLOps Project)

Use this checklist tonight before tomorrow's evaluation, then follow the 10-minute live demo script with your 3 team members.

---

## Part A: Pre-Demo Setup Checklist (Do This Today)

### 1. Set Up the 3 Team Accounts on GitHub
1. Have all 3 team members create/use their own GitHub accounts (**Developer**, **Tester**, **IT Ops**).
2. Add Tester and IT Ops as **Collaborators** (Write/Admin access) on `https://github.com/saiabhilash987/DL`.
3. Update [`.github/CODEOWNERS`](../.github/CODEOWNERS) replacing `@TESTER_GITHUB_HANDLE` and `@ITOPS_GITHUB_HANDLE` with their real GitHub usernames.

### 2. Enable Branch Protection & Environments on GitHub
1. **Branch Protection (`Settings -> Branches -> Add branch protection rule` for `main`)**:
   - Check **Require a pull request before merging** (`Required approvals: 1`)
   - Check **Require review from Code Owners**
   - Check **Require status checks to pass before merging** -> select `CI - Lint & Unit Tests (Dev + Tester)` and `CI - Ansible IaC Syntax Check (IT Ops)`
2. **GitHub Environments (`Settings -> Environments`)**:
   - Create `staging` environment (no manual gate — auto-deploys & runs Newman + OWASP ZAP).
   - Create `production` environment -> check **Required reviewers** -> add the **IT Ops** member's GitHub username!

### 3. Optional Secrets (If Using SonarCloud or Remote Model Download)
In `Settings -> Secrets and variables -> Actions`:
- `SONAR_TOKEN` & `SONAR_HOST_URL` (e.g., `https://sonarcloud.io` or your SonarQube server). *If omitted, CI safely skips SonarQube upload while `ruff` + `coverage.xml` still run.*
- `MODEL_DOWNLOAD_URL` (optional GitHub Release asset URL for `alzheimer_final_99.keras`). *If omitted, CI automatically builds a tiny smoke `.keras` model so Staging Newman + ZAP still run green.*

### 4. Start Docker Desktop & Pre-Build Local Images Tonight
On Windows, start **Docker Desktop**, then run once tonight so all images are cached offline for tomorrow:
```powershell
docker compose -f infra/docker-compose.yml build
docker compose -f infra/docker-compose.yml up -d
```
Verify all 3 containers (`alzheimer-staging`, `alzheimer-prod`, `alzheimer-nginx`) are healthy:
```powershell
docker compose -f infra/docker-compose.yml ps
```

---

## Part B: 10-Minute Live Evaluator Presentation Script

### Minute 0–1: Overview & Role Separation
- Open [`README.md`](../README.md) and [`.github/CODEOWNERS`](../.github/CODEOWNERS) + GitHub **Branch Protection** & **Environments** settings.
- Explain why adding **FastAPI (`src/alzheimer_ml/api.py`)** alongside **Streamlit (`code/app.py`)** enables API contract testing (Postman/Newman), DAST security scanning (OWASP ZAP), and Nginx reverse-proxying.

### Minute 1–4: Member 1 — Developer Demo
1. Open VS Code showing **SonarLint** extension recommendation and [`configs/params.yaml`](../configs/params.yaml).
2. Show the structured Git branching flow (`main`, `dev`, `feature/*`): switch to a feature branch (`git checkout -b feature/demo-tweak dev`), make a small visible change, push, and open a **Pull Request into `dev`**.
3. Show **Feature Toggles** (`FEATURE_CLINICAL_RISK_BANNER` in `code/app.py` and `/model/info`).

### Minute 4–7: Member 2 — Tester Demo
1. Show GitHub Actions running `CI - Lint & Unit Tests (Dev + Tester)` (`ruff` + `pytest` + `coverage.xml`) on the PR targeting `dev`.
2. Show Postman collection [`tests/postman/alzheimer_api.postman_collection.json`](../tests/postman/alzheimer_api.postman_collection.json) and run **Newman** live against Staging (`http://127.0.0.1:8081`):
   ```powershell
   npx newman run tests\postman\alzheimer_api.postman_collection.json -e tests\postman\staging.postman_environment.json -r cli
   ```
3. Show the **MLOps Quality Gate** (`python tests/validate_model.py`) and **OWASP ZAP** security scan report (`zap_report.html` / CI artifact).
4. **Approve the Pull Request** (`feature/* -> dev`) on GitHub as Tester, then open/approve the release PR (`dev -> main`)!

### Minute 7–10: Member 3 — IT Ops Demo
1. Merge the approved `dev -> main` PR -> show the CD pipeline triggering `build-and-push-docker` (GHCR) and `staging-verify` (Staging Newman + OWASP ZAP).
2. Show the pipeline **paused at `deploy-production`** waiting for IT Ops manual approval -> click **Review deployments -> Approve and deploy** as IT Ops!
3. Show [`infra/ansible/playbook.yml`](../infra/ansible/playbook.yml), the `nginx` + `alzheimer_app` roles, and **Ansible Vault** secret protection (`infra/ansible/group_vars/staging/vault.yml`).
4. Open the live Production Streamlit UI (`http://127.0.0.1:8502` or via Nginx `http://127.0.0.1:8080`), upload an MRI image or click one of the **Quick Sample Scans**, show the prediction confidence & latency pills, and inspect `http://127.0.0.1:8082/metrics` for live telemetry!
