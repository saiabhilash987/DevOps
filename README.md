# Alzheimer MRI Classification — DevOps & MLOps Extension

TensorFlow (`EfficientNetB0`) deep-learning project for 4-class Alzheimer MRI classification (`MildDemented`, `ModerateDemented`, `NonDemented`, `VeryMildDemented`), extended into an end-to-end **DevOps & MLOps CI/CD platform** with a 3-role engineering workflow (**Developer**, **Tester**, **IT Ops**).

## Submission Links

* **GitHub Repository**: https://github.com/saiabhilash987/DevOps
* **Live Application (Streamlit Cloud)**: https://alzheimer-mri-studio.streamlit.app/

## 3-Member Team & Role Ownership

| Role | Responsibilities | Owned Paths (`.github/CODEOWNERS`) | Key Tools |
| :--- | :--- | :--- | :--- |
| **Developer** | Preprocessing, training pipeline, FastAPI inference API, Streamlit UI, feature toggles | `src/`, `code/`, `configs/`, `requirements*.txt` | Git, Python, TensorFlow, FastAPI, Streamlit, SonarLint |
| **Tester** | Unit/API tests, coverage, static code quality gates, API/perf testing, DAST security, ML accuracy gate | `tests/`, `sonar-project.properties` | `pytest`, `ruff`, SonarQube, Postman + Newman, OWASP ZAP |
| **IT Ops** | CI/CD pipelines, Docker containers, Nginx proxy, IaC config management, Vault secrets, Staging -> Prod approval | `.github/`, `infra/`, `pyproject.toml` | GitHub Actions, Docker Compose, GHCR, Nginx, Ansible + Vault |

## Architecture & Pipeline Flow

1. **Developer** develops on `feature/*` branches with **SonarLint** in VS Code, opens a Pull Request into `dev` (where CI checks & Tester review run), and then promotes `dev` -> `main` via Pull Request.
2. **CI (`ci-test-and-lint` + `ansible-iac-check`)** automatically runs `ruff`, `pytest --cov` (generating `coverage.xml`), **ML Model Validation Gate** (`tests/validate_model.py --smoke`), **SonarQube** scan (when `SONAR_TOKEN` is set), and `ansible-playbook --syntax-check` on every PR into `dev` or `main`.
3. **Tester** reviews code + test reports and approves the PR.
4. **CD Staging (`build-and-push-docker` + `staging-verify`)** builds the immutable **Docker** image, pushes to **GHCR**, deploys to **Staging**, runs **Newman** (Postman collection) and **OWASP ZAP** security scans, and uploads QA/security artifacts.
5. **CD Live & Production (`deploy-live-server` + `deploy-production`)** automatically deploys `main` to **Streamlit Community Cloud** (`https://alzheimer-mri-studio.streamlit.app/`) and verifies the live endpoint, while `deploy-production` enforces **IT Ops** approval on the `production` environment.

## Quick Start (Local Development)

### 1. Run FastAPI Inference Service + Streamlit UI locally

```powershell
# Terminal 1: FastAPI REST API (port 8000)
$env:PYTHONPATH = "src"
.\code\venv\Scripts\python.exe -m uvicorn alzheimer_ml.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Studio UI (port 8501)
.\code\venv\Scripts\python.exe -m streamlit run code\app.py
```

### 2. Run Automated Tests & Quality Gate

```powershell
# Static lint + pytest unit & API tests + coverage XML
.\code\venv\Scripts\python.exe -m ruff check src code tests
.\code\venv\Scripts\python.exe -m pytest --cov --cov-report=xml --cov-report=term-missing

# Evaluate real model on dataset/val/ and enforce accuracy gate
$env:PYTHONPATH = "src"
.\code\venv\Scripts\python.exe -m alzheimer_ml.evaluate
.\code\venv\Scripts\python.exe tests\validate_model.py
```

### 3. Run Full Staging + Production + Nginx Stack (Docker Compose)

```powershell
docker compose -f infra/docker-compose.yml up -d --build
```

- **Staging API**: `http://127.0.0.1:8081/health` | **Staging UI**: `http://127.0.0.1:8501`
- **Production API**: `http://127.0.0.1:8082/health` | **Production UI**: `http://127.0.0.1:8502`
- **Nginx Reverse Proxy**: `http://127.0.0.1:8080` (routes `/` -> Prod UI, `/api/` -> Prod API, `/staging-api/` -> Staging API)
- **Optional Local SonarQube**: `docker compose -f infra/docker-compose.yml --profile sonar up -d sonarqube` (`http://127.0.0.1:9000`)

### 4. Run Newman (Postman) & OWASP ZAP Against Staging

```powershell
.\infra\scripts\run_local_demo_checks.ps1 -Environment staging -RunZap
```

### 5. Ansible + Ansible Vault Usage (Linux / WSL)

```bash
# Encrypt sensitive variables
ansible-vault encrypt infra/ansible/group_vars/staging/vault.yml

# Dry-run check against Staging inventory
ansible-playbook --check -i infra/ansible/inventory/hosts.ini infra/ansible/playbook.yml --tags staging --ask-vault-pass
```

## Evaluator Presentation Guide

See [`docs/EVALUATOR_DEMO_GUIDE.md`](docs/EVALUATOR_DEMO_GUIDE.md) for the complete 10-minute 3-member demo script and pre-demo GitHub setup checklist.
