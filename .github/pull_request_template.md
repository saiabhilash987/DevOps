## Summary
<!-- Describe what changed and why -->

## DevOps Role Checklist
- **Developer**:
  - [ ] Code checked locally with SonarLint / `ruff`
  - [ ] Feature toggles / configs updated in `configs/params.yaml` if needed
- **Tester**:
  - [ ] `pytest` unit & API integration tests pass
  - [ ] Postman / Newman assertions updated for API changes
  - [ ] Model quality gate (`val_accuracy >= 0.90`) verified if model changed
- **IT Ops**:
  - [ ] Docker build & healthcheck verified
  - [ ] Ansible / environment config reviewed before Production promotion
