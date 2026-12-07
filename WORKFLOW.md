# Workflow

## Start

Run the local setup from `docchat`. The quick start covers virtual environment setup, dependencies, and launching the workspace with `python app.py`. [Quick start](README.md#quick-start)

## Verify

Use the checks listed in [QUALITY.md](QUALITY.md). CI triggers for pull requests and pushes to `main` or branches matching `phase-*`. [CI triggers](.github/workflows/ci.yml)

## Finish

The README documents local, Render, and Docker startup. The Render blueprint uses `/api/state` as its health check. [Deployment guide](README.md#deployment) · [Render blueprint](docchat/render.yaml)
