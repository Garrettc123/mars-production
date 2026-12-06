"""Load the exact configured Vercel module rather than an incidental root app."""
import importlib
from pathlib import Path
import tomllib

from fastapi.testclient import TestClient


def test_vercel_entrypoint_uses_intended_application():
    config = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    entrypoint = config["tool"]["vercel"]["entrypoint"]
    assert entrypoint == "mars_api:app"
    module, name = entrypoint.split(":")
    app = getattr(importlib.import_module(module), name)
    response = TestClient(app).get("/health")
    assert response.status_code == 200
