"""Parts of the retraining pipeline that need no data: the Docker-missing case of the latency check."""
import subprocess
from pathlib import Path

import m4_pipeline as pipeline


def test_latency_check_reports_unavailable_when_docker_cannot_be_used(monkeypatch, tmp_path):
    def no_docker(*args, **kwargs):
        raise FileNotFoundError("docker")
    monkeypatch.setattr(subprocess, "run", no_docker)
    result = pipeline.container_latency(Path(tmp_path), "pm25-service")
    assert "unavailable" in result and "error" not in result
