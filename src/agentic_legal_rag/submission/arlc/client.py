"""Client for submitting to the competition evaluation API."""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


@dataclass(frozen=True)
class ApiConfig:
    api_key: str
    base_url: str


class EvaluationClient:
    """Thin client for the competition API: submit and check status."""

    def __init__(self, api_key: str, base_url: str) -> None:
        self._config = ApiConfig(api_key=api_key, base_url=base_url.rstrip("/"))
        self._session = requests.Session()
        self._session.headers.update({"X-API-Key": self._config.api_key})

    @classmethod
    def from_env(
        cls,
        *,
        api_key_env: str = "EVAL_API_KEY",
        base_url_env: str = "EVAL_BASE_URL",
        default_base_url: str = "https://platform.agentic-challenge.ai/api/v1",
    ) -> "EvaluationClient":
        api_key = os.getenv(api_key_env, "").strip()
        base_url = os.getenv(base_url_env, default_base_url).strip()
        if not api_key:
            raise ValueError(f"API key not set in {api_key_env}")
        return cls(api_key=api_key, base_url=base_url)

    def submit_submission(
        self,
        submission_path: str | Path,
        code_archive_path: str | Path,
    ) -> dict[str, Any]:
        path = Path(submission_path)
        archive_path = Path(code_archive_path)
        if not path.exists():
            raise FileNotFoundError(f"Submission not found: {path}")
        if not archive_path.exists():
            raise FileNotFoundError(f"Code archive not found: {archive_path}")
        with path.open("rb") as f, archive_path.open("rb") as af:
            response = self._session.post(
                f"{self._config.base_url}/submissions",
                files={
                    "file": (path.name, f, "application/json"),
                    "code_archive": (archive_path.name, af, "application/zip"),
                },
                timeout=120,
            )
        response.raise_for_status()
        return response.json()

    def get_submission_status(self, submission_uuid: str) -> dict[str, Any]:
        response = self._session.get(
            f"{self._config.base_url}/submissions/{submission_uuid}/status",
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
