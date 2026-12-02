"""Optional HTTP compatibility client for the trusted MiniLab pilot authority."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from carbonforge_minilab_host.pilot_schema import (
    PilotExperimentReceipt,
    PilotExperimentRequest,
)
from carbonforge_minilab_host.public_schema import PILOT_API_SCHEMA_VERSION, canonical_json


class PilotClientError(RuntimeError):
    def __init__(self, code: str, message: str, status: int | None = None):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class PilotClient:
    base_url: str
    episode_handle: str
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("pilot service URL must use http or https")
        if not self.episode_handle:
            raise ValueError("episode_handle must be nonempty")

    def _request(
        self,
        path: str,
        *,
        method: str = "GET",
        payload: object | None = None,
    ) -> object:
        url = self.base_url.rstrip("/") + path
        data = None if payload is None else canonical_json(payload).encode("utf-8")
        request = Request(
            url,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
                return json.loads(response.read())
        except HTTPError as error:
            try:
                body = json.loads(error.read())
                detail = body["error"]
                code = str(detail["code"])
                message = str(detail["message"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                code = "http_error"
                message = f"pilot service returned HTTP {error.code}"
            raise PilotClientError(code, message, error.code) from None
        except URLError as error:
            raise PilotClientError("connection_error", str(error.reason)) from None

    def status(self) -> dict[str, Any]:
        query = urlencode({"episode_handle": self.episode_handle})
        raw = self._request(f"/v1/status?{query}")
        if (
            not isinstance(raw, dict)
            or raw.get("schema_version") != PILOT_API_SCHEMA_VERSION
        ):
            raise PilotClientError("invalid_response", "pilot status response is invalid")
        return raw

    def run(self, request: PilotExperimentRequest) -> PilotExperimentReceipt:
        raw = self._request(
            "/v1/experiments",
            method="POST",
            payload={"episode_handle": self.episode_handle, "request": request.to_dict()},
        )
        try:
            return PilotExperimentReceipt.from_dict(raw)
        except ValueError as error:
            raise PilotClientError("invalid_response", str(error)) from None

    def transcript(self) -> tuple[PilotExperimentReceipt, ...]:
        query = urlencode({"episode_handle": self.episode_handle})
        raw = self._request(f"/v1/transcript?{query}")
        if not isinstance(raw, dict) or set(raw) != {"schema_version", "experiments"}:
            raise PilotClientError(
                "invalid_response", "pilot transcript response is invalid"
            )
        if raw["schema_version"] != PILOT_API_SCHEMA_VERSION or not isinstance(
            raw["experiments"], list
        ):
            raise PilotClientError(
                "invalid_response", "pilot transcript response is invalid"
            )
        try:
            return tuple(
                PilotExperimentReceipt.from_dict(item) for item in raw["experiments"]
            )
        except ValueError as error:
            raise PilotClientError("invalid_response", str(error)) from None
