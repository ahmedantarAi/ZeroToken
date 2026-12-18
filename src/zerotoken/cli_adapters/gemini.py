"""Gemini CLI headless read-only adapter (`gemini -o json --approval-mode plan`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from zerotoken.cli_adapters.base import CLIInvocationError, SubprocessCLIAdapter
from zerotoken.local.ollama_client import extract_outermost_json_object


def _extract_gemini_stats_tokens(envelope: dict[str, Any]) -> tuple[int, int] | None:
    stats = envelope.get("stats")
    if not isinstance(stats, dict):
        return None
    models = stats.get("models")
    if not isinstance(models, dict):
        return None

    in_total = 0
    out_total = 0
    found = False
    for model_entry in models.values():
        if not isinstance(model_entry, dict):
            continue
        tokens = model_entry.get("tokens")
        if not isinstance(tokens, dict):
            continue
        prompt_tok = tokens.get("prompt") or tokens.get("input") or 0
        out_tok = tokens.get("candidates") or tokens.get("output") or 0
        if isinstance(prompt_tok, int) and not isinstance(prompt_tok, bool):
            in_total += max(0, prompt_tok)
            found = True
        if isinstance(out_tok, int) and not isinstance(out_tok, bool):
            out_total += max(0, out_tok)
            found = True

    return (in_total, out_total) if found else None


class GeminiCLIAdapter(SubprocessCLIAdapter):
    """Adapter for Gemini CLI (`gemini -p ... -o json --approval-mode plan`)."""

    def _extract_text_and_tokens(
        self,
        stdout_text: str,
        stderr_text: str,
        output_file: Path | None,
        stdin_payload: str,
        response_model: type[BaseModel],
    ) -> tuple[str, int, int, Literal["cli_reported", "input_only_estimate"]]:
        _ = stderr_text, output_file, response_model
        est_in = max(1, len(stdin_payload) // 4)

        candidate_json = stdout_text.strip()
        envelope: dict[str, Any] | None = None
        try:
            loaded = json.loads(candidate_json)
            if isinstance(loaded, dict):
                envelope = loaded
        except ValueError:
            extracted = extract_outermost_json_object(candidate_json)
            if extracted is not None:
                try:
                    loaded = json.loads(extracted)
                    if isinstance(loaded, dict):
                        envelope = loaded
                except ValueError:
                    envelope = None

        if envelope is not None:
            err = envelope.get("error")
            if err:
                raise CLIInvocationError(
                    f"Gemini CLI error envelope: {err}",
                    cli_name=self.name,
                )

            reported_tokens = _extract_gemini_stats_tokens(envelope)
            resp = envelope.get("response")
            if isinstance(resp, str):
                if reported_tokens is not None:
                    return resp, reported_tokens[0], reported_tokens[1], "cli_reported"
                return resp, est_in, 0, "input_only_estimate"

            if reported_tokens is not None:
                return candidate_json, reported_tokens[0], reported_tokens[1], "cli_reported"

        return stdout_text, est_in, 0, "input_only_estimate"
