"""Configurable template CLI adapters for Codex CLI and generic CLIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from zerotoken.cli_adapters.base import SubprocessCLIAdapter, to_strict_json_schema


class GenericCLIAdapter(SubprocessCLIAdapter):
    """Template-based subprocess CLI adapter supporting `{schema_file}` and `{output_file}`."""

    def _prepare_invocation(
        self,
        response_model: type[BaseModel],
        io_dir: Path,
    ) -> tuple[list[str], Path | None]:
        schema_path = io_dir / "schema.json"
        output_path = io_dir / "last_message.txt"

        uses_schema = any("{schema_file}" in arg for arg in self.command[1:])
        uses_output = any("{output_file}" in arg for arg in self.command[1:])

        if uses_schema:
            strict_schema = to_strict_json_schema(response_model.model_json_schema())
            schema_path.write_text(json.dumps(strict_schema, indent=2), encoding="utf-8")

        args = [
            arg.replace("{schema_file}", str(schema_path)).replace(
                "{output_file}", str(output_path)
            )
            for arg in self.command[1:]
        ]
        return args, (output_path if uses_output else None)

    def _extract_text_and_tokens(
        self,
        stdout_text: str,
        stderr_text: str,
        output_file: Path | None,
        stdin_payload: str,
        response_model: type[BaseModel],
    ) -> tuple[str, int, int, Literal["cli_reported", "input_only_estimate"]]:
        _ = stderr_text, response_model
        est_in = max(1, len(stdin_payload) // 4)

        raw_text = stdout_text
        if output_file is not None and output_file.is_file():
            file_content = output_file.read_text(encoding="utf-8", errors="replace").strip()
            if file_content:
                raw_text = file_content

        stripped = raw_text.strip()
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                for wrapper_key in ("result", "response"):
                    inner = loaded.get(wrapper_key)
                    if isinstance(inner, str) and len(loaded) <= 6:
                        raw_text = inner
                        break
        except ValueError:
            pass

        return raw_text, est_in, 0, "input_only_estimate"


class CodexCLIAdapter(GenericCLIAdapter):
    """Adapter for OpenAI Codex CLI (`codex exec - -s read-only --output-schema ... -o ...`)."""
