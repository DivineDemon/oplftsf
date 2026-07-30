"""
Unit tests for Typer CLI commands.
"""

from pathlib import Path
from typer.testing import CliRunner
from oplftsf.cli.main import app

runner = CliRunner()


def test_cli_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "On-Prem LLM Fine-Tuning & Serving Framework CLI" in result.output


def test_cli_adapters_list():
    result = runner.invoke(app, ["adapters", "list"])
    assert result.exit_code == 0
    assert "Registered LoRA Adapters" in result.output


def test_cli_eval_run():
    result = runner.invoke(app, ["eval", "run", "--dataset", "data/sample_extraction_data.jsonl"])
    assert result.exit_code == 0
    assert "Evaluation Metrics Report" in result.output
