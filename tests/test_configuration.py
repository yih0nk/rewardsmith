"""Every environment variable the code reads is documented in docs/configuration.md."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"""["'](REWARDSMITH_[A-Z0-9_]+|ANTHROPIC_API_KEY|MUJOCO_GL)["']""")


def _read_by_code() -> set[str]:
    found = {m for path in (ROOT / "rewardsmith").rglob("*.py") for m in NAME.findall(path.read_text())}
    return found | {"ANTHROPIC_API_KEY"}  # the anthropic client reads it itself


def test_every_variable_the_code_reads_is_documented():
    documented = set(re.findall(r"^\| `([A-Z0-9_]+)` \|", (ROOT / "docs" / "configuration.md").read_text(), re.M))
    assert _read_by_code() - documented == set()


def test_the_docs_list_no_variable_the_code_has_dropped():
    documented = set(re.findall(r"^\| `([A-Z0-9_]+)` \|", (ROOT / "docs" / "configuration.md").read_text(), re.M))
    assert documented - _read_by_code() == set()


def test_the_example_env_only_sets_real_variables():
    example = set(re.findall(r"^([A-Z0-9_]+)=", (ROOT / ".env.example").read_text(), re.M))
    assert example - _read_by_code() == set()
