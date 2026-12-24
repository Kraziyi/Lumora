"""The CI jobs agree with each other and with pyproject.toml."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
FLOWS = ROOT / ".github" / "workflows"
# torch and backends for one platform, which have jobs of their own
NOT_IN_CI = {"ml", "mlx", "masks-cuda", "masks-dml", "all"}


def _ci_extras() -> set[str]:
    line = re.search(r"^\s*EXTRAS: (.*)$", (FLOWS / "ci.yml").read_text("utf-8"), re.M)[1]
    return set(re.findall(r"--extra ([\w-]+)", line))


def test_ci_installs_every_extra():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    assert _ci_extras() == set(extras["project"]["optional-dependencies"]) - NOT_IN_CI


def test_the_daily_job_installs_what_ci_installs():
    """Skips are failures there too, so a missing extra fails every day (#227)."""
    text = (FLOWS / "latest-deps.yml").read_text("utf-8")
    assert set(re.search(r'-e "\.\[([^\]]+)\]"', text)[1].split(",")) == _ci_extras()
