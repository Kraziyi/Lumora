"""Drive Siril headless with a generated .ssf script. Phase 2 for heavy astro stacks."""

from __future__ import annotations

from pathlib import Path

from lumora.engines.base import TOOLS

STACK_SCRIPT = """requires 1.2.0
cd {workdir}
convert light -out=process
cd process
register light
stack r_light rej 3 3 -norm=addscale -output_norm -out=../stacked
close
"""


def stack_lights(workdir: Path) -> Path:
    script = Path(workdir) / "lumora_stack.ssf"
    script.write_text(STACK_SCRIPT.format(workdir=Path(workdir).resolve()))
    TOOLS["siril"].run("-s", str(script))
    return Path(workdir) / "stacked.fit"
