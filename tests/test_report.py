import json
import re
from pathlib import Path

import pytest

from gfb.report import TABLES


def test_readme_has_one_block_per_generated_table():
    readme = Path("README.md").read_text()
    for name in TABLES:
        assert readme.count(f"<!-- {name}:start -->") == 1
        assert readme.count(f"<!-- {name}:end -->") == 1


def test_every_number_in_the_findings_comes_from_metrics_json():
    path = Path("reports/metrics.json")
    if not path.exists():
        pytest.skip("no Elliptic run in reports/ yet")
    metrics = json.loads(path.read_text())
    tables = " ".join(build(metrics) for build in TABLES.values())
    readme = Path("README.md").read_text()
    findings = readme.split("## What I learned")[1].split("\n## ")[0]
    numbers = re.findall(r"\b0\.\d{3}\b", findings)
    assert numbers
    assert not [n for n in numbers if n not in tables]
