"""The published numbers and the documents that show them, checked against the CSV files in results/."""
import re
import shutil
from pathlib import Path

import pytest
import update_readme  # tools/ is on the path (pyproject.toml)

from steps import summary

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = ("README.md", "results/README.md", "data/README.md")


def test_summary_follows_from_the_step_results(tmp_path, monkeypatch):
    for folder in (ROOT / "results").glob("step*"):
        shutil.copytree(folder, tmp_path / folder.name)
    monkeypatch.setattr("sys.argv", ["summary", "--dir", str(tmp_path)])
    summary.main()
    for name in ("summary.csv", "summary.md"):
        published = ROOT / "results" / "summary" / name
        assert (tmp_path / "summary" / name).read_text(encoding="utf-8") == published.read_text(encoding="utf-8")


def test_readme_tables_are_the_published_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert set(re.findall(r"<!-- table: ([\w-]+) -->", text)) == set(update_readme.TABLES)
    assert update_readme.fill(text) == text, "run: python tools/update_readme.py"


@pytest.mark.parametrize("name", DOCUMENTS)
def test_links_inside_the_repository_work(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    links = re.findall(r"\]\(([^)\s]+)\)", prose) + re.findall(r'(?:src|srcset|href)="([^"]+)"', prose)
    headings = [re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-")
                for h in re.findall(r"^#+ (.+)$", prose, flags=re.MULTILINE)]
    assert links
    for link in links:
        if link.startswith("#"):
            assert link[1:] in headings, link
        elif not link.startswith(("http://", "https://")):
            assert ((ROOT / name).parent / link.split("#")[0]).exists(), link
