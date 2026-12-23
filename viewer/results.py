"""The study's result files. A local run in outputs/ is shown first, else the published run in results/."""
import csv

from mrisim.config import ROOT

SOURCES = {"outputs": ROOT / "outputs", "results": ROOT / "results"}
STEPS = ("step1_reconstruction", "step2_b0", "step3_gradients", "step4_motion")


def load():
    """Everything the result pages show: measurements, figures and log of each step, and the summary."""
    return {"steps": {step: load_step(step) for step in STEPS}, "summary": load_summary()}


def load_step(step):
    table = f"{step[:5]}_results.csv"                                    # step2_b0 -> step2_results.csv
    source = find(f"{step}/{table}")
    if source is None:
        return {"source": None, "rows": [], "images": [], "log": ""}
    folder = SOURCES[source]
    log = read_text(folder / "logs" / f"{step}.log")
    return {"source": label(source, log), "rows": read_csv(folder / step / table), "log": log,
            "images": [{"name": f.name, "url": f"/files/{source}/{step}/{f.name}"}
                       for f in sorted((folder / step).glob("*.png"))]}


def load_summary():
    source = find("summary/summary.csv")
    if source is None:
        return {"source": None, "rows": [], "log": ""}
    folder = SOURCES[source] / "summary"
    return {"source": label(source, ""), "rows": read_csv(folder / "summary.csv"),
            "log": read_text(folder / "summary.md")}


def find(relative_path):
    """The source that has this file, or None."""
    return next((name for name, folder in SOURCES.items() if (folder / relative_path).is_file()), None)


def label(source, log):
    if source == "results":
        return "A100 run"
    return "Local quick test" if "QUICK" in log[:200] else "Local run"


def sequences():
    """The .seq files at hand: {file name: path}."""
    return {f.name: f for folder in reversed(SOURCES.values()) for f in sorted((folder / "seq").glob("*.seq"))}


def read_text(path):
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [{key: number(value) for key, value in row.items()} for row in csv.DictReader(f)]


def number(text):
    """CSV text -> int, float, None (empty) or the text itself."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text or None
