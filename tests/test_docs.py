"""The README and model card quote only numbers from the generated results tables or the log.

The tables in ``results/*.md`` are generated from ``results/results_log.csv``, so a figure
that appears in the docs but in no table was typed by hand or has gone stale.
"""

import re
from pathlib import Path

import pytest

from andon.evaluate import PUBLISHED_BASELINE

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "docs" / "model_card.md"]
TABLES = sorted((ROOT / "results").glob("*.md"))

NUMBER = re.compile(r"(?<![\d.])\d+\.\d{2,3}(?![\d.])")  # two or three decimals: a reported figure
PAIR = re.compile(r"(\d+\.\d{2}) (?:±|\+/-) (\d+\.\d{2})")
LINK = re.compile(r"\]\(([^)#]+)(?:#[^)]*)?\)")
VERSION = re.compile(r"Python \d+\.\d+")  # not a result


def doc_text(doc: Path) -> str:
    return VERSION.sub("", doc.read_text(encoding="utf-8"))


def published_figures() -> set[str]:
    """The published DCASE baseline (development set), per type and mean, in %."""
    aucs = [auc for auc, _ in PUBLISHED_BASELINE.values()]
    figures = {f"{100 * a:.2f}" for a in aucs}
    figures.add(f"{100 * sum(aucs) / len(aucs):.2f}")
    return figures


def table_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in TABLES)


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_every_figure_is_in_a_results_table(doc):
    tables = table_text()
    # A figure may also come straight from a logged row's notes (e.g. the int8 clipped share).
    log = (ROOT / "results" / "results_log.csv").read_text(encoding="utf-8")
    allowed = set(NUMBER.findall(tables)) | set(NUMBER.findall(log)) | published_figures()
    unknown = sorted(set(NUMBER.findall(doc_text(doc))) - allowed)
    assert not unknown, (
        f"{doc.name} quotes figures that no results table or log row holds: {unknown}"
    )


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_every_mean_and_spread_pair_is_in_a_results_table(doc):
    """A mean must be quoted with its own spread, not one from another config or type."""
    pairs = set(PAIR.findall(table_text()))
    unknown = sorted(set(PAIR.findall(doc_text(doc))) - pairs)
    assert not unknown, f"{doc.name} pairs a mean with the wrong spread: {unknown}"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_relative_links_point_at_files_in_the_repo(doc):
    links = [t for t in LINK.findall(doc.read_text(encoding="utf-8")) if "://" not in t]
    assert links
    missing = [t for t in links if not (doc.parent / t).exists()]
    assert not missing, f"{doc.name} links to missing files: {missing}"


def test_readme_gives_the_two_reproduce_commands():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "uv sync\nuv run python -m andon.reproduce\n" in text


def test_the_checks_catch_a_made_up_figure():
    tables = table_text()
    assert "92.13 +/- 0.16" in tables  # the headline is in a table...
    allowed = set(NUMBER.findall(tables)) | published_figures()
    assert "92.14" not in allowed  # ...and a one-digit slip is not
    assert ("92.13", "0.17") not in set(PAIR.findall(tables))


# The generated tables, each with the configs and splits its header names.
EVAL_TABLES = {
    "phase2_comparison.md": (
        "evaluate",
        [
            "phase1_baseline",
            "phase2_mahalanobis_type",
            "phase2_gmm_type",
            "phase2_iforest_type",
            "phase2_mahalanobis_id",
            "phase2_gmm_id",
            "phase2_iforest_id",
        ],
        ["dev_test"],
    ),
    "phase3_comparison.md": (
        "evaluate",
        [
            "phase1_baseline",
            "phase3_baseline_eval",
            "phase2_gmm_id",
            "phase3_idcnn",
            "phase3_idcnn_mixup",
            "phase3_idcnn_mixup_mask",
        ],
        ["dev_test", "eval"],
    ),
    "phase4_mcu.md": (
        "quantize",
        ["phase4_idcnn_int8", "phase4_baseline_int8", "phase4_gmm_id_int8"],
        ["dev_test", "eval"],
    ),
    "phase5_simulator.md": (
        "simulate",
        ["phase5_andon", "phase5_andon_log", "phase5_andon_1clip"],
        ["dev_test", "eval"],
    ),
    "h3_dev.md": ("h3", ["h3_level", "h3_gmm", "h3_gmm_centred", "h3_idcnn_mixup"], ["dev_test"]),
    "h3_eval.md": ("h3", ["h3_level", "h3_gmm", "h3_gmm_centred", "h3_idcnn_mixup"], ["eval"]),
    "level_check_fans.md": ("h3", ["h3_level", "h3_gmm", "h3_gmm_levelmatched"], ["dev_test"]),
    "h7_unseen.md": ("unseen", ["h7_unseen", "h7_unseen_levelmatched"], ["eval"]),
    "level_check_dcase.md": (
        "evaluate",
        ["phase2_level_id", "phase1_baseline", "phase2_gmm_id", "phase3_idcnn_mixup"],
        ["dev_test"],
    ),
}


@pytest.mark.parametrize("name", sorted(EVAL_TABLES))
def test_results_tables_are_what_the_log_generates(name):
    """A table edited by hand, or not regenerated after new rows, fails here."""
    from andon import evaluate, h3, quantize, simulate, unseen

    tool, configs, splits = EVAL_TABLES[name]
    log = ROOT / "results" / "results_log.csv"
    if tool == "evaluate":
        text = evaluate.comparison_tables(configs, splits, log=log) + "\n"
    elif tool == "h3":
        text = h3.tables(configs, splits[0], log=log) + "\n"
    elif tool == "unseen":
        text = unseen.table(configs, log=log) + "\n"
    elif tool == "quantize":
        text = quantize.summary(configs, splits, log=log) + "\n"
    else:
        text = "\n\n".join(simulate.summaries(configs, splits, log=log)) + "\n"
    committed = (ROOT / "results" / name).read_text(encoding="utf-8")
    assert committed.endswith(text), f"results/{name} is stale; regenerate it from the log"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_no_mangled_plus_minus(doc):
    """A ± saved in the wrong encoding reads "92.13 ? 0.16": the pair check can't see it, so a
    wrong spread behind it would pass unnoticed."""
    mangled = re.findall(r"\d \? \d", doc_text(doc))
    assert not mangled, f"{doc.name} has a mangled ± (shown as ?): {mangled}"
