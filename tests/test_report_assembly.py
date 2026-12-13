"""The two reports: the record on the cover, the pizza, which pages each report holds, and
that the PDFs are written."""

import matplotlib.pyplot as plt
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import context, front, opposition, profile

pytestmark = pytest.mark.skipif(not (GOLD_DIR / "team_match.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module")
def england():
    return context.build("England")


def test_results_count_a_shootout_win_and_show_its_score(england):
    table = front.results(england)
    assert len(table) == 7
    quarter = table[table["opponent"] == "Switzerland"].iloc[0]
    assert (quarter["score"], quarter["result"]) == ("1–1 (5–3 pens)", "W")
    assert front.record_line(table) == "W4 D2 L1"  # lost the final 1-2


def test_pizza_percentiles_are_oriented_so_more_is_better(england):
    pct = front.quality_percentiles(england)
    assert list(pct.index) == list(front.PIZZA)
    assert pct.between(0, 100).all()
    spain = context.build("Spain", england.tables)
    assert front.quality_percentiles(spain)["ppda"] >= 90  # 2nd lowest PPDA: a top press


def test_each_report_holds_its_pages_and_both_carry_the_credit(england):
    analysis = opposition.analysis_pages(england)
    report = opposition.opposition_pages(england)
    assert len(analysis) == 1 + 5  # cover + the descriptive pages
    assert len(report) == 1 + len(front.PROFILE_PAGES) + 5  # summary + profile + evidence
    for fig in analysis + report:
        assert any(t.get_text().startswith("Data: StatsBomb") for t in fig.texts)
        plt.close(fig)


def test_profile_pages_cover_every_measure_once(england):
    phases = [p for page in front.PROFILE_PAGES for p in page]
    assert sorted(phases) == sorted(set(phases))
    assert set(phases) == set(profile.PHASES)


def test_reports_are_written_as_pdfs(tmp_path, england):
    paths = opposition.reports("england", tmp_path, england.tables)
    assert [p.name for p in paths] == ["england_analysis.pdf", "england_opposition.pdf"]
    for path in paths:
        assert path.read_bytes()[:5] == b"%PDF-"
