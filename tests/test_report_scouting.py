"""Finding a player by name, and writing his scouting report."""

import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import data, players, scouting
from pitchline.reports.pdf import slug


def test_names_match_without_accents_or_case():
    assert data.plain("  Unai SIMÓN ") == "unai simon"
    assert data.plain("Przemysław Frankowski") == "przemysław frankowski"  # ł isn't an accent
    assert slug("Niclas Füllkrug") == "niclas_fullkrug"
    assert slug("Czech Republic") == "czech_republic"  # team files keep their names


pytestmark = pytest.mark.skipif(not (GOLD_DIR / "player_totals.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module")
def profiled():
    return players.build()


@pytest.mark.parametrize(
    "query, name",
    [("Toni Kroos", "Toni Kroos"), ("toni kroos", "Toni Kroos"), ("fullkrug", "Niclas Füllkrug"),
     ("simon", "Unai Simón"),  # a whole word beats Xavi Simons, whose name it only starts
     ("dani olmo", "Daniel Olmo"), ("kane harry", "Harry Kane")],
)  # fmt: skip
def test_find_a_player(profiled, query, name):
    assert players.find(profiled, query) == name


def test_ambiguous_unknown_and_short_names_say_why(profiled):
    with pytest.raises(ValueError, match=r"matches 2 players: Unai Simón \(Spain\); Xavi Simons"):
        players.find(profiled, "sim")
    with pytest.raises(ValueError, match="did you mean: Kylian Mbappé"):
        players.find(profiled, "Mbape")
    played = data.gold("player_match").groupby("player_name")["minutes"].sum()
    short = played[played < players.MIN_PROFILED].index
    name = next(
        n
        for n in short
        if not players.matching(list(profiled.table.index), data.plain(n).split(), False)
    )
    with pytest.raises(ValueError, match="minutes: profiles need 180"):
        players.find(profiled, name)


def test_player_report_is_written_under_a_plain_name(tmp_path, profiled):
    path = scouting.player_report("fullkrug", tmp_path, profiled=profiled)
    assert path == tmp_path / "niclas_fullkrug.pdf" and path.read_bytes()[:5] == b"%PDF-"
    assert (tmp_path / "thumbnails" / "niclas_fullkrug.png").exists()
