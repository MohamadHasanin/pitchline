"""Where each player plays: his primary position (the one with the most minutes in the
lineups) and its family, the pool he is compared with in the scouting reports.

position_group has only 4 groups, which can't tell a centre-back from a full-back or a
striker from a winger; the 7 families can. StatsBomb's defensive midfielders and central
midfielders form one family: a 4-2-3-1's double pivot is labelled "Defensive Midfield",
and central midfield alone was too small a pool (15 players with 180+ minutes).
"""

import pandas as pd

FAMILIES = ("Goalkeeper", "Centre-back", "Full-back", "Central midfield", "Attacking midfield",
            "Winger", "Striker")  # fmt: skip
GK, CB, FB, CM, AM, WG, ST = FAMILIES
FAMILY_OF = {
    "Goalkeeper": GK,
    "Center Back": CB, "Left Center Back": CB, "Right Center Back": CB,
    "Left Back": FB, "Right Back": FB, "Left Wing Back": FB, "Right Wing Back": FB,
    "Center Defensive Midfield": CM, "Left Defensive Midfield": CM,
    "Right Defensive Midfield": CM, "Center Midfield": CM, "Left Center Midfield": CM,
    "Right Center Midfield": CM, "Left Central Midfield": CM, "Right Central Midfield": CM,
    "Center Attacking Midfield": AM, "Left Attacking Midfield": AM,
    "Right Attacking Midfield": AM,
    "Left Wing": WG, "Right Wing": WG, "Left Midfield": WG, "Right Midfield": WG,
    "Striker": ST, "Center Forward": ST, "Left Forward": ST, "Right Forward": ST,
    "Secondary Striker": ST, "Left Center Forward": ST, "Right Center Forward": ST,
}  # fmt: skip


def primary_positions(player_match: pd.DataFrame) -> pd.DataFrame:
    """One row per player (indexed by player_id): the position he played most minutes in,
    its family, and the share of his minutes there."""
    minutes = player_match.groupby(["player_id", "position"])["minutes"].sum().reset_index()
    total = minutes.groupby("player_id")["minutes"].sum()
    # most minutes first; ties broken by name, so the choice is the same on every run
    ordered = minutes.sort_values(["player_id", "minutes", "position"],
                                  ascending=[True, False, True])  # fmt: skip
    top = ordered.groupby("player_id").first()
    return pd.DataFrame(
        {
            "position": top["position"],
            "family": top["position"].map(FAMILY_OF),
            "share": top["minutes"] / total[top.index],
        }
    )
