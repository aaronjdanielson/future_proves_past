"""D-135: PortalStores routes every Stores query to the portal database and table that hold it."""
import sqlite3

import pandas as pd
import pytest

from fpp.data.portal_stores import PortalStores, route


def _db(path, ddl_rows):
    con = sqlite3.connect(path)
    for ddl, rows in ddl_rows:
        con.execute(ddl)
        for r in rows:
            con.execute(f"INSERT INTO {ddl.split()[2]} VALUES ({','.join('?' * len(r))})", r)
    con.commit(); con.close()


@pytest.fixture
def portal(tmp_path):
    d = tmp_path / "db"; d.mkdir()
    _db(d / "ncaa.db", [("CREATE TABLE player_directory (player_id, name, dob, nationality, height_cm, weight_kg, position)", [(1, "A", None, "ESP", 200, 90, "G")]),
                        ("CREATE TABLE team_rosters (team_id, season, player_id, role, class, is_redshirt, prior_team_id)", [(10, 2026, 1, "x", "Fr", 0, None)])])
    _db(d / "prep.db", [("CREATE TABLE recruiting_rankings (player_id, class_year, national_rank, pos_rank, composite_score, star_rating, height_cm, weight_kg)", [(1, 2025, 50, 10, 0.9, 4, 200, 90)]),
                        ("CREATE TABLE hs_tournament_years (TournamentID, YearID, TournamentSlug)", [(3, 2025, "summit")])])
    _db(d / "transfers.db", [("CREATE TABLE player_prior_league (player_id, season, prior_league, prior_league_known)", [(1, 2026, "intl", 1)])])
    _db(d / "models.db", [("CREATE TABLE intl_team_ratings_latest (team_id, season, league_id, adj_o, adj_d, adj_pace, adj_o_sd, adj_d_sd)", [(5, 2025, 4, 1.0, 2.0, 70.0, 0.1, 0.1)])])
    _db(d / "intl.db", [("CREATE TABLE leagues (LeagueID, Slug, Name, Kind, Country, Section)", [(4, "acb", "Spanish ACB", "league", "Spain", None)])])
    _db(d / "national.db", [("CREATE TABLE tournament_years (TournamentID, YearID, TournamentSlug)", [(9, 2024, "u18")])])
    return PortalStores(db_dir=d)


def test_routing_table():
    assert route("roster", "players") == ("ncaa", "player_directory")
    assert route("roster", "team_rosters") == ("ncaa", "team_rosters")
    assert route("events", "player_boxscores") == ("prep", "hs_player_boxscores")
    assert route("intl_rapm", "calibration_shifts") == ("models", "intl_rapm_calibration_shifts_latest")


def test_queries_are_rerouted(portal):
    assert portal.players().name.tolist() == ["A"]                                # roster.players -> ncaa.player_directory
    assert portal.rosters().player_id.tolist() == [1]
    assert portal.recruiting().national_rank.tolist() == [50]                     # roster -> prep
    assert portal.player_prior_league().prior_league.tolist() == ["intl"]         # roster -> transfers
    assert portal.intl_ratings().adj_pace.tolist() == [70.0]                      # intl_ratings -> models
    assert portal.intl_leagues().Name.tolist() == ["Spanish ACB"]
    assert portal.tournament_editions("events").TournamentSlug.tolist() == ["summit"]   # events -> prep hs_*
    assert portal.tournament_editions("national").TournamentSlug.tolist() == ["u18"]
    assert portal.has_table("roster", "players") and not portal.has_table("roster", "on3_industry_rankings")
    assert portal.on3_rankings() is None and portal.intl_rapm_rolling() is None


def test_read_only(portal):
    with pytest.raises(Exception):
        portal.connection("ncaa").execute("CREATE TABLE x (a)")


def test_pre_college_birth_dates(tmp_path):
    d = tmp_path / "db"; d.mkdir()
    _db(d / "ncaa.db", [("CREATE TABLE player_directory (player_id, name, dob, nationality, height_cm, weight_kg, position)",
                         [(1, "A", "2005-01-01", "ESP", 200, 90, "G"), (2, "B", "2005-02-02", "USA", 190, 80, "F"), (3, "C", "2004-03-03", "FRA", 205, 95, "C")])])
    _db(d / "prep.db", [("CREATE TABLE dob_evidence (PlayerID, DOB, DOBSource, Source, FirstShownDate, Evidence, IsYouth, FirstD1Season, KnownBeforeCollege, scraped_at)",
                         [(1, "2005-01-01", "x", "fiba_national_team", "2021-07-01", "U16", 1, 2024, 1, None),
                          (2, "2005-02-02", "x", "intl_club", "2025-01-01", "club", 0, 2024, 0, None),
                          (3, "2004-03-03", "x", "intl_club", "2022-01-01", "club", 0, None, 0, None)])])
    for n in ("intl", "national", "transfers", "models"):
        _db(d / f"{n}.db", [("CREATE TABLE placeholder (a)", [])])
    p = PortalStores(db_dir=d, dob_rule="pre_college").players().set_index("player_id")
    assert p.loc[1, "dob"] == "2005-01-01"          # shown by a FIBA youth event before college
    assert p.loc[2, "dob"] is None or pd.isna(p.loc[2, "dob"])   # only shown after his first D-I season
    assert p.loc[3, "dob"] == "2004-03-03"          # never on a D-I roster: any dated source counts
    assert PortalStores(db_dir=d).players().set_index("player_id").loc[2, "dob"] == "2005-02-02"   # provider rule unchanged


def test_minutes_relative_team_shares():
    """D-138: (player's share of the team's statistic) / (player's share of the team's minutes), per game and team."""
    import numpy as np
    from fpp.data.assemble import attach_role_fields
    g = pd.DataFrame({"game_id": [1, 1, 1, 2], "team_id": [7, 7, 7, 7], "minutes": [30.0, 10.0, 0.5, 40.0],
                      "pts": [20, 5, 0, 10], "a2": [8, 2, 0, 4], "a3": [4, 0, 0, 0], "af": [4, 1, 0, 2], "orb": [1, 1, 0, 0], "drb": [5, 0, 0, 3],
                      "ast": [3, 1, 0, 0], "stl": [1, 0, 0, 0], "blk": [0, 0, 0, 0], "tov": [2, 2, 0, 1], "pf": [2, 3, 0, 1],
                      "team_pts": [25, 25, 25, 10], "team_fga": [14, 14, 14, 4], "team_fta": [5, 5, 5, 2], "team_tov": [4, 4, 4, 1],
                      "team_ast": [4, 4, 4, 0], "team_reb": [7, 7, 7, 3], "team_minutes": [40.5, 40.5, 40.5, 40.0]})
    out = attach_role_fields(g.copy())
    assert np.isclose(out.loc[0, "rel_pts"], (20 / 25) / (30 / 40.5))       # 0.8 of the points in 0.74 of the minutes
    assert np.isclose(out.loc[1, "rel_tov"], (2 / 4) / (10 / 40.5))
    assert np.isnan(out.loc[2, "rel_pts"])                                     # under a minute: undefined
    assert np.isclose(out.loc[0, "abs_pts"], 20 / 25) and np.isclose(out.loc[0, "min_share"], 30 / 40.5)   # absolute shares
    assert np.isclose(out.loc[2, "abs_pts"], 0.0)                              # absolute share defined for any minutes
    assert np.isnan(out.loc[0, "rel_blk"])                                     # team total zero: undefined
    assert np.isclose(out.loc[3, "rel_pts"], 1.0)                              # the whole team's minutes and points
    assert np.isnan(out.loc[0, "rel_orb"])                                     # one team only: rebounds available unknown
    two = pd.concat([g, pd.DataFrame({**{c: [0] for c in g.columns}, "game_id": [1], "team_id": [8], "minutes": [40.0], "orb": [3], "drb": [6]})], ignore_index=True)
    out2 = attach_role_fields(two.copy())
    assert np.isclose(out2.loc[0, "rel_drb"], (5 / (5 + 3)) / (30 / 40.5))    # own DRB / (team DRB + opponent ORB), over minutes share
    assert np.isclose(out2.loc[0, "rel_orb"], (1 / (2 + 6)) / (30 / 40.5))    # own ORB / (team ORB + opponent DRB)
