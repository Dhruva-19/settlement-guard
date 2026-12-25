"""Day 11 checks, using tiny made-up (SYNTHETIC) trades."""
from src.simulation import queue_sim_day11 as Q


def trade(score, exec_minute, deadline, done):
    return {"score": score, "exec": exec_minute, "steps": [(deadline, done)],
            "failed": int(done > deadline)}


GOOD = trade(score=0.1, exec_minute=600, deadline=630, done=600)    # finishes on time
BAD = trade(score=0.9, exec_minute=700, deadline=345, done=999)     # must be seen by 05:45


def test_model_reaches_the_risky_trade_in_time():
    assert Q.run_one_morning([GOOD, BAD], "model") == [345]


def test_fcfs_is_too_late():
    assert Q.run_one_morning([GOOD, BAD], "fcfs") == []


def test_finished_trade_leaves_the_screen():
    assert Q.on_screen(GOOD, 590)
    assert not Q.on_screen(GOOD, 600)


def test_minutes_saved():
    assert Q.minutes_saved([400, 500], [345, 360]) == 140
    assert Q.minutes_saved([], [345]) is None


def test_busier_day_has_more_trades():
    days = [[GOOD, BAD], [GOOD, BAD]]
    assert [len(d) for d in Q.make_busier(days, 1.5, seed=1)] == [3, 3]
