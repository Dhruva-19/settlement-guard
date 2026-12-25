"""Day 11: replay one morning of the ops review queue, one review at a time.

All data in this project is SYNTHETIC.

All times are "minutes after midnight of the settlement day" (330 = 05:30).
Each trade is a small dictionary:
    score     model's chance of failing
    exec      when the trade was done on the trade day (used by first-come-first-served)
    steps     list of (deadline, done) for the steps still open at 21:00
    failed    1 if the trade misses a deadline, else 0
"""
import numpy as np

# ALL THREE ARE OUR ASSUMPTIONS, not market rules
START_MINUTE = 330        # reviewers start at 05:30
REVIEW_MINUTES = 15       # one review takes 15 minutes
REVIEWERS = 1             # one person


def first_missed_deadline(trade):
    """The earliest deadline this trade misses (infinity if it misses none)."""
    missed = [deadline for deadline, done in trade["steps"] if done > deadline]
    if missed:
        return min(missed)
    return np.inf


def on_screen(trade, now):
    """Would ops still see this trade as 'open and not yet late' at time `now`?"""
    if first_missed_deadline(trade) <= now:
        return False                      # already late: nothing left to save
    for deadline, done in trade["steps"]:
        if done > now:
            return True                   # at least one step is still open
    return False                          # everything finished on its own


def next_deadline(trade, now):
    return min(deadline for deadline, done in trade["steps"] if done > now)


def open_count(trade, now):
    return sum(1 for deadline, done in trade["steps"] if done > now)


def sort_key(policy, trade, now):
    """The trade with the SMALLEST key is reviewed next."""
    if policy == "fcfs":                  # oldest trade first
        return (trade["exec"],)
    if policy == "deadline_rule":         # earliest deadline, then most open steps
        return (next_deadline(trade, now), -open_count(trade, now), trade["exec"])
    if policy == "model":                 # highest risk first
        return (-trade["score"],)
    if policy == "model_time":            # risk divided by time left
        return (-trade["score"] / (next_deadline(trade, now) - now),)
    if policy == "perfect":               # knows the future. Only a ceiling.
        return (1 - trade["failed"], first_missed_deadline(trade))
    raise ValueError("Unknown policy: " + policy)


def run_one_morning(trades, policy, reviewers=REVIEWERS, review_minutes=REVIEW_MINUTES):
    """Returns the times at which a failing trade was reviewed IN TIME."""
    waiting = list(trades)
    free_at = [START_MINUTE] * reviewers
    catch_times = []

    while waiting:
        person = free_at.index(min(free_at))     # who is free first?
        now = free_at[person]
        waiting = [t for t in waiting if on_screen(t, now)]
        if not waiting:
            break

        best = min(waiting, key=lambda t: sort_key(policy, t, now))
        waiting.remove(best)
        finished = now + review_minutes
        free_at[person] = finished

        if best["failed"] == 1 and finished <= first_missed_deadline(best):
            catch_times.append(finished)

    return sorted(catch_times)


def minutes_saved(fcfs_catches, other_catches):
    """How much EARLIER does the other order find as many failures as FCFS found?

    Returns None if FCFS found nothing that day (nothing to compare).
    If the other order never gets that many, it is charged up to 11:00.
    """
    k = len(fcfs_catches)
    if k == 0:
        return None
    if len(other_catches) >= k:
        other_time = other_catches[k - 1]
    else:
        other_time = 660
    return fcfs_catches[-1] - other_time


def make_busier(days, multiplier, seed):
    """Add extra trades to every day, copied at random from OTHER days."""
    if multiplier == 1:
        return days
    rng = np.random.default_rng(seed)
    busier = []
    for i, day in enumerate(days):
        pool = [t for j, other in enumerate(days) if j != i for t in other]
        extra = int(round(len(day) * (multiplier - 1)))
        picks = rng.integers(0, len(pool), extra)
        busier.append(day + [pool[p] for p in picks])
    return busier
