import numpy as np
import pandas as pd
import pytest

import jobclock as jc

W = jc.Window()
M = 60.0


def losses(rows):
    return pd.DataFrame(rows, columns=["S", "unit", "a", "nodes"]).astype({"unit": int})


def alerts(rows):
    return pd.DataFrame(rows, columns=["t", "unit"]).astype({"unit": int})


def test_incidents_chain_by_gap():
    t = np.array([0, 20, 45, 200]) * M
    assert list(jc.incidents(t)) == [0, 0, 0, 1]
    assert list(jc.incidents(t[::-1])) == [1, 0, 0, 0]


def test_alert_counts_only_inside_window_and_while_the_job_runs():
    d = losses([[1000 * M, 1, 0, 4]])
    for before, expected in ((90, True), (15, True), (14.9, False), (90.1, False), (-5, False)):
        hit, _ = jc.caught(alerts([[1000 * M - before * M, 1]]), d, 100)
        assert hit[0] == expected, before
    assert not jc.caught(alerts([[950 * M, 2]]), d, 100)[0][0]                 # other unit
    late_start = losses([[1000 * M, 1, 960 * M, 4]])
    assert not jc.caught(alerts([[950 * M, 1]]), late_start, 100)[0][0]        # before the job began
    assert jc.caught(alerts([[970 * M, 1]]), late_start, 100)[0][0]
    just_started = losses([[1000 * M, 1, 990 * M, 4]])
    hit, p = jc.caught(alerts([[970 * M, 1]]), just_started, 100)
    assert not hit[0] and p[0] == 0


def test_idle_unit_is_never_protected():
    d = losses([[1000 * M, 1, np.nan, 0]])
    assert not jc.caught(alerts([[950 * M, 1]]), d, 100)[0][0]
    assert jc.evidence(alerts([[950 * M, 1]]), d, 100)["hits"] == 0


def test_random_hit_probability_matches_simulation():
    rng = np.random.default_rng(0)
    d = losses([[1000 * M, 3, 0, 1]])
    t = rng.uniform(900 * M, 1000 * M, 40)
    _, p = jc.caught(alerts(np.c_[t, np.full(40, 9)]), d, 50)
    sim = np.mean([jc.caught(alerts(np.c_[t, rng.integers(0, 50, 40)]), d, 50)[0][0] for _ in range(4000)])
    assert abs(sim - p[0]) < 0.025


def test_hits_are_counted_by_incident():
    d = losses([[1000 * M, 1, 0, 1], [1005 * M, 2, 0, 1], [5000 * M, 1, 0, 1]])
    e = jc.evidence(alerts([[960 * M, 1], [960 * M, 2]]), d, 100)
    assert e["hits"] == 1 and e["jobs"] == 2


def test_notifications_and_thinning():
    assert jc.notifications(np.array([0, 10, 59, 60, 200]) * M) == 3
    kept = jc.thin(alerts([[0, 1], [30 * M, 1], [60 * M, 1], [30 * M, 2]]))
    assert len(kept) == 3


def test_job_share_and_recall_ratio():
    d = losses([[1000 * M, 1, 0, 1], [3000 * M, 2, np.nan, 0]])
    pi, hit = jc.job_share([1010 * M, 3000 * M, 9000 * M, 1010 * M], [1, 2, 1, 2], d)
    assert pi == 0.25 and list(hit) == [True, False, False, False]
    assert jc.recall_ratio_needed(0.25) == 3


def test_event_counting_follows_pi():
    """Equal recall on the two kinds of event: event counting picks the useful predictor only if pi > 1/2."""
    for pi in (0.1, 0.4, 0.6, 0.9):
        useful, useless = pi * 0.5, (1 - pi) * 0.5
        assert (useful > useless) == (pi > 0.5) == (jc.recall_ratio_needed(pi) < 1)


def test_clocks():
    d = pd.DataFrame(dict(S=[0, 10 * M, 9000 * M], unit=[1, 2, 3], a=[-1e5] * 3, nodes=1,
                          E=[8 * M, 18 * M, 9010 * M], L=[20 * M, 30 * M, 9022 * M]))
    c = jc.clocks(d, n=200).set_index("interval")
    assert c.loc["S to E", "incidents"] == 2
    assert c.loc["S to E", "median"] == pytest.approx(9) and c.loc["S to L", "median"] == pytest.approx(21)


def test_ceiling_with_and_without_checkpoint_time():
    d = losses([[100 * M, 1, 0, 10], [5000 * M, 1, 4990 * M, 10]])
    c = jc.ceiling(d, (15,)).iloc[0]
    assert c.incidents == 0.5 and c.work == pytest.approx((100 - 15) / (100 + 10))
    c = jc.ceiling(d, (15,), checkpoint=lambda n: np.full(len(n), 16.0)).iloc[0]
    assert c.work == 0


def test_checkpoint_minutes_hits_the_file_system_limit():
    f = jc.checkpoint_minutes(200, 1, 100, share=0.3)
    assert f(10) == pytest.approx(1.0) and f(100) == pytest.approx(1.0) and f(200) == pytest.approx(2.0)


def test_break_even():
    d = losses([[615 * M, 1, 0, 10]])                                   # 10 h of work on 10 nodes is saved
    jobs = pd.DataFrame(dict(a=[0.0], e=[3600.0], nodes=[10]))
    b = jc.break_even(d, jobs, lambda n: np.full(len(n), 6.0))          # 0.1 h on 10 nodes
    assert b["benefit"] == pytest.approx(100) and b["cost"] == pytest.approx(1) and b["precision"] == pytest.approx(.01)
    b = jc.break_even(d, jobs, lambda n: np.full(len(n), 6.0), safe_every=240)
    assert b["benefit"] == pytest.approx(20)
    b = jc.break_even(d, jobs, lambda n: np.full(len(n), 6.0), safe_every=305)      # the second periodic checkpoint, begun 5 min before the loss, is not finished
    assert b["benefit"] == pytest.approx(10 * 295 / 60)
    b = jc.break_even(d, jobs, lambda n: np.full(len(n), 4.0), safe_every=305)      # now it is, so the alert adds nothing
    assert b["benefit"] == 0 and b["precision"] == np.inf
    assert jc.break_even(d, jobs, lambda n: np.full(len(n), 6.0), safe_every=np.inf)["benefit"] == pytest.approx(100)
    assert jc.break_even(d, jobs, lambda n: np.full(len(n), 16.0))["precision"] == np.inf


def test_break_even_agrees_with_the_bill():
    """The mean saving of a warning ``late`` minutes ahead is what ``bill`` credits for such a warning."""
    rng = np.random.default_rng(4)
    start = np.arange(300) * 1e6
    d = pd.DataFrame(dict(S=start + rng.uniform(1, 40, 300) * 3600, unit=1, a=start, nodes=rng.integers(1, 500, 300), job=np.arange(300)))
    f = jc.checkpoint_minutes(200, 1, 50)
    al = pd.DataFrame(dict(t=d.S - 900 - 1e-3, job=d.job, nodes=d.nodes))[d.S - 900 - 1e-3 > d.a]
    for every in (60, 180, 480, np.inf):
        _, _, saved = jc.bill(al, d, f, every)
        assert jc.break_even(d, d.assign(e=d.S), f, safe_every=every)["benefit"] == pytest.approx(saved.mean(), rel=1e-4)


def test_actions_count_one_checkpoint_per_job_and_hour():
    jobs = pd.DataFrame(dict(job=["x", "x", "y", "z"], unit=[1, 2, 1, 1], a=[0.0, 0.0, 9000 * M, 5 * M],
                             e=[500 * M, 500 * M, 9500 * M, 30 * M], nodes=[2, 2, 1, 1]))
    al = alerts([[10 * M, 1], [20 * M, 2], [80 * M, 1], [600 * M, 1], [9100 * M, 1], [100 * M, 7]])
    q = jc.jobs_at(al, jobs)
    assert sorted(q.job) == ["x", "x", "x", "y", "z"]                    # z shares unit 1 with x for a while
    n, spent = jc.actions(q, lambda k: np.full(len(k), 30.0))
    assert n == 4 and spent == pytest.approx(0.5 * (2 + 2 + 1 + 1))
    assert jc.actions(q.iloc[:0], lambda k: k) == (0, 0.0)


def test_poisson_lower():
    assert jc.poisson_lower(0) == 0
    assert jc.poisson_lower(1) == pytest.approx(0.0513, abs=1e-3) and jc.poisson_lower(3) == pytest.approx(0.8177, abs=1e-3)


def test_gamma_lower():
    assert jc.gamma_lower([]) == 0
    assert jc.gamma_lower([7.0]) == pytest.approx(7 * jc.poisson_lower(1))
    assert jc.gamma_lower([2.0] * 5) == pytest.approx(2 * jc.poisson_lower(5))
    assert jc.gamma_lower([100.0, 1, 1, 1, 1]) < 104 / 5 * jc.poisson_lower(5)     # one incident carries the sum


def test_gamma_upper():
    assert jc.gamma_upper([], 10.0) == pytest.approx(10 * 2.9957, rel=1e-3)
    assert jc.gamma_upper([10.0] * 3, 10.0) == pytest.approx(10 * 7.7537, rel=1e-3)


def test_verdicts():
    rng, d = make(4)
    k = rng.random(len(d)) < 0.3
    good = alerts(np.c_[d.S[k] - 40 * M, d.unit[k]])
    silent = alerts(np.empty((0, 2)))
    noise = alerts(np.c_[rng.uniform(0, 1000 * 86400, 400), rng.integers(0, 500, 400)])
    c = {"good": good, "silent": silent, "cheap noise": noise, "costly noise": noise}
    _, t = jc.decide(c, d, 500, spent={"good": 100.0, "silent": 0.0, "cheap noise": 10.0, "costly noise": 1e6}, typical=600.0)
    assert list(t.verdict) == ["deploy", "not proven", "not proven", "not worth it"]


def test_gamma_lower_covers():
    rng = np.random.default_rng(5)
    size = rng.lognormal(0, 1.5, 100000)
    true = 6 * size.mean()
    miss = np.mean([jc.gamma_lower(rng.choice(size, rng.poisson(6))) > true for _ in range(4000)])
    assert miss < 0.05


def test_saved_work():
    d = losses([[1000 * M, 1, 400 * M, 6], [5000 * M, 1, 4980 * M, 6], [9000 * M, 2, 8000 * M, 6]])
    a = alerts([[940 * M, 1], [980 * M, 1], [4985 * M, 1], [8950 * M, 1]])
    assert jc.saved_work(a, d) == pytest.approx([6 * 9.0, 0.5, 0])                  # first alert, 9 h after the start
    assert jc.saved_work(a, d, safe_every=240) == pytest.approx([6 * 1.0, 0.5, 0])
    assert jc.saved_work(a, d, safe_every=580) == pytest.approx([0, 0.5, 0])                 # a periodic checkpoint after the alert keeps more
    assert jc.saved_work(a, d, checkpoint=lambda n: np.full(len(n), 21.0), safe_every=580) == pytest.approx([6 * 9.0, 0, 0])
    assert jc.saved_work(a, d, checkpoint=lambda n: np.full(len(n), 61.0)) == pytest.approx([0, 0, 0])
    assert jc.saved_work(a[:0], d) == pytest.approx([0, 0, 0])


def test_a_job_with_two_failing_nodes_is_saved_once():
    d = losses([[1000 * M, 1, 400 * M, 6], [1000 * M, 2, 400 * M, 6]])
    t = jc.score({"x": alerts([[940 * M, 1], [940 * M, 2]])}, d, 500, spent={"x": 1.0})
    assert t.saved["x"] == pytest.approx(54) and t.jobs["x"] == 2 and t.hits["x"] == 1


def make(seed=0, n=400, units=500, days=1000):
    rng = np.random.default_rng(seed)
    S = np.sort(rng.uniform(5 * 86400, days * 86400, n))
    return rng, losses(np.c_[S, rng.integers(0, units, n), S - rng.uniform(100, 5000, n) * M, np.full(n, 16)])


def test_decision_finds_a_useful_predictor_and_rejects_noise():
    rng, d = make()
    k = rng.random(len(d)) < 0.3
    good = alerts(np.c_[d.S[k] - 40 * M, d.unit[k]])
    noise = {f"n{i}": alerts(np.c_[rng.uniform(0, 1000 * 86400, 400), rng.integers(0, 500, 400)]) for i in range(20)}
    cost = {k: len(v) * 1.0 for k, v in {"good": good, **noise}.items()}
    pick, t = jc.decide({"good": good, **noise}, d, 500, spent=cost)
    assert pick == "good" and not t.loc[list(noise), "gate1"].any()
    assert jc.decide(noise, d, 500)[0] is None


def test_second_gate_rejects_a_real_but_worthless_rule():
    rng, d = make()
    k = np.arange(len(d)) < 4
    rare = alerts(np.r_[np.c_[d.S[k] - 40 * M, d.unit[k]], np.c_[rng.uniform(0, 1000 * 86400, 300), rng.integers(0, 500, 300)]])
    pick, t = jc.decide({"rare": rare}, d, 500, spent={"rare": len(rare) * 16.0})
    assert t.loc["rare", "gate1"] and not t.loc["rare", "gate2"] and pick is None
    assert jc.decide({"rare": rare}, d, 500)[0] == "rare"


def test_false_deployment_stays_below_level_with_many_candidates():
    rng, d = make(1)
    day = 86400.0
    rules = {}
    for i in range(60):                                                  # bursty alerts without information
        c = rng.uniform(0, 1000 * day, 20)
        t = np.concatenate([x + rng.uniform(0, 3600, 10) for x in c]) % (1000 * day)
        rules[i] = alerts(np.c_[t, np.repeat(rng.integers(0, 500, 20), 10)])
    wrong = np.mean([jc.decide(jc.shifted(rules, 0.0, 1000 * day, rng), d, 500)[0] is not None for _ in range(100)])
    assert wrong <= 0.08


def test_family_correction_can_be_switched_off():
    rng, d = make(2)
    al = {i: alerts(np.c_[rng.uniform(0, 1000 * 86400, 400), rng.integers(0, 500, 400)]) for i in range(5)}
    t = jc.decide(al, d, 500)[1]
    assert (jc.decide(al, d, 500, family=1)[1].gate1 >= t.gate1).all()


def test_synthetic_predictor_has_the_requested_quality():
    rng, d = make(3, n=2000)
    a = jc.synthetic(d, 0.4, 0.5, 500, 0.0, 1000 * 86400.0, rng)
    e = jc.evidence(a, d, 500)
    n = jc.incidents(d.S.values).max() + 1
    assert abs(e["hits"] / n - 0.4) < 0.05
    assert abs(e["jobs"] / len(a) - 0.5) < 0.1
    few = jc.synthetic(d, 0.4, 0.5, 500, 0.0, 1000 * 86400.0, rng, budget=0.2)
    assert jc.notifications(few.t.values) / 1000 < 0.3


def test_time_to_certify_is_shorter_for_better_predictors():
    a, _ = jc.time_to_certify(0.4, 5, 30, 1000)
    b, _ = jc.time_to_certify(0.1, 5, 30, 1000)
    c, _ = jc.time_to_certify(0.1, 5, 30, 1000, n_candidates=150)
    assert a < b < c < 60


def job_losses(rows):
    return pd.DataFrame(rows, columns=["S", "unit", "a", "nodes", "job", "units"], dtype=float).astype({"unit": int, "job": int, "units": int})


def test_alert_on_another_unit_of_the_job_counts_only_with_the_job_table():
    d = job_losses([[1000 * M, 3, 0, 4, 77, 4]])
    a = alerts([[960 * M, 5], [100 * M, 9]])                               # unit 5 also belongs to job 77, unit 9 runs job 12
    aj = pd.DataFrame(dict(t=a.t, job=[77, 12], nodes=[4, 1]))
    assert not jc.caught(a, d, 100)[0].any()
    hit, p = jc.caught(a, d, 100, alert_jobs=aj)
    assert hit.all() and np.isclose(p[0], 0.04)                            # one alert in the window, 4 of 100 units
    assert jc.saved_work(a, d)[0] == 0
    assert np.isclose(jc.saved_work(a, d, alert_jobs=aj)[0], 4 * 960 / 60)
    t = jc.score({"x": a}, d, 100, spent={"x": 1.0}, alert_jobs={"x": aj})
    assert t.hits["x"] == 1 and np.isclose(t.saved["x"], 64)


def test_a_job_with_several_failing_units_counts_once():
    d = job_losses([[1000 * M, 3, 0, 4, 77, 4], [1005 * M, 4, 0, 4, 77, 4]])
    a = alerts([[960 * M, 5]])
    aj = pd.DataFrame(dict(t=a.t, job=[77], nodes=[4]))
    e = jc.evidence(a, d, 100, alert_jobs=aj)
    assert e["hits"] == 1 and e["jobs"] == 1 and np.isclose(e["expected"], 0.04)
    assert np.isclose(jc.score({"x": a}, d, 100, spent={"x": 1.0}, alert_jobs={"x": aj}).saved["x"], 64)


def test_expected_hits_for_jobs_match_random_units():
    rng = np.random.default_rng(5)
    N, n = 60, 40
    S = np.sort(rng.uniform(1, 400, n)) * 86400
    unit0, size = rng.integers(0, N - 12, n), rng.integers(1, 12, n)
    d = job_losses(np.c_[S, unit0, S - 5 * 3600, size, np.arange(n), size])
    d["inc"] = np.arange(n)
    t = np.concatenate([s - rng.uniform(16, 89, 3) * M for s in S])       # three alerts before every loss
    owner = np.repeat(np.arange(n), 3)
    got = []
    for _ in range(400):
        u = rng.integers(0, N, len(t))
        on = (u >= unit0[owner]) & (u < unit0[owner] + size[owner])
        a = alerts(np.c_[t, u])
        aj = pd.DataFrame(dict(t=t, job=np.where(on, owner, -1), nodes=1))
        e = jc.evidence(a, d, N, alert_jobs=aj)
        got.append(e["hits"])
    assert abs(np.mean(got) - e["expected"]) < 0.6


def test_bill_credits_every_finished_checkpoint_beyond_the_schedule():
    d = job_losses([[1000 * M, 3, 0, 4, 77, 4]])
    ck = lambda n: np.full(np.shape(n), 10.0)                              # ten minutes for every job
    aj = lambda t, job=77: pd.DataFrame(dict(t=np.atleast_1d(t) * M, job=job, nodes=4))
    count, spent, v = jc.bill(aj(400), d, ck)                              # ten hours early, no schedule
    assert count == 1 and np.isclose(spent, 4 * 10 / 60) and np.isclose(v.sum(), 4 * 400 / 60)
    assert jc.bill(aj(995), d, ck)[2].sum() == 0                           # not finished in time
    assert jc.bill(aj(400), d, ck, interval=300)[2].sum() == 0             # the schedule has one at 900 minutes
    assert np.isclose(jc.bill(aj(960), d, ck, interval=300)[2].sum(), 4 * 60 / 60)
    assert np.isclose(jc.bill(aj([400, 960]), d, ck)[2].sum(), 4 * 960 / 60)
    assert jc.bill(aj(960, 12), d, ck)[2].sum() == 0 and jc.bill(aj(960, 12), d, ck)[1] > 0
    many = aj(np.arange(100, 900, 7.0))
    assert np.isclose(jc.bill(many, d, ck)[1], jc.actions(many, ck)[1])


def test_guard_against_a_late_loss_clock():
    true = job_losses([[1000 * M, 3, 0, 4, 77, 4]])
    late = true.assign(S=true.S + 12 * M)                                  # the log noticed the loss 12 minutes later
    ck = lambda n: np.full(np.shape(n), 5.0)
    alarm = pd.DataFrame(dict(t=[1000 * M], job=77, nodes=4))              # an alert raised by the failure itself
    saved = lambda d, **k: jc.bill(alarm, d, ck, w=jc.Window(**k))[2].sum()
    assert saved(true) == 0 and saved(late) > 0                            # looks like a perfect warning
    assert saved(late, guard=12) == 0 and saved(late, guard=6) > 0         # the guard must cover the whole delay
    early = alarm.assign(t=800 * M)
    assert np.isclose(jc.bill(early, late, ck, w=jc.Window(guard=15))[2].sum(), jc.bill(early, late, ck)[2].sum())


def test_score_with_the_bill():
    rng, d = make(4)
    d = d.assign(job=np.arange(len(d)), units=16)
    k = rng.random(len(d)) < 0.3
    a = alerts(np.c_[d.S[k] - 40 * M, d.unit[k]])
    aj = pd.DataFrame(dict(t=a.t, job=np.flatnonzero(k), nodes=16))
    ck = lambda n: np.full(np.shape(n), 5.0)
    t = jc.score({"x": a}, d, 500, checkpoint=ck, alert_jobs={"x": aj}, interval=480)
    assert t.saved["x"] <= k.sum() * 16 * 8 and t.saved_low["x"] < t.saved["x"] and np.isclose(t.spent["x"], k.sum() * 16 * 5 / 60)
    assert jc.choose(t)[0] == "x"
    free = jc.score({"x": a}, d, 500, checkpoint=ck, alert_jobs={"x": aj}, interval=np.inf)
    old = jc.score({"x": a}, d, 500, spent={"x": 0.0}, checkpoint=ck, alert_jobs={"x": aj})
    assert np.isclose(free.saved["x"], old.saved["x"])                     # one alert per loss, all inside the window


def test_schedule_cost_and_best_interval():
    jobs = pd.DataFrame(dict(a=0.0, e=[600 * M, 100 * M], nodes=[4, 1]))
    d = job_losses([[400 * M, 0, 0, 4, 1, 4], [100 * M, 1, 0, 1, 2, 1]])
    ck = lambda n: np.full(np.shape(n), 6.0)
    used, spent, lost = jc.schedule_cost(jobs, d, ck)
    assert np.isclose(used, (4 * 600 + 100) / 60) and spent == 0 and np.isclose(lost, (4 * 400 + 100) / 60)
    used, spent, lost = jc.schedule_cost(jobs, d, ck, 180)
    assert np.isclose(spent, 3 * 4 * 6 / 60) and np.isclose(lost, (4 * 40 + 100) / 60)       # last one at 360 minutes
    assert np.isclose(jc.schedule_cost(jobs, d, ck, 398)[2], (4 * 400 + 100) / 60)            # not finished in time
    assert jc.best_interval(jobs, d, ck) < np.inf
    assert jc.best_interval(jobs[jobs.e > 300 * M], d, lambda n: np.full(np.shape(n), 500.0), (1, 2, 4, np.inf)) == np.inf
    # the bill of alerts and the schedule use the same last checkpoint
    aj = pd.DataFrame(dict(t=[390 * M], job=[1], nodes=[4]))
    assert np.isclose(jc.bill(aj, d, ck, 180)[2].sum(), 4 * 30 / 60)


def drifting_scores(kind, seed=0, n_units=60, hours=400):
    """One job of 40 hours after another on every unit, half-hourly scores; every fifth job of the first 30 units is lost after 20 to 39 hours."""
    rng = np.random.default_rng(seed)
    grid = np.arange(0, hours * 3600, 1800.0)
    S, H, rows = [], [], []
    for u in range(n_units):
        risky = u < 30
        for i, a in enumerate(np.arange(0, hours - 40, 40) * 3600.0):
            lost = risky and i % 5 == 0
            end = a + (rng.uniform(20, 39) if lost else 40) * 3600
            (S if lost else H).append(dict(unit=u, a=a, nodes=4, **(dict(S=end) if lost else dict(e=end))))
            t = grid[(grid >= a) & (grid < end)]
            x = rng.normal(size=len(t))
            if kind == "who":
                x = np.full(len(t), 5.0 if risky else 0.0)
            if kind == "age":
                x = x + (t - a) / 3600
            if kind == "when" and lost:
                x = x + 4 * (t >= end - 2 * 3600)
            rows.append(pd.DataFrame(dict(t=t, unit=u, score=x)))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(S), pd.DataFrame(H)


@pytest.mark.parametrize("kind", ["none", "who", "age", "when"])
def test_who_when_separates_the_job_from_the_time(kind):
    each, s = jc.who_when(*drifting_scores(kind))
    assert len(each) == 60 and s.incidents["when"] > 20
    time_known = s.lo["signal"] > 0
    assert time_known == (kind == "when")
    if kind == "who":
        assert s["mean"]["when"] == 0.5 and s["mean"]["who"] > 0.7         # half of the other units are not at risk, ties count half
    if kind == "age":
        assert s["mean"]["when"] > 0.95 and abs(s["mean"]["signal"]) < 0.05    # looks like a forecast, but healthy jobs show it too
    if kind == "when":
        assert s["mean"]["when"] > 0.95 and 0.4 < s["mean"]["same_age"] < 0.6
