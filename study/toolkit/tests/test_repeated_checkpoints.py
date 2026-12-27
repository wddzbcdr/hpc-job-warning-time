"""Several extra checkpoints of one job must not add up. Examples: extra checkpoints after 2 and 4 hours, node lost after 5."""
import numpy as np
import pandas as pd
import pytest

import jobclock as jc

FREE = lambda n: np.zeros_like(np.asarray(n, float))                 # writing takes no time
TEN = lambda n: np.full_like(np.asarray(n, float), 10.0)             # ten minutes
LOSS = pd.DataFrame(dict(job=[7], unit=[0], a=[0.0], S=[5 * 3600.0], nodes=[3], units=[3]))


def at(*hours):
    return pd.DataFrame(dict(t=np.array(hours) * 3600.0, job=7, nodes=3))


def test_only_the_last_extra_checkpoint_counts():
    n, spent, saved = jc.bill(at(2, 4), LOSS, FREE, interval=8 * 60)
    assert n == 2 and saved.sum() == pytest.approx(3 * 4)            # 4 hours on 3 nodes, not 2 + 4


def test_nothing_is_saved_beyond_a_later_scheduled_checkpoint():
    n, _, saved = jc.bill(at(2, 4), LOSS, FREE, interval=4.5 * 60)
    assert n == 2 and saved.sum() == 0


def test_every_extra_checkpoint_is_charged():
    n, spent, saved = jc.bill(at(2, 4), LOSS, TEN, interval=8 * 60)
    assert spent == pytest.approx(2 * 3 * 10 / 60) and saved.sum() == pytest.approx(12)


def test_scheduled_checkpoint_that_does_not_finish_is_not_a_baseline():
    # scheduled after 4.9 hours, needs 10 minutes, the node is lost after 5 hours
    _, _, saved = jc.bill(at(2, 4), LOSS, TEN, interval=4.9 * 60)
    assert saved.sum() == pytest.approx(12)


def test_partner_copy_doubles_the_time():
    one, two = (jc.checkpoint_minutes(320, 2, np.inf, copies=c)(np.array([1, 512])) for c in (1, 2))
    assert one == pytest.approx([0.8, 0.8]) and two == pytest.approx([1.6, 1.6])
    assert jc.checkpoint_minutes(320, 2, 50)(512) == pytest.approx(983.04 / 60)
