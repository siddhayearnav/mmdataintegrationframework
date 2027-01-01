import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

from msa.metrics import score
from msa.stats import holm, paired_bootstrap


def test_scores_match_scikit_learn_and_scipy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = np.round(rng.uniform(-3, 3, 80), 1)
        y[:8] = 0
        p = y + rng.normal(0, 2, 80)
        s, k = score(p, y), y != 0
        assert np.isclose(s["mae"], mean_absolute_error(y, p))
        assert np.isclose(s["corr"], pearsonr(p, y)[0])
        assert np.isclose(s["acc2"], accuracy_score(y[k] > 0, p[k] > 0))
        assert np.isclose(s["f1"], f1_score(y[k] > 0, p[k] > 0, average="weighted"))
        assert np.isclose(s["acc2_with_neutral"], accuracy_score(y >= 0, p >= 0))
        assert np.isclose(s["f1_with_neutral"], f1_score(y >= 0, p >= 0, average="weighted"))


def test_constant_answer_has_no_correlation():
    assert score(np.ones(5), np.array([-1, 0, 1, 2, 3.0]))["corr"] is None


def test_holm_by_hand():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_bootstrap_finds_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(1)
    videos, noise = np.repeat(np.arange(40), 10), rng.normal(0, 1, 400)
    assert paired_bootstrap(noise + 0.5 + rng.normal(0, 0.5, 400), noise, videos, 2000)["p"] < 0.01
    fake = [paired_bootstrap(rng.normal(0, 1, 400), np.zeros(400), videos, 500, i)["p"] for i in range(60)]
    assert np.mean(np.array(fake) < 0.05) < 0.2
