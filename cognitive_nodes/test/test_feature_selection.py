"""Tests for optional LASSO feature selection and active space projections."""

import numpy as np
import pytest

from core.container import Container
from cognitive_nodes import goal as goal_module
from cognitive_nodes import pnode as pnode_module
from cognitive_nodes import feature_selection as feature_selection_module
from cognitive_nodes.feature_selection import (
    FeatureSelectionNotReady,
    select_features,
)
from cognitive_nodes.goal import GoalLearnedSpaceFeatureSelection
from cognitive_nodes.pnode import PNodeFeatureSelection
from cognitive_nodes.space import (
    ANNSpace,
    ExactClosestPointBasedSpace,
    SVMSpace,
)


def make_container(rows, labels, name="data", container_type="perception"):
    rows = np.asarray(rows, dtype=float).reshape(-1, len(labels))
    data = Container(name, len(rows), container_type, labels=list(labels))
    data.push(rows, timestamps=np.arange(1, len(rows) + 1, dtype=float))
    return data


class RecordingLogger:
    def __init__(self):
        self.messages = []
        self.warnings = []

    def info(self, message):
        self.messages.append(message)

    def warning(self, message):
        self.warnings.append(message)


def test_selector_handles_duplicate_feature_rows_in_grouped_validation():
    signal = np.linspace(-1.0, 1.0, 80)
    noise = np.random.default_rng(42).normal(size=len(signal))
    features = np.repeat(np.column_stack((signal, noise)), 2, axis=0)
    target = np.repeat(4.0 * signal, 2)
    data = make_container(
        np.column_stack((features, target)),
        ["signal", "noise", "confidence"],
    )
    logger = RecordingLogger()

    selected = select_features(
        data,
        alpha=0.001,
        validation_split=0.25,
        min_samples=20,
        random_seed=11,
        logger=logger,
    )

    assert "signal" in selected
    assert any(
        f"Selected labels: {{{','.join(selected)}}}" in message
        for message in logger.messages
    )


def test_balanced_validation_mse_equalizes_confidence_classes():
    targets = np.concatenate((np.ones(90), -np.ones(10)))
    predictions = np.ones_like(targets)

    error = feature_selection_module._class_balanced_mse(
        predictions,
        targets,
    )

    assert error == pytest.approx(2.0)
    assert np.mean((predictions - targets) ** 2) == pytest.approx(0.4)


def test_stratified_validation_split_keeps_duplicate_groups():
    distinct_features = np.arange(100, dtype=float).reshape(-1, 1)
    features = np.repeat(distinct_features, 2, axis=0)
    targets = np.repeat(
        np.concatenate((np.ones(90), -np.ones(10))),
        2,
    )
    _, groups = np.unique(features, axis=0, return_inverse=True)

    train_indexes, validation_indexes = (
        feature_selection_module._grouped_validation_split(
            features,
            targets,
            groups,
            validation_split=0.2,
            random_seed=17,
        )
    )

    assert set(targets[train_indexes] > 0.0) == {False, True}
    assert set(targets[validation_indexes] > 0.0) == {False, True}
    assert not set(groups[train_indexes]) & set(groups[validation_indexes])
    assert len(validation_indexes) / len(targets) == pytest.approx(0.2)


def test_lasso_selector_returns_features_and_dataset_weights(monkeypatch):
    class ControlledLasso:
        def __init__(self, alpha, max_iter):
            self.alpha = alpha
            self.max_iter = max_iter

        def fit(self, x, y):
            self.coef_ = np.array([2.0, 0.0])[: x.shape[1]]
            return self

        def predict(self, x):
            return np.zeros(len(x))

    monkeypatch.setattr(feature_selection_module, "Lasso", ControlledLasso)
    values = np.arange(30, dtype=float)
    data = make_container(
        np.column_stack((values, values[::-1], np.zeros_like(values))),
        ["signal", "noise", "confidence"],
    )
    selector = feature_selection_module.LassoFeatureSelector(
        alpha=0.05,
        max_iter=500,
    )

    selected, weights = selector.select_features(data, min_samples=2)

    assert selected == ["signal"]
    assert set(weights) == {"signal", "noise"}
    assert weights["signal"] > 0.0
    assert weights["noise"] == 0.0
    assert selector.alpha == pytest.approx(0.05)
    assert selector.max_iter == 500


def test_spline_group_lasso_selector_finds_nonlinear_feature():
    rng = np.random.default_rng(42)
    signal = np.linspace(0.0, 1.0, 120)
    noise = rng.normal(size=len(signal))
    target = 0.5 + 0.35 * np.sin(2.0 * np.pi * signal)
    data = make_container(
        np.column_stack((signal, noise, target)),
        ["signal", "noise", "confidence"],
    )
    selector = feature_selection_module.SplineGroupLassoFeatureSelector(
        alpha=0.01,
    )
    model = selector.create_model().fit(
        np.column_stack((signal, noise)),
        target,
    )

    selected, weights = selector.select_features(data, min_samples=20)

    assert selected == ["signal"]
    assert weights["signal"] > 0.0
    assert weights["noise"] == 0.0
    predictions = model.predict(np.column_stack((signal, noise)))
    assert np.mean((predictions - target) ** 2) < 0.02


def test_spline_group_lasso_uses_current_coefficients_when_not_converged():
    rng = np.random.default_rng(42)
    signal = np.linspace(0.0, 1.0, 60)
    noise = rng.normal(size=len(signal))
    target = np.sin(2.0 * np.pi * signal)
    data = make_container(
        np.column_stack((signal, noise, target)),
        ["signal", "noise", "confidence"],
    )
    selector = feature_selection_module.SplineGroupLassoFeatureSelector(
        alpha=0.0001,
        max_iter=1,
        tol=1e-20,
    )
    logger = RecordingLogger()

    selected, _ = selector.select_features(
        data,
        min_samples=20,
        logger=logger,
    )

    assert selected
    assert len(logger.warnings) == 1
    assert "did not converge" in logger.warnings[0]
    assert "using its current coefficients" in logger.warnings[0]


def test_custom_model_uses_the_shared_feature_elimination_workflow():
    class NonlinearModel:
        def fit(self, x, y):
            self.feature_importances_ = np.ones(x.shape[1])
            return self

        def predict(self, x):
            return np.zeros(len(x))

    class NonlinearFeatureSelector(feature_selection_module.FeatureSelector):
        def __init__(self):
            super().__init__(model_class=NonlinearModel)

        def calculate_feature_weights(self, model, features, feature_labels):
            return model.feature_importances_ * np.ptp(features, axis=0)

    values = np.arange(30, dtype=float)
    data = make_container(
        np.column_stack((values, values[::-1], np.zeros_like(values))),
        ["first", "second", "confidence"],
    )

    selected, weights = NonlinearFeatureSelector().select_features(
        data,
        min_samples=2,
    )

    assert len(selected) == 1
    assert set(weights) == {"first", "second"}
    assert all(weight > 0.0 for weight in weights.values())


@pytest.mark.parametrize(
    ("coefficients", "all_close"),
    [
        ((1.0, 0.0, 0.0), False),
        ((0.0, 0.0, 0.0), True),
    ],
)
def test_selector_prunes_near_zero_coefficients_after_initial_fit(
    monkeypatch, coefficients, all_close
):
    class ControlledLasso:
        def __init__(self, alpha, max_iter):
            self.alpha = alpha

        def fit(self, x, y):
            self.coef_ = np.asarray(coefficients[: x.shape[1]])
            return self

        def predict(self, x):
            return np.zeros(len(x))

    monkeypatch.setattr(feature_selection_module, "Lasso", ControlledLasso)
    values = np.arange(30, dtype=float)
    data = make_container(
        np.column_stack(
            (values, values * 2.0, values * -1.0, np.zeros_like(values))
        ),
        ["signal", "noise_a", "noise_b", "confidence"],
    )
    logger = RecordingLogger()

    selected = select_features(
        data,
        min_samples=2,
        random_seed=0,
        logger=logger,
    )

    assert selected == ["signal"]
    assert len(logger.messages) == 1
    diagnostic = logger.messages[0]
    table_rows = [
        line
        for line in diagnostic.splitlines()
        if line.startswith("DEBUG -  ")
    ]
    assert "(initial full set) | 0 | best (initial)" in table_rows[0]
    assert "near-zero weights: noise_a (weight=0)" in table_rows[1]
    assert "noise_b (weight=0)" in table_rows[1]
    assert "|        1 |" in table_rows[1]
    assert (
        "because all weights are close to zero" in diagnostic
    ) is all_close


def test_range_importance_keeps_rare_but_predictive_feature():
    rare_signal = np.concatenate((np.zeros(180), np.ones(20)))
    small_signal = np.linspace(-1.0, 1.0, len(rare_signal))
    target = 5.0 * rare_signal
    data = make_container(
        np.column_stack((rare_signal, small_signal, target)),
        ["rare_signal", "small_signal", "confidence"],
    )
    logger = RecordingLogger()

    selected = select_features(
        data,
        alpha=0.001,
        validation_split=0.2,
        min_samples=20,
        random_seed=0,
        logger=logger,
    )

    interquartile_range = (
        np.percentile(rare_signal, 75) - np.percentile(rare_signal, 25)
    )
    assert interquartile_range == 0.0
    assert "rare_signal" in selected
    assert any(
        "Feature selection table" in message for message in logger.messages
    )
    assert any(
        "small_signal (weight=" in message
        for message in logger.messages
    )
    assert not any(
        "rare_signal (weight=" in message for message in logger.messages
    )


def test_selector_keeps_subset_with_best_error_not_smallest_within_tolerance(
    monkeypatch,
):
    class ControlledLasso:
        def __init__(self, alpha, max_iter):
            self.alpha = alpha

        def fit(self, x, y):
            self.coef_ = np.array([10.0, 0.1])[: x.shape[1]]
            return self

        def predict(self, x):
            mse = 1.0 if x.shape[1] == 2 else 1.05
            return np.full(len(x), np.sqrt(mse))

    monkeypatch.setattr(feature_selection_module, "Lasso", ControlledLasso)
    values = np.arange(40, dtype=float)
    data = make_container(
        np.column_stack((values, values[::-1], np.zeros_like(values))),
        ["strong", "weak", "confidence"],
    )
    logger = RecordingLogger()

    selected = select_features(
        data,
        error_tolerance=0.1,
        min_samples=2,
        random_seed=0,
        logger=logger,
    )

    assert selected == ["strong", "weak"]
    assert any(
        "within tolerance; keep best" in message
        for message in logger.messages
    )


def test_selector_prefers_smaller_subset_for_close_validation_errors(
    monkeypatch,
):
    class ControlledLasso:
        def __init__(self, alpha, max_iter):
            self.alpha = alpha

        def fit(self, x, y):
            self.coef_ = np.array([10.0, 0.1])[: x.shape[1]]
            return self

        def predict(self, x):
            mse = 1.0 if x.shape[1] == 2 else 1.000001
            return np.full(len(x), np.sqrt(mse))

    monkeypatch.setattr(feature_selection_module, "Lasso", ControlledLasso)
    values = np.arange(40, dtype=float)
    data = make_container(
        np.column_stack((values, values[::-1], np.zeros_like(values))),
        ["strong", "weak", "confidence"],
    )
    logger = RecordingLogger()

    selected = select_features(
        data,
        error_tolerance=0.0,
        min_samples=2,
        random_seed=0,
        logger=logger,
    )

    assert selected == ["strong"]
    assert len(logger.messages) == 1
    assert "\nDEBUG - Feature selection table:" in logger.messages[0]
    assert any(
        "close error; prefer smaller subset" in message
        for message in logger.messages
    )


def test_selector_chooses_next_best_subset_when_best_is_recently_failed(
    monkeypatch,
):
    class ControlledLasso:
        def __init__(self, alpha, max_iter):
            self.alpha = alpha

        def fit(self, x, y):
            self.coef_ = np.array([3.0, 2.0, 1.0])[: x.shape[1]]
            return self

        def predict(self, x):
            mse = {3: 1.0, 2: 1.01, 1: 1.1}[x.shape[1]]
            return np.full(len(x), np.sqrt(mse))

    monkeypatch.setattr(feature_selection_module, "Lasso", ControlledLasso)
    values = np.arange(40, dtype=float)
    data = make_container(
        np.column_stack(
            (values, values[::-1], np.roll(values, 2), np.zeros_like(values))
        ),
        ["a", "b", "c", "confidence"],
    )

    selected = select_features(
        data,
        error_tolerance=0.2,
        min_samples=2,
        excluded_feature_sets=[["a", "b", "c"]],
    )

    assert selected == ["a", "b"]


def test_selector_falls_back_when_all_eligible_sets_are_recent_failures(
    monkeypatch,
):
    class ControlledLasso:
        def __init__(self, alpha, max_iter):
            self.alpha = alpha

        def fit(self, x, y):
            self.coef_ = np.array([10.0, 0.1])[: x.shape[1]]
            return self

        def predict(self, x):
            mse = 1.0 if x.shape[1] == 2 else 1.05
            return np.full(len(x), np.sqrt(mse))

    monkeypatch.setattr(feature_selection_module, "Lasso", ControlledLasso)
    values = np.arange(40, dtype=float)
    data = make_container(
        np.column_stack((values, values[::-1], np.zeros_like(values))),
        ["strong", "weak", "confidence"],
    )
    logger = RecordingLogger()

    selected = select_features(
        data,
        error_tolerance=0.1,
        min_samples=2,
        excluded_feature_sets=[["strong", "weak"], ["strong"]],
        logger=logger,
    )

    assert selected == ["strong", "weak"]
    assert any(
        "all eligible subsets were recent failures" in message
        for message in logger.messages
    )


@pytest.mark.parametrize(
    ("challenger_mse", "expected"),
    [(0.70, ["b"]), (0.74, ["a"])],
)
def test_selector_keeps_incumbent_unless_challenger_exceeds_margin(
    monkeypatch, challenger_mse, expected
):
    class ControlledLasso:
        def __init__(self, alpha, max_iter):
            self.alpha = alpha

        def fit(self, x, y):
            self.coef_ = np.array([0.1, 10.0])[: x.shape[1]]
            return self

        def predict(self, x):
            if x.shape[1] == 2:
                mse = 0.8
            elif np.mean(x) > 50.0:
                mse = challenger_mse
            else:
                mse = 0.76
            return np.full(len(x), np.sqrt(mse))

    monkeypatch.setattr(feature_selection_module, "Lasso", ControlledLasso)
    values = np.arange(40, dtype=float)
    data = make_container(
        np.column_stack((values, values + 100.0, np.zeros_like(values))),
        ["a", "b", "confidence"],
    )

    selected = select_features(
        data,
        error_tolerance=0.1,
        min_samples=2,
        preferred_feature_labels=["a"],
        preferred_improvement_margin=0.05,
    )

    assert selected == expected


def test_failed_feature_set_buffer_keeps_two_recent_unique_sets():
    failed_sets = []
    for labels in (["a"], ["b"], ["c"], ["b"]):
        failed_sets = feature_selection_module.remember_failed_feature_set(
            failed_sets,
            labels,
        )

    assert failed_sets == [["c"], ["b"]]


def test_selector_rejects_data_without_distinct_feature_rows():
    data = make_container(
        [[1.0, 0.0], [1.0, 1.0], [1.0, 0.0]],
        ["feature", "confidence"],
    )

    with pytest.raises(FeatureSelectionNotReady, match="distinct feature rows"):
        select_features(data, min_samples=2)


def test_active_projection_keeps_full_data_and_projects_future_queries():
    space = ExactClosestPointBasedSpace(ident="projection_test")
    first = make_container([[0.0, 0.0]], ["x", "y"], "first")
    space.add_point(first, np.array([1.0]))

    space.set_feature_labels(["x"])

    query = make_container([[0.0, 99.0]], ["x", "y"], "query")
    assert space.get_probability(query).tolist() == [1.0]
    assert space.members.shape == (1, 1)
    assert space.data_container.feature_labels == ["x", "y", "confidence"]

    second = make_container([[2.0, 3.0]], ["x", "y"], "second")
    space.add_point(second, np.array([1.0]))
    assert space.data_container.size == 2
    assert space.data_container.read_numpy()[0][1].tolist() == [2.0, 3.0, 1.0]


def test_ann_reconfiguration_reuses_cached_model(monkeypatch):
    monkeypatch.setattr(ANNSpace, "_train", lambda self, *args, **kwargs: None)
    space = ANNSpace(
        ident="ann_selection_test",
        device="cpu",
        hidden_layers=[4],
        min_warmup_samples=4,
        min_samples_per_class=2,
        sampled_points=8,
        bootstrap_updates=1,
        backup_space=None,
        feature_model_cache_size=2,
    )
    space.add_point(
        make_container([[0.0, 0.0], [0.1, 0.2]], ["x", "y"], "positive"),
        np.ones(2),
    )
    space.add_point(
        make_container([[1.0, 1.0], [0.9, 0.8]], ["x", "y"], "negative"),
        -np.ones(2),
    )
    original_model = space.model
    assert space.configured

    space.set_feature_labels(["x"], validation_split=0.25)
    assert space.input_length == 1
    assert space.model is not original_model

    space.set_feature_labels(["x", "y"], validation_split=0.25)
    assert space.input_length == 2
    assert space.model is original_model
    assert space.data_container.feature_labels == ["x", "y", "confidence"]


def test_svm_is_refitted_for_active_feature_projection():
    space = SVMSpace(ident="svm_selection_test", kernel="linear")
    positive = [[0.0, 0.0], [0.1, 0.2], [0.2, 0.1]]
    negative = [[1.0, 1.0], [0.9, 0.8], [0.8, 0.9]]
    for row in positive:
        space.add_point(make_container([row], ["x", "y"]), np.array([1.0]))
    for row in negative:
        space.add_point(make_container([row], ["x", "y"]), np.array([-1.0]))

    space.set_feature_labels(["x"])
    assert space.model.n_features_in_ == 1

    space.set_feature_labels(["x", "y"])
    assert space.model.n_features_in_ == 2


@pytest.fixture
def make_feature_node(ros_context):
    nodes = []

    def factory(cls, **params):
        node = cls(**params)
        nodes.append(node)
        return node

    yield factory
    for node in nodes:
        node.destroy_node()


def test_pnode_reselects_after_confidence_crosses_bands_in_either_direction(
    make_feature_node, monkeypatch
):
    calls = []

    def fake_select(selector, data, **kwargs):
        calls.append(kwargs)
        return ["x"], {"x": 1.0}

    monkeypatch.setattr(
        feature_selection_module.LassoFeatureSelector,
        "select_features",
        fake_select,
    )
    node = make_feature_node(
        PNodeFeatureSelection,
        name="feature_pnode_test",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        history_size=20,
        feature_selection_min_samples=2,
        feature_selector_parameters={"alpha": 0.03, "max_iter": 500},
    )
    assert node.feature_selector.alpha == pytest.approx(0.03)
    assert node.feature_selector.max_iter == 500
    assert (
        node.get_duplicate_parameters()["feature_selector_class"]
        == "cognitive_nodes.feature_selection.LassoFeatureSelector"
    )

    for value in range(4):
        node.add_points(
            make_container([[value, value * 0.1]], ["x", "y"], "positive"),
            np.array([1.0]),
        )

    node.success_rate = 0.5
    node._update_feature_selection()
    assert len(calls) == 1
    assert calls[0]["excluded_feature_sets"] == []
    assert calls[0]["preferred_feature_labels"] is None
    assert node.space.feature_labels == ["x"]
    assert node.feature_selection_weights == {"x": 1.0}
    assert node._feature_selection_reference_confidence == pytest.approx(0.5)
    duplicate_parameters = node.get_duplicate_parameters()
    assert duplicate_parameters["feature_selection_features"] == ["x"]
    assert duplicate_parameters["space_parameters"]["active_feature_labels"] == ["x"]

    node.success_rate = 0.624
    node._update_feature_selection()
    assert len(calls) == 1

    node.success_rate = 0.625
    node._update_feature_selection()
    assert len(calls) == 2
    assert calls[1]["preferred_feature_labels"] == ["x"]
    assert calls[1]["preferred_improvement_margin"] == pytest.approx(0.05)
    assert node._feature_selection_reference_confidence == pytest.approx(0.625)
    assert node.space.feature_labels == ["x"]

    node.success_rate = 0.47
    node._update_feature_selection()
    assert len(calls) == 2

    node.success_rate = 0.46
    node._update_feature_selection()
    assert len(calls) == 3
    assert calls[2]["excluded_feature_sets"] == [["x"]]
    assert node.feature_selection_failed_sets == [["x"]]
    duplicate_parameters = node.get_duplicate_parameters()
    assert duplicate_parameters["feature_selection_failed_sets"] == []
    assert node._feature_selection_reference_confidence == pytest.approx(0.46)

    node._update_feature_selection()
    assert len(calls) == 3

    node.success_rate = 0.04
    node._update_feature_selection()
    assert node.space.feature_labels == ["x", "y"]
    assert node.space.data_container.size == 4
    assert node.space.data_container.feature_labels == ["x", "y", "confidence"]
    duplicate_parameters = node.get_duplicate_parameters()
    assert duplicate_parameters["feature_selection_features"] is None
    assert duplicate_parameters["feature_selection_reference_confidence"] is None
    assert duplicate_parameters["space_parameters"]["active_feature_labels"] == [
        "x",
        "y",
    ]


def test_pnode_can_reselect_when_band_crossing_adds_or_removes_features(
    make_feature_node, monkeypatch
):
    results = [["x"], ["x", "y"], ["x"]]
    calls = []

    def fake_select(selector, data, **kwargs):
        calls.append(data.size)
        selected = results[len(calls) - 1]
        return selected, {label: 1.0 for label in selected}

    monkeypatch.setattr(
        feature_selection_module.LassoFeatureSelector,
        "select_features",
        fake_select,
    )
    node = make_feature_node(
        PNodeFeatureSelection,
        name="feature_pnode_rearm_test",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        history_size=20,
        feature_selection_min_samples=2,
    )

    for value in range(4):
        node.add_points(
            make_container([[value, value * 0.1]], ["x", "y"], "positive"),
            np.array([1.0]),
        )

    node.success_rate = 0.5
    node._update_feature_selection()
    node.success_rate = 0.63
    node._update_feature_selection()
    assert len(calls) == 2
    assert node.space.feature_labels == ["x", "y"]
    assert node._feature_selection_has_run is True
    assert node._feature_selection_reference_confidence == pytest.approx(0.63)

    node.success_rate = 0.8
    node._update_feature_selection()
    duplicate_parameters = node.get_duplicate_parameters()
    assert len(calls) == 3
    assert node.space.feature_labels == ["x"]
    assert node._feature_selection_has_run is True
    assert duplicate_parameters["feature_selection_features"] == ["x"]


def test_pnode_stagnation_reselects_as_decline_below_min_confidence(
    make_feature_node, monkeypatch
):
    calls = []

    def fake_select(selector, data, **kwargs):
        calls.append(kwargs)
        return ["x"], {"x": 1.0}

    monkeypatch.setattr(
        feature_selection_module.LassoFeatureSelector,
        "select_features",
        fake_select,
    )
    node = make_feature_node(
        PNodeFeatureSelection,
        name="feature_pnode_stagnation_test",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        history_size=20,
        feature_selection_min_samples=2,
        feature_selection_stagnation_window=3,
    )
    for value in range(4):
        node.add_points(
            make_container([[value, value * 0.1]], ["x", "y"], "positive"),
            np.array([1.0]),
        )

    node.success_rate = 0.5
    node._update_feature_selection()
    assert node.min_confidence == pytest.approx(0.84)
    for _ in range(2):
        node._update_feature_selection()
    assert len(calls) == 1

    node._update_feature_selection()

    assert len(calls) == 2
    assert calls[1]["excluded_feature_sets"] == [["x"]]
    assert node.feature_selection_failed_sets == [["x"]]
    assert node.feature_selection_stagnation_count == 0
    assert (
        node.get_duplicate_parameters()["feature_selection_stagnation_count"] == 0
    )


def test_goal_reselects_after_confidence_crosses_bands_in_either_direction(
    make_feature_node, monkeypatch
):
    calls = []

    def fake_select(selector, data, **kwargs):
        calls.append(kwargs)
        return ["x"], {"x": 1.0}

    monkeypatch.setattr(
        feature_selection_module.LassoFeatureSelector,
        "select_features",
        fake_select,
    )
    goal = make_feature_node(
        GoalLearnedSpaceFeatureSelection,
        name="feature_goal_test",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        history_size=4,
        min_confidence=0.4,
        feature_selection_min_samples=2,
    )

    assert goal.feature_selection_trigger == pytest.approx(0.2)
    for value in range(4):
        goal._add_points(
            make_container([[value, value * 0.1]], ["x", "y"], "goal_state"),
            np.array([1.0]),
        )

    goal.confidence = 0.2
    goal._update_feature_selection()
    assert len(calls) == 1
    assert calls[0]["excluded_feature_sets"] == []
    assert goal.space.feature_labels == ["x"]
    assert goal._feature_selection_reference_confidence == pytest.approx(0.2)

    goal.confidence = 0.249
    goal._update_feature_selection()
    assert len(calls) == 1

    goal.confidence = 0.251
    goal._update_feature_selection()
    assert len(calls) == 2
    assert calls[1]["preferred_feature_labels"] == ["x"]
    assert goal._feature_selection_reference_confidence == pytest.approx(0.251)

    goal.confidence = 0.19
    goal._update_feature_selection()
    assert len(calls) == 2

    goal.confidence = 0.18
    goal._update_feature_selection()
    assert len(calls) == 3
    assert calls[2]["excluded_feature_sets"] == [["x"]]
    assert goal.feature_selection_failed_sets == [["x"]]
    duplicate_parameters = goal.get_duplicate_parameters()
    assert duplicate_parameters["feature_selection_failed_sets"] == []
    assert goal._feature_selection_reference_confidence == pytest.approx(0.18)

    goal.confidence = 0.019
    goal._update_feature_selection()
    assert goal.space.feature_labels == ["x", "y"]
    assert goal._feature_selection_reference_confidence is None


def test_goal_stagnation_reselects_as_decline_below_min_confidence(
    make_feature_node, monkeypatch
):
    calls = []

    def fake_select(selector, data, **kwargs):
        calls.append(kwargs)
        return ["x"], {"x": 1.0}

    monkeypatch.setattr(
        feature_selection_module.LassoFeatureSelector,
        "select_features",
        fake_select,
    )
    goal = make_feature_node(
        GoalLearnedSpaceFeatureSelection,
        name="feature_goal_stagnation_test",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        history_size=20,
        min_confidence=0.8,
        feature_selection_min_samples=2,
        feature_selection_stagnation_window=3,
    )
    for value in range(4):
        goal._add_points(
            make_container([[value, value * 0.1]], ["x", "y"], "goal_state"),
            np.array([1.0]),
        )

    goal.confidence = goal.feature_selection_trigger
    goal._update_feature_selection()
    for _ in range(2):
        goal._update_feature_selection()
    assert len(calls) == 1

    goal._update_feature_selection()

    assert len(calls) == 2
    assert calls[1]["excluded_feature_sets"] == [["x"]]
    assert goal.feature_selection_failed_sets == [["x"]]
    assert goal.feature_selection_stagnation_count == 0


@pytest.mark.parametrize(
    "node_class, trigger, confidence_attribute",
    [
        (PNodeFeatureSelection, 0.5, "success_rate"),
        (GoalLearnedSpaceFeatureSelection, 0.2, "confidence"),
    ],
)
def test_duplicate_restarts_feature_selection_from_inherited_labels(
    make_feature_node,
    monkeypatch,
    node_class,
    trigger,
    confidence_attribute,
):
    calls = []

    def fake_select(selector, data, **kwargs):
        calls.append(kwargs)
        return ["x"], {"x": 1.0}

    monkeypatch.setattr(
        feature_selection_module.LassoFeatureSelector,
        "select_features",
        fake_select,
    )
    source = make_feature_node(
        node_class,
        name=f"feature_{confidence_attribute}_source",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        space_parameters={"active_feature_labels": ["x"]},
        feature_selection_features=["x"],
        feature_selection_reference_confidence=0.9,
        feature_selection_failed_sets=[["y"]],
        feature_selection_stagnation_count=2,
        feature_selection_trigger=trigger,
        feature_selection_min_samples=2,
        min_confidence=0.4,
    )

    duplicate_parameters = source.get_duplicate_parameters()
    assert duplicate_parameters["feature_selection_features"] == ["x"]
    assert duplicate_parameters["space_parameters"]["active_feature_labels"] == [
        "x"
    ]
    assert duplicate_parameters["feature_selection_reference_confidence"] is None
    assert duplicate_parameters["feature_selection_failed_sets"] == []
    assert duplicate_parameters["feature_selection_stagnation_count"] == 0

    duplicate_parameters["name"] = f"feature_{confidence_attribute}_duplicate"
    duplicate = make_feature_node(node_class, **duplicate_parameters)
    duplicate.space.add_point(
        make_container(
            [[0.0, 0.0], [1.0, 0.1], [2.0, 0.2], [3.0, 0.3]],
            ["x", "y"],
            "duplicate_data",
        ),
        np.array([1.0, -1.0, 1.0, -1.0]),
    )

    setattr(duplicate, confidence_attribute, trigger * 0.01)
    duplicate._update_feature_selection()
    assert calls == []
    assert duplicate.space.feature_labels == ["x"]
    assert duplicate._feature_selection_reference_confidence is None

    setattr(duplicate, confidence_attribute, trigger)
    duplicate._update_feature_selection()
    assert len(calls) == 1
    assert calls[0]["preferred_feature_labels"] == ["x"]
    assert calls[0]["excluded_feature_sets"] == []
    assert duplicate._feature_selection_reference_confidence == pytest.approx(
        trigger
    )
