"""Tests for optional LASSO feature selection and active space projections."""

import numpy as np
import pytest

from core.container import Container
from cognitive_nodes import goal as goal_module
from cognitive_nodes import pnode as pnode_module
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

    def info(self, message):
        self.messages.append(message)


def test_selector_removes_irrelevant_feature_with_duplicate_rows_grouped():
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

    assert selected == ["signal"]
    assert any("Eliminating feature 'noise'" in message for message in logger.messages)
    assert any(
        "Selected labels: ['signal']" in message for message in logger.messages
    )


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

    def fake_select(data, **kwargs):
        calls.append(data.size)
        return ["x"]

    monkeypatch.setattr(pnode_module, "select_features", fake_select)
    node = make_feature_node(
        PNodeFeatureSelection,
        name="feature_pnode_test",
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
    assert len(calls) == 1
    assert node.space.feature_labels == ["x"]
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
    assert node._feature_selection_reference_confidence == pytest.approx(0.625)
    assert node.space.feature_labels == ["x"]

    node.success_rate = 0.47
    node._update_feature_selection()
    assert len(calls) == 2

    node.success_rate = 0.46
    node._update_feature_selection()
    assert len(calls) == 3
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

    def fake_select(data, **kwargs):
        calls.append(data.size)
        return results[len(calls) - 1]

    monkeypatch.setattr(pnode_module, "select_features", fake_select)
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


def test_goal_reselects_after_confidence_crosses_bands_in_either_direction(
    make_feature_node, monkeypatch
):
    calls = []

    def fake_select(data, **kwargs):
        calls.append(data.size)
        return ["x"]

    monkeypatch.setattr(goal_module, "select_features", fake_select)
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
    assert goal.space.feature_labels == ["x"]
    assert goal._feature_selection_reference_confidence == pytest.approx(0.2)

    goal.confidence = 0.249
    goal._update_feature_selection()
    assert len(calls) == 1

    goal.confidence = 0.251
    goal._update_feature_selection()
    assert len(calls) == 2
    assert goal._feature_selection_reference_confidence == pytest.approx(0.251)

    goal.confidence = 0.19
    goal._update_feature_selection()
    assert len(calls) == 2

    goal.confidence = 0.18
    goal._update_feature_selection()
    assert len(calls) == 3
    assert goal._feature_selection_reference_confidence == pytest.approx(0.18)

    goal.confidence = 0.019
    goal._update_feature_selection()
    assert goal.space.feature_labels == ["x", "y"]
    assert goal._feature_selection_reference_confidence is None
