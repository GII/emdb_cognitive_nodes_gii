"""
Requirement tests of the deliberative models (specification sections 3.8, 3.9 and 3.13):
UM-1, UM-2, WM-3 and LRN-2.

World models and utility models are ROS nodes. They are built for real with the ``ros_context`` fixture
and their methods are called directly, without spinning. The utility models create a ``Deliberation``
process (another node, with its own thread, that waits for the LTM): the ``no_deliberation`` fixture
replaces it with a mock, so the models can be built without a running graph. Networks are tiny and
seeded, and the tests check behaviour, not exact numbers.
"""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch.nn as nn

from cognitive_node_interfaces.msg import SuccessRate
from cognitive_node_interfaces.srv import AddTrace
from core.container import Container
from cognitive_nodes import utility_model
from cognitive_nodes.deliberative_model import ANNLearner, DeliberativeModel, Evaluator, Learner
from cognitive_nodes.episode import Episode, episode_obj_to_msg
from cognitive_nodes.episodic_buffer import EpisodicBuffer, TraceBuffer
from cognitive_nodes.utility_model import HardCodedUtilityModel, LearnedUtilityModel, UtilityModel
from cognitive_nodes.world_model import EvaluatorWorldModel, WorldModel, WorldModelLearned

SEED = 7
CONTROL = {
    "episodes_topic": "test_req_deliberative/episodes",
    "episodes_msg": "core_interfaces.msg.Container",
}


# ---------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------


def make_container(name, container_type, labels, rows, t0=0.0):
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    container = Container(name, len(rows), container_type, labels=list(labels))
    container.push(rows, timestamps=np.arange(len(rows), dtype=float) + t0)
    return container


def transition(old_x, action, new_x, rewards=None, parent_policy="some_skill", t=0.0):
    """One-row episode of a 1-D world: perception ``x`` and action ``a``."""
    episode = Episode(
        old_perception=make_container("p", "perception", ["x"], [[old_x]], t),
        action=make_container("a", "action", ["a"], [[action]], t),
        perception=make_container("p", "perception", ["x"], [[new_x]], t),
        parent_policy=parent_policy,
    )
    if rewards is not None:
        episode.update_reward(rewards, t)
    return episode


def states(xs):
    """Episode with one row per state ``x`` (what the deliberation asks the utility model to evaluate)."""
    return Episode(perception=make_container("p", "perception", ["x"], [[x] for x in xs]))


def dynamics(x, a):
    """Learnable dynamics of the 1-D world."""
    return 0.5 * x + 0.5 * a


def world_samples(n, seed=SEED):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    a = rng.uniform(0.0, 1.0, n)
    return x, a, dynamics(x, a)


class AdditiveLearner(Learner):
    """Hand-coded learner with the exact dynamics of the 1-D world: x' = 0.5 * x + 0.5 * a."""

    def __init__(self, node, buffer, bias=0.0):
        super().__init__(node, buffer)
        self.configured = True
        self.bias = bias
        self.trained = 0

    def train(self, *args, **kwargs):
        self.trained += 1

    def call(self, x):
        x = x[0] if isinstance(x, tuple) else x
        return dynamics(x[:, [0]], x[:, [1]]) + self.bias

    def evaluate(self, x, y):
        return float(np.mean(np.abs(self.call(x) - y)))


def wait_until(condition, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@pytest.fixture
def no_deliberation(monkeypatch):
    """Replace the Deliberation process of the utility models with a mock (it needs a running LTM)."""
    monkeypatch.setattr(utility_model, "Deliberation", MagicMock(name="Deliberation"))
    monkeypatch.setattr(utility_model.UtilityModel, "spin_deliberation", lambda self: None)


@pytest.fixture
def nodes(ros_context):
    """Destroy, at the end of the test, the nodes that it creates."""
    created = []
    yield created
    for node in created:
        node.destroy_node()


def make_learned_um(nodes, name, **params):
    settings = dict(
        trace_length=6, min_traces=1, train_every=1, train_traces=5, max_traces=50, validation_split=0.0,
        hidden_layers=[16], epochs=80, batch_size=8, learning_rate=0.01, random_seed=SEED, Control=CONTROL,
    )
    settings.update(params)
    um = LearnedUtilityModel(name=name, **settings)
    um.deliberation = MagicMock(name="deliberation")
    um.deliberation.get_linked_goals.return_value = ["goal_a"]
    nodes.append(um)
    return um


def make_learned_wm(nodes, name, learner_params=None, **params):
    settings = dict(
        episodes_topic="test_req_deliberative/wm_episodes", main_size=20, secondary_size=5, train_sample=20,
        train_split=1.0, validation_split=0.0, random_seed=SEED,
        learner_params=dict(hidden_layers=[16], epochs=60, batch_size=8, learning_rate=0.01),
    )
    if learner_params is not None:
        settings["learner_params"] = learner_params
    settings.update(params)
    wm = WorldModelLearned(name=name, **settings)
    wm.confidence_evaluator.prediction_error_publisher = MagicMock(name="prediction_error_publisher")
    nodes.append(wm)
    return wm


def feed_world_model(wm, n, seed=SEED):
    for i, (x, a, y) in enumerate(zip(*world_samples(n, seed))):
        wm.episode_callback(episode_obj_to_msg(transition(x, a, y, t=float(i))))


def goal_trace(um_or_buffer, xs, goal="goal_a", reward=1.0, parent_policy="some_skill"):
    """Feed a trace that moves along ``xs`` and reaches the goal at the last state."""
    add = um_or_buffer.process_episode if hasattr(um_or_buffer, "process_episode") else None
    for i, x in enumerate(xs):
        last = i == len(xs) - 1
        rewards = {goal: reward if last else 0.0}
        episode = transition(xs[i - 1] if i else x, 0.5, x, rewards, parent_policy, float(i))
        if add is not None:
            add(episode_obj_to_msg(episode))
        else:
            um_or_buffer.add_episode(episode, reward if last else 0.0)


def hard_coded_state(in_left_hand, box_angle, ball_angle, left_to_ball, right_to_ball, ball_to_box):
    """Perception in the dictionary format that HardCodedUtilityModel.predict reads (angles 0 rad)."""
    def dist(d):
        return [{"distance": d, "angle_sin": 0.5, "angle_cos": 1.0}]
    return SimpleNamespace(perception={
        "dist_left_arm_ball": dist(0.0 if in_left_hand else left_to_ball),
        "dist_right_arm_ball": dist(right_to_ball),
        "dist_ball_box": dist(ball_to_box),
        "box_angle": [{"data": box_angle}],
        "ball_angle": [{"data": ball_angle}],
    })


# ---------------------------------------------------------------------------------------------------------
# UM-1: a utility model provides a continuous estimate of how close a state is to achieving a goal.
# Utility models can be learned or hand-coded.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("UM-1")
def test_base_utility_model_gives_one_utility_per_evaluated_state(nodes, no_deliberation):
    um = UtilityModel(name="um1_base", Control=CONTROL)
    nodes.append(um)
    candidates = states([0.0, 0.4, 0.9])
    um.episodic_buffer.configure_labels(candidates)  # done by the deliberation before predicting

    utilities = um.predict(candidates)

    assert np.asarray(utilities, dtype=float).shape == (3,)
    assert np.all(np.isfinite(utilities))


@pytest.mark.req("UM-1")
def test_hand_coded_utility_ranks_states_by_closeness_to_the_goal(nodes, no_deliberation):
    um = HardCodedUtilityModel(name="um1_hard_coded", Control=CONTROL)
    nodes.append(um)
    # The heuristic reads perceptions in dictionary format: plain objects with a ``perception`` dict are used
    ball_in_hand_box_same_side = hard_coded_state(True, 0.2, 0.2, 0.0, 0.7, 0.1)
    ball_in_hand_box_other_side = hard_coded_state(True, 0.8, 0.2, 0.0, 0.3, 0.6)
    ball_far_from_the_hands = hard_coded_state(False, 0.2, 0.2, 0.6, 0.8, 0.7)

    utilities = um.predict([ball_far_from_the_hands, ball_in_hand_box_other_side, ball_in_hand_box_same_side])

    assert np.all((utilities >= 0.0) & (utilities <= 1.0))
    assert utilities[2] > utilities[1] > utilities[0]  # graded: closer to the goal, higher utility
    assert 0.0 < utilities[1] < 1.0  # not a binary reached / not reached signal


@pytest.mark.req("UM-1")
@pytest.mark.xfail(
    strict=True, raises=TypeError,
    reason="Known defect: tareas_pendientes.md §1 #26: HardCodedUtilityModel.predict iterates over the episodes and "
           "reads dictionary perceptions, but the deliberation passes one Episode of Containers",
)
def test_hand_coded_utility_evaluates_the_episode_that_the_deliberation_passes(nodes, no_deliberation):
    um = HardCodedUtilityModel(name="um1_hard_coded_episode", Control=CONTROL)
    nodes.append(um)
    labels = ["dist_left_arm_ball", "dist_right_arm_ball", "dist_ball_box", "box_angle", "ball_angle"]
    candidates = Episode(perception=make_container("p", "perception", labels, [[0.0, 0.7, 0.1, 0.2, 0.2],
                                                                               [0.6, 0.8, 0.7, 0.2, 0.2]]))

    utilities = um.predict(candidates)  # Deliberation.predict_utilities calls node.predict(Episode)

    assert len(utilities) == 2


@pytest.mark.req("UM-1")
def test_learned_utility_model_uses_a_constant_utility_until_it_is_trained(nodes, no_deliberation):
    um = make_learned_um(nodes, "um1_untrained")
    candidates = states([0.0, 0.5, 1.0])
    um.episodic_buffer.configure_labels(candidates)

    utilities = um.predict(candidates)

    assert not um.learner.configured
    assert np.asarray(utilities).tolist() == [1.0, 1.0, 1.0]


@pytest.mark.req("UM-1")
def test_learned_utility_grows_as_the_state_gets_closer_to_the_goal(nodes, no_deliberation):
    um = make_learned_um(nodes, "um1_learned")
    for _ in range(8):
        goal_trace(um.episodic_buffer, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    um.train_step()

    utilities = np.asarray(um.predict(states([0.0, 0.5, 1.0]))).reshape(-1)

    assert um.learner.configured
    assert np.all((utilities >= 0.0) & (utilities <= 1.0))
    assert utilities[0] < utilities[1] < utilities[2]


# ---------------------------------------------------------------------------------------------------------
# UM-2: the learned utility model collects the traces of episodes that led to its goal and learns from them
# online, with configurable trace length and retraining frequency.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("UM-2")
def test_episodes_of_other_skills_form_a_trace_when_the_linked_goal_is_rewarded(nodes, no_deliberation):
    um = make_learned_um(nodes, "um2_collect")
    um.update_ltm_and_train = MagicMock(name="update_ltm_and_train")

    goal_trace(um, [0.1, 0.3, 0.5], parent_policy="random_policy")

    assert um.episodic_buffer.n_traces == 1
    assert len(um.episodic_buffer.traces_buffer.read_flattened(-1)) == 3
    assert um.episodic_buffer.main_size == 0  # a new trace starts
    assert wait_until(lambda: um.update_ltm_and_train.called)  # learning goes on in the background
    reward_list = um.update_ltm_and_train.call_args.args[0]
    assert reward_list == {"goal_a": 1.0}


@pytest.mark.req("UM-2")
def test_reward_of_a_goal_not_linked_to_the_model_does_not_close_a_trace(nodes, no_deliberation):
    um = make_learned_um(nodes, "um2_other_goal")
    um.update_ltm_and_train = MagicMock(name="update_ltm_and_train")

    goal_trace(um, [0.1, 0.3, 0.5], goal="goal_b")

    assert um.episodic_buffer.n_traces == 0
    assert um.episodic_buffer.main_size == 3  # the trace in progress goes on
    um.update_ltm_and_train.assert_not_called()


@pytest.mark.req("UM-2")
def test_own_episodes_are_left_to_deliberation_and_a_world_reset_discards_the_trace(nodes, no_deliberation):
    um = make_learned_um(nodes, "um2_filters")
    um.update_ltm_and_train = MagicMock(name="update_ltm_and_train")

    um.process_episode(episode_obj_to_msg(transition(0.1, 0.5, 0.2, {"goal_a": 0.0}, "other_skill")))
    um.process_episode(episode_obj_to_msg(transition(0.2, 0.5, 0.3, {"goal_a": 0.0}, um.name)))
    assert um.episodic_buffer.main_size == 1

    um.process_episode(episode_obj_to_msg(transition(0.3, 0.5, 0.4, {"goal_a": 0.0}, "reset_world")))
    assert um.episodic_buffer.main_size == 0
    assert um.episodic_buffer.n_traces == 0


@pytest.mark.req("UM-2")
def test_trace_length_bounds_the_episodes_kept_before_the_goal(nodes, no_deliberation):
    um = make_learned_um(nodes, "um2_trace_length", trace_length=4)
    um.update_ltm_and_train = MagicMock(name="update_ltm_and_train")

    goal_trace(um, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    trace = um.episodic_buffer.traces_buffer.read_flattened(-1)
    assert trace.sel(features="perception:x").values.tolist() == pytest.approx([0.3, 0.4, 0.5, 0.6])
    utilities = trace.sel(features="utility").values
    assert np.all(np.diff(utilities) > 0)  # the steps closer to the goal are worth more
    assert utilities[-1] == pytest.approx(1.0)


@pytest.mark.req("UM-2")
def test_trace_length_is_configurable(nodes, no_deliberation):
    short = make_learned_um(nodes, "um2_short", trace_length=3)
    long = make_learned_um(nodes, "um2_long", trace_length=9)
    for um in (short, long):
        um.episodic_buffer.add_episode(transition(0.0, 0.5, 0.1), 0.0)

    assert short.episodic_buffer.main_max_size == 3
    assert long.episodic_buffer.main_max_size == 9


@pytest.mark.req("UM-2")
def test_model_retrains_every_train_every_new_traces(nodes, no_deliberation):
    um = make_learned_um(nodes, "um2_frequency", train_every=2, epochs=2)
    um.learner.train = MagicMock(name="train", wraps=um.learner.train)
    calls = []
    for _ in range(4):
        goal_trace(um.episodic_buffer, [0.2, 0.6, 1.0])
        um.train_step()
        calls.append(um.learner.train.call_count)

    assert calls == [0, 1, 1, 2]
    assert um.episodic_buffer.new_traces == 0


@pytest.mark.req("UM-2")
def test_model_does_not_train_before_min_traces(nodes, no_deliberation):
    um = make_learned_um(nodes, "um2_min_traces", min_traces=3, epochs=2)
    um.learner.train = MagicMock(name="train", wraps=um.learner.train)
    calls = []
    for _ in range(3):
        goal_trace(um.episodic_buffer, [0.2, 0.6, 1.0])
        um.train_step()
        calls.append(um.learner.train.call_count)

    assert calls == [0, 0, 1]


@pytest.mark.req("UM-2")
def test_a_completed_trace_updates_the_ltm_and_trains_the_model_online(nodes, no_deliberation):
    um = make_learned_um(nodes, "um2_online", epochs=5)
    goal_trace(um.episodic_buffer, [0.2, 0.6, 1.0])

    um.update_ltm_and_train({"goal_a": 1.0}, um.deliberation.LTM_cache)

    update = um.deliberation.update_pnodes_reward_basis
    update.assert_called_once_with({"goal_a": 1.0}, um.deliberation.LTM_cache)
    assert um.learner.configured  # the model now predicts with what it has learned
    assert um.episodic_buffer.new_traces == 0


@pytest.mark.req("UM-2")
def test_add_trace_service_stores_a_complete_trace(nodes, no_deliberation):
    um = make_learned_um(nodes, "um2_add_trace")
    trace = states([0.1, 0.4, 0.8])
    request = AddTrace.Request(episodes=episode_obj_to_msg(trace), reward=1.0)

    response = um.add_trace_callback(request, AddTrace.Response())

    assert response.added
    assert um.episodic_buffer.n_traces == 1
    assert um.episodic_buffer.traces_buffer.read_flattened(-1).sel(features="utility").values[-1] == 1.0


# ---------------------------------------------------------------------------------------------------------
# WM-3: there is a base world model, for custom or hand-coded models, and a learnable world model based on a
# neural network that learns from the episodes produced during operation, with configurable topology and
# hyperparameters.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("WM-3")
def test_base_world_model_is_always_active_and_predicts_no_change(nodes):
    wm = WorldModel(name="wm3_base")
    nodes.append(wm)

    predicted = wm.predict(transition(0.3, 0.9, 0.7))

    assert wm.activation.activation == 1.0
    assert wm.metacognitive_params["confidence"] == 1.0
    assert predicted.perception.read().values.tolist() == [[0.3]]


@pytest.mark.req("WM-3")
def test_custom_world_model_derives_from_the_base_world_model(nodes):
    class AdditiveWorldModel(WorldModel):
        """Hand-coded world model of the 1-D world."""

        def predict(self, input_episodes):
            x = input_episodes.old_perception.read().values
            a = input_episodes.action.read().values
            perception = make_container("p", "perception", ["x"], dynamics(x, a))
            return Episode(perception=perception)

    wm = AdditiveWorldModel(name="wm3_custom")
    nodes.append(wm)

    predicted = wm.predict(transition(0.2, 0.6, 0.0))

    assert isinstance(wm, DeliberativeModel)
    assert predicted.perception.read().values.reshape(-1).tolist() == pytest.approx([0.4])


@pytest.mark.req("WM-3")
def test_learned_world_model_needs_the_episodes_topic(ros_context):
    with pytest.raises(ValueError):
        WorldModelLearned(name="wm3_no_topic", episodes_topic=None)


@pytest.mark.req("WM-3")
def test_learned_world_model_uses_a_neural_network_learner(nodes):
    wm = make_learned_wm(nodes, "wm3_ann")

    assert isinstance(wm.learner, ANNLearner)
    assert wm.episodic_buffer.inputs == ["old_perception", "action"]
    assert wm.episodic_buffer.outputs == ["perception"]


@pytest.mark.req("WM-3")
def test_learned_world_model_has_configurable_topology_and_hyperparameters(nodes):
    learner_params = dict(
        hidden_layers=[4, 3], hidden_activation="tanh", output_activation="linear", learning_rate=0.05,
        epochs=7, batch_size=5, loss_function=nn.L1Loss,
    )
    wm = make_learned_wm(nodes, "wm3_topology", learner_params=learner_params)

    wm.learner.configure_model(2, 1)

    layers = [type(layer) for layer in wm.learner.model.layers]
    hidden = [nn.LayerNorm, nn.Tanh, nn.Dropout]
    assert layers == [nn.Linear, *hidden, nn.Linear, *hidden, nn.Linear]
    sizes = [(m.in_features, m.out_features) for m in wm.learner.model.layers if isinstance(m, nn.Linear)]
    assert sizes == [(2, 4), (4, 3), (3, 1)]
    assert wm.learner.optimizer.param_groups[0]["lr"] == 0.05
    assert (wm.learner.epochs, wm.learner.batch_size) == (7, 5)
    assert isinstance(wm.learner.criterion, nn.L1Loss)


@pytest.mark.req("WM-3")
def test_neural_network_training_reduces_the_prediction_error():
    node = MagicMock(name="node", random_seed=SEED)
    learner = ANNLearner(node, None, hidden_layers=[16], epochs=60, batch_size=8, learning_rate=0.01)
    x, a, y = world_samples(64)
    inputs = np.column_stack([x, a])
    learner.configure_model(2, 1)

    error_before = learner.evaluate(inputs, y)
    learner.train(inputs, y, verbose=0)
    error_after = learner.evaluate(inputs, y)

    assert error_after < 0.5 * error_before


@pytest.mark.req("WM-3")
def test_learned_world_model_learns_from_the_episodes_it_receives(nodes):
    learner_params = dict(hidden_layers=[16], epochs=100, batch_size=8, learning_rate=0.01)
    wm = make_learned_wm(nodes, "wm3_learns", main_size=40, train_sample=40, learner_params=learner_params)
    x, a, y = world_samples(20, seed=SEED + 1)
    test_inputs = Episode(old_perception=make_container("p", "perception", ["x"], x[:, None]),
                          action=make_container("a", "action", ["a"], a[:, None]))

    feed_world_model(wm, 39)
    assert not wm.learner.configured  # it trains once the buffer is full
    feed_world_model(wm, 1, seed=SEED + 2)
    assert wm.learner.configured

    predicted = wm.predict(test_inputs).perception.read().values.reshape(-1)
    error_learned = np.mean(np.abs(predicted - y))
    error_no_change = np.mean(np.abs(x - y))  # what the base world model predicts
    assert len(predicted) == 20
    assert error_learned < 0.5 * error_no_change


@pytest.mark.req("WM-3")
@pytest.mark.parametrize("retrain, trainings", [(True, 2), (False, 1)])
def test_learned_world_model_retrains_with_new_episodes_only_if_configured(nodes, retrain, trainings):
    wm = make_learned_wm(nodes, f"wm3_retrain_{retrain}", retrain=retrain,
                         learner_params=dict(hidden_layers=[4], epochs=2, batch_size=8))
    wm.learner.train = MagicMock(name="train", wraps=wm.learner.train)

    feed_world_model(wm, 40)

    assert wm.learner.train.call_count == trainings


@pytest.mark.req("WM-3")
def test_learned_world_model_ignores_world_reset_episodes(nodes):
    wm = make_learned_wm(nodes, "wm3_reset")

    wm.episode_callback(episode_obj_to_msg(transition(0.1, 0.2, 0.15, parent_policy="reset_world")))
    wm.episode_callback(episode_obj_to_msg(transition(0.1, 0.2, 0.15)))

    assert wm.episodic_buffer.main_size == 1


# ---------------------------------------------------------------------------------------------------------
# LRN-2: deliberative models share a generic structure: an episodic buffer that provides training data, a
# learner that encapsulates prediction and training, and a confidence evaluator that monitors training and
# operational performance. With this structure, hand-coded and learned models are interchangeable.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("LRN-2")
def test_learned_world_model_has_buffer_learner_and_evaluator(nodes):
    wm = make_learned_wm(nodes, "lrn2_wm_structure")

    assert isinstance(wm, DeliberativeModel)
    assert isinstance(wm.episodic_buffer, EpisodicBuffer)
    assert isinstance(wm.learner, Learner)
    assert isinstance(wm.confidence_evaluator, Evaluator)
    assert wm.learner.buffer is wm.episodic_buffer
    assert wm.confidence_evaluator.learner is wm.learner
    assert wm.confidence_evaluator.buffer is wm.episodic_buffer


@pytest.mark.req("LRN-2")
def test_learned_utility_model_has_buffer_learner_and_evaluator(nodes, no_deliberation):
    um = make_learned_um(nodes, "lrn2_um_structure")

    assert isinstance(um, DeliberativeModel)
    assert isinstance(um.episodic_buffer, TraceBuffer)
    assert isinstance(um.episodic_buffer, EpisodicBuffer)
    assert isinstance(um.learner, Learner)
    assert isinstance(um.confidence_evaluator, Evaluator)
    assert um.learner.buffer is um.episodic_buffer
    assert um.confidence_evaluator.learner is um.learner


@pytest.mark.req("LRN-2")
def test_base_learner_and_evaluator_define_the_interface_for_subclasses():
    node = MagicMock(name="node")
    learner = Learner(node, None)
    evaluator = Evaluator(node, learner, None)

    assert not learner.configured
    for method, args in ((learner.train, ()), (learner.call, (np.zeros((1, 1)),)), (evaluator.evaluate, ())):
        with pytest.raises(NotImplementedError):
            method(*args)


@pytest.mark.req("LRN-2")
def test_episodic_buffer_provides_the_training_data_of_the_learner(nodes):
    wm = make_learned_wm(nodes, "lrn2_buffer")
    feed_world_model(wm, 5)

    x_train, y_train = wm.episodic_buffer.get_train_samples()

    assert wm.episodic_buffer.input_labels == ["old_perception:x", "action:a"]
    assert wm.episodic_buffer.output_labels == ["perception:x"]
    assert x_train.shape == (5, 2) and y_train.shape == (5, 1)
    assert y_train[:, 0] == pytest.approx(dynamics(x_train[:, 0], x_train[:, 1]))


@pytest.mark.req("LRN-2")
def test_hand_coded_learner_replaces_the_neural_network_of_a_world_model(nodes):
    wm = make_learned_wm(nodes, "lrn2_hand_coded")
    wm.learner = AdditiveLearner(wm, wm.episodic_buffer)
    wm.confidence_evaluator.learner = wm.learner
    feed_world_model(wm, 1)  # the buffer learns the labels of the episodes

    predicted = wm.predict(Episode(old_perception=make_container("p", "perception", ["x"], [[0.2], [0.8]]),
                                   action=make_container("a", "action", ["a"], [[0.6], [0.0]])))

    assert predicted.perception.feature_labels == ["x"]
    assert predicted.perception.read().values.reshape(-1).tolist() == pytest.approx([0.4, 0.4])


@pytest.mark.req("LRN-2")
def test_hand_coded_and_learned_utility_models_answer_the_same_request(nodes, no_deliberation):
    hand_coded = UtilityModel(name="lrn2_um_default", Control=CONTROL)
    nodes.append(hand_coded)
    learned = make_learned_um(nodes, "lrn2_um_learned", epochs=5)
    goal_trace(learned.episodic_buffer, [0.2, 0.6, 1.0])
    learned.train_step()
    candidates = states([0.1, 0.5, 0.9])
    hand_coded.episodic_buffer.configure_labels(candidates)

    for model in (hand_coded, learned):
        utilities = np.asarray(model.predict(candidates), dtype=float).reshape(-1)
        assert utilities.shape == (3,)
        assert np.all(np.isfinite(utilities))


@pytest.mark.req("LRN-2")
def test_confidence_evaluator_turns_the_prediction_error_into_confidence(nodes):
    confidences = {}
    for bias in (0.0, 0.3):
        wm = make_learned_wm(nodes, f"lrn2_evaluator_{int(bias * 10)}", train_split=0.0, secondary_size=10)
        wm.learner = AdditiveLearner(wm, wm.episodic_buffer, bias=bias)
        wm.confidence_evaluator.learner = wm.learner
        assert wm.metacognitive_params["confidence"] == 0.0  # no evaluation yet

        feed_world_model(wm, 10)  # the secondary (test) buffer fills and the evaluation runs

        evaluator = wm.confidence_evaluator
        assert evaluator.prediction_error == pytest.approx(bias)
        confidences[bias] = wm.metacognitive_params["confidence"]
        message = evaluator.prediction_error_publisher.publish.call_args.args[0]
        assert isinstance(message, SuccessRate)
        assert message.success_rate == pytest.approx(bias)

    assert confidences[0.0] == pytest.approx(1.0)
    assert 0.0 < confidences[0.3] < confidences[0.0]


@pytest.mark.req("LRN-2")
def test_world_model_evaluator_monitors_a_learned_model_during_operation(nodes):
    wm = make_learned_wm(nodes, "lrn2_operation", train_split=0.75, secondary_size=5)
    wm.episodic_buffer.rng = np.random.default_rng(SEED)  # deterministic routing to the test buffer

    feed_world_model(wm, 60)

    evaluator = wm.confidence_evaluator
    assert wm.learner.configured
    assert evaluator.prediction_error_publisher.publish.called
    assert wm.metacognitive_params["confidence"] == pytest.approx(1.0 / (1.0 + evaluator.prediction_error))
    assert 0.0 < wm.metacognitive_params["confidence"] <= 1.0
    assert isinstance(evaluator, EvaluatorWorldModel)


@pytest.mark.req("LRN-2")
@pytest.mark.xfail(
    strict=True, raises=AttributeError,
    reason="Known defect: revision_errores_codigo.md §3: deliberative_model.py predict calls "
           "matrix_to_container, which does not exist",
)
def test_generic_deliberative_model_predicts_with_its_learner(nodes):
    srv_type = "cognitive_node_interfaces.srv.Predict"
    model = DeliberativeModel(name="lrn2_generic", prediction_srv_type=srv_type)
    nodes.append(model)
    model.episodic_buffer = EpisodicBuffer(model, main_size=5, secondary_size=0, outputs=["perception"],
                                           inputs=["old_perception", "action"], random_seed=SEED)
    model.learner = AdditiveLearner(model, model.episodic_buffer)
    model.episodic_buffer.add_episode(transition(0.2, 0.6, 0.4))

    predicted = model.predict(transition(0.2, 0.6, 0.4))

    assert predicted.perception.read().values.reshape(-1).tolist() == pytest.approx([0.4])
