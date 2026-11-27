"""
Requirement tests of the short-term episodic memory (specification section 3.12) and of the selection
of dimensions by label (REP-1 in section 3.11, and DATA-3 for the episodic buffers in section 4.4).

They use the real ``Episode``, ``EpisodicBuffer`` and ``TraceBuffer`` classes. The buffers only use their
node for logging, so a ``MagicMock`` stands for it, except in the tests of ``EpisodeSubscription``, which
build real ROS nodes (without spinning them). The messages are the real ``core_interfaces`` ones, so these
tests run in the ROS 2 workspace.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest
from rclpy.node import Node
from rclpy.time import Time

from core.container import Container
from core_interfaces.msg import Container as ContainerMsg
from cognitive_nodes.episode import (
    Episode,
    container_msg_to_episode,
    container_to_episode_obj,
    episode_obj_to_msg,
)
from cognitive_nodes.episodic_buffer import EpisodicBuffer, TraceBuffer
from cognitive_nodes.utils import EpisodeSubscription

WORLD_MODEL_IO = {"inputs": ["old_perception", "action"], "outputs": ["perception"]}


def make_part(labels, rows, timestamps, name="part", container_type="perception"):
    container = Container(name, len(rows), container_type, labels=list(labels))
    container.push(np.asarray(rows, dtype=np.float64), timestamps=np.asarray(timestamps, dtype=float))
    return container


def make_step(value, t=0.0, policy="policy_a", reward=None):
    """One execution step: perception (x, y) at t, action (vel), perception at t+1 and optional rewards."""
    episode = Episode(
        old_perception=make_part(["x", "y"], [[value, value + 1]], [t]),
        action=make_part(["vel"], [[10 * value]], [t], container_type="action"),
        perception=make_part(["x", "y"], [[value + 0.5, value + 1.5]], [t + 1]),
        parent_policy=policy,
        domain_name="world",
    )
    if reward is not None:
        episode.update_reward(reward, t + 1)
    return episode


def make_buffer(cls=EpisodicBuffer, main_size=5, secondary_size=5, **kwargs):
    params = dict(WORLD_MODEL_IO)
    params.update(kwargs)
    params.setdefault("random_seed", 1)
    return cls(MagicMock(), main_size, secondary_size, **params)


# EP-1: each execution step produces an episode with the perception at t, the action, the policy that
# took it, the perception at t+1 and the reward obtained


@pytest.mark.req("EP-1")
def test_episode_holds_the_five_elements_of_a_step():
    episode = make_step(1.0, t=10.0, policy="policy_a", reward={"goal_a": 1.0})

    assert episode.old_perception.read().values.tolist() == [[1.0, 2.0]]
    assert episode.action.read().values.tolist() == [[10.0]]
    assert episode.parent_policy == "policy_a"
    assert episode.perception.read().values.tolist() == [[1.5, 2.5]]
    assert episode.reward_list == {"goal_a": 1.0}
    assert len(episode) == 1


@pytest.mark.req("EP-1")
def test_episode_fields_are_renamed_and_typed_after_their_role():
    episode = make_step(1.0, reward={"goal_a": 1.0})

    parts = {
        "old_perception": episode.old_perception,
        "action": episode.action,
        "perception": episode.perception,
        "rewards": episode.rewards,
    }
    types = {name: part.container_type for name, part in parts.items()}
    assert {name: part.name for name, part in parts.items()} == {name: name for name in parts}
    assert types == {
        "old_perception": "perception",
        "action": "action",
        "perception": "perception",
        "rewards": "rewards",
    }


@pytest.mark.req("EP-1")
def test_flattened_episode_contains_every_element_with_the_policy_identifier():
    flat = make_step(1.0, policy="policy_a", reward={"goal_a": 0.5}).obtain_flattened_episode()

    assert flat.container_type == "episode"
    assert flat.feature_labels == [
        "old_perception:x",
        "old_perception:y",
        "action:vel",
        "perception:x",
        "perception:y",
        "rewards:rewards:goal_a",
    ]
    assert flat.read().values.tolist() == [[1.0, 2.0, 10.0, 1.5, 2.5, 0.5]]
    assert flat.data.attrs["parent_policy"] == "policy_a"


@pytest.mark.req("EP-1")
def test_reward_is_kept_per_goal_and_new_goals_add_columns():
    episode = make_step(1.0, reward={"goal_a": 1.0, "goal_b": 0.0})
    assert episode.rewards.feature_labels == ["rewards:goal_a", "rewards:goal_b"]
    assert episode.reward_list == {"goal_a": 1.0, "goal_b": 0.0}


@pytest.mark.req("EP-1")
def test_reward_list_leaves_out_goals_without_reward_in_each_row():
    episode = Episode(
        old_perception=make_part(["x"], [[0.0], [1.0]], [0.0, 1.0]),
        perception=make_part(["x"], [[1.0], [2.0]], [1.0, 2.0]),
    )
    episode.update_reward([{"goal_a": 1.0}, {"goal_b": 0.5}], 2.0)

    assert episode.reward_list == [{"goal_a": 1.0}, {"goal_b": 0.5}]


@pytest.mark.req("EP-1")
def test_reward_timestamp_accepts_ros_time():
    episode = make_step(1.0)
    episode.update_reward({"goal_a": 1.0}, Time(seconds=5))

    assert episode.rewards.read().coords["timestamp"].values.tolist() == [5.0]


@pytest.mark.req("EP-1")
def test_episode_rejects_elements_with_a_different_number_of_steps():
    episode = make_step(1.0)
    two_rows = make_part(["vel"], [[1.0], [2.0]], [0.0, 1.0], container_type="action")

    with pytest.raises(ValueError):
        episode.action = two_rows


# EP-2: episodes are published on a single channel by the skill that produces them; each knowledge
# element subscribes to it and keeps only the information relevant to it (no central store)


def assert_same_part(original, received):
    assert received.feature_labels == original.feature_labels
    assert received.read().values.tolist() == original.read().values.tolist()


@pytest.mark.req("EP-2", "EP-1")
def test_episode_round_trips_through_the_single_container_message():
    episode = make_step(2.0, t=3.0, policy="policy_b", reward={"goal_a": 1.0})

    msg = episode_obj_to_msg(episode)
    received = container_msg_to_episode(msg)

    assert isinstance(msg, ContainerMsg)
    assert msg.container_type == "episode"
    for field in ("old_perception", "action", "perception", "rewards"):
        assert_same_part(getattr(episode, field), getattr(received, field))
    assert received.parent_policy == "policy_b"
    assert received.domain_name == "world"
    assert received.reward_list == {"goal_a": 1.0}
    # The flattened episode keeps the oldest timestamp of its elements (DATA-2), the one at time t
    for field in ("old_perception", "action", "perception", "rewards"):
        assert getattr(received, field).read().coords["timestamp"].values.tolist() == [3.0]


@pytest.mark.req("EP-2")
def test_partial_episodes_use_the_same_message_type():
    episode = Episode(perception=make_part(["x", "y"], [[1.0, 2.0]], [0.0]), parent_policy="reset_world")

    received = container_msg_to_episode(episode_obj_to_msg(episode))

    assert received.parent_policy == "reset_world"
    assert received.old_perception is None and received.action is None and received.rewards is None
    assert_same_part(episode.perception, received.perception)


@pytest.mark.req("EP-2")
def test_empty_episode_gives_an_empty_message_and_back():
    msg = episode_obj_to_msg(Episode())

    assert isinstance(msg, ContainerMsg)
    assert len(msg.data_bytes) == 0
    received = container_msg_to_episode(msg)
    assert len(received) == 0
    assert received.perception is None


@pytest.mark.req("EP-2")
def test_skill_publishes_each_episode_on_its_one_episode_publisher():
    cognitive_process = pytest.importorskip("cognitive_processes.cognitive_process")
    # CognitiveProcess starts its loop after construction and needs a running graph, so the methods are
    # called on an object built without its constructor.
    process = object.__new__(cognitive_process.CognitiveProcess)
    process.Control = {
        "control_msg": "cognitive_processes_interfaces.msg.ControlMsg",
        "control_topic": "/main_loop/control",
        "episodes_msg": "core_interfaces.msg.Container",
        "episodes_topic": "/main_loop/episodes",
    }
    process.create_publisher = MagicMock()
    process.setup_control_channel()

    episode_calls = [c for c in process.create_publisher.call_args_list if c.args[1] == "/main_loop/episodes"]
    assert len(episode_calls) == 1
    assert episode_calls[0].args[0] is ContainerMsg

    process.episode_publisher = MagicMock()
    process.current_episode = make_step(1.0, reward={"goal_a": 1.0})
    process.publish_episode()

    process.episode_publisher.publish.assert_called_once()
    sent = process.episode_publisher.publish.call_args.args[0]
    assert container_msg_to_episode(sent).reward_list == {"goal_a": 1.0}


class EpisodeListener(Node, EpisodeSubscription):
    """A knowledge element that keeps the episodes it receives in its own buffer."""

    def __init__(self, name, inputs, outputs):
        super().__init__(name)
        self.episodic_buffer = EpisodicBuffer(self, 10, 0, inputs=inputs, outputs=outputs, random_seed=1)

    def episode_callback(self, msg):
        self.episodic_buffer.add_episode(container_msg_to_episode(msg))


@pytest.mark.req("EP-2")
def test_episode_subscription_listens_to_the_given_topic_with_the_episode_message(ros_context):
    node = EpisodeListener("episode_listener_topic", ["perception"], [])
    try:
        node.configure_episode_subscription(
            "/main_loop/episodes", "core_interfaces.msg.Container", None, depth=7
        )
        subscription = node.episode_subscription

        assert subscription.topic_name == "/main_loop/episodes"
        assert subscription.msg_type is ContainerMsg
        assert subscription.qos_profile.depth == 7
        assert subscription.callback == node.episode_callback
    finally:
        node.destroy_node()


@pytest.mark.req("EP-2")
def test_episode_subscription_callback_must_be_provided_by_the_node():
    with pytest.raises(NotImplementedError):
        EpisodeSubscription().episode_callback(ContainerMsg())


@pytest.mark.req("EP-2", "REP-1")
def test_each_subscriber_keeps_its_own_selection_of_the_same_episodes(ros_context):
    world_model = EpisodeListener("episode_listener_wm", ["old_perception", "action"], ["perception"])
    utility_model = EpisodeListener("episode_listener_um", ["perception"], [])
    try:
        for node in (world_model, utility_model):
            node.configure_episode_subscription("/main_loop/episodes", "core_interfaces.msg.Container", None)
        for value in range(3):
            msg = episode_obj_to_msg(make_step(float(value), t=float(value), reward={"goal_a": 0.0}))
            for node in (world_model, utility_model):
                node.episode_subscription.callback(msg)

        wm_buffer = world_model.episodic_buffer.main_buffer
        um_buffer = utility_model.episodic_buffer.main_buffer
        assert wm_buffer is not um_buffer
        assert wm_buffer.feature_labels == [
            "old_perception:x", "old_perception:y", "action:vel", "perception:x", "perception:y"
        ]
        assert um_buffer.feature_labels == ["perception:x", "perception:y"]
        assert len(wm_buffer) == len(um_buffer) == 3

        utility_model.episodic_buffer.clear()
        assert len(um_buffer) == 0
        assert len(wm_buffer) == 3
    finally:
        world_model.destroy_node()
        utility_model.destroy_node()


# REP-1 / DATA-3: knowledge elements read episodes flexibly and keep only the dimensions relevant to
# their function; buffers select the dimensions they keep by their labels


@pytest.mark.req("REP-1", "DATA-3")
def test_buffer_keeps_only_the_labels_of_its_configured_fields():
    buffer = make_buffer(inputs=["old_perception"], outputs=["action"])
    buffer.add_episode(make_step(1.0, reward={"goal_a": 1.0}))

    assert buffer.get_input_labels() == ["old_perception:x", "old_perception:y"]
    assert buffer.get_output_labels() == ["action:vel"]
    assert buffer.main_buffer.feature_labels == ["old_perception:x", "old_perception:y", "action:vel"]
    assert buffer.main_buffer.read().values.tolist() == [[1.0, 2.0, 10.0]]


@pytest.mark.req("REP-1", "DATA-3")
def test_buffer_aligns_columns_by_label_not_by_position():
    buffer = make_buffer(inputs=["old_perception"], outputs=["perception"])
    buffer.add_episode(make_step(1.0))
    reordered = Episode(
        old_perception=make_part(["y", "x"], [[20.0, 10.0]], [1.0]),
        perception=make_part(["y", "x"], [[21.0, 11.0]], [2.0]),
    )
    buffer.add_episode(reordered)

    x_train, y_train = buffer.get_train_samples()
    assert x_train[-1].tolist() == [10.0, 20.0]
    assert y_train[-1].tolist() == [11.0, 21.0]


@pytest.mark.req("REP-1", "DATA-3")
def test_input_matrix_selects_the_input_labels_from_a_richer_episode():
    buffer = make_buffer()
    buffer.add_episode(make_step(1.0))

    full = make_step(3.0, reward={"goal_a": 1.0})
    assert buffer.input_episodes_to_matrix(full).tolist() == [[3.0, 4.0, 30.0]]


@pytest.mark.req("REP-1", "DATA-3")
def test_predicted_matrix_is_rebuilt_into_the_output_fields_by_label():
    buffer = make_buffer()
    buffer.add_episode(make_step(1.0))

    predicted = buffer.matrix_to_output_episodes(np.array([[7.0, 8.0], [9.0, 10.0]]))

    assert predicted.perception.feature_labels == ["x", "y"]
    assert predicted.perception.read().values.tolist() == [[7.0, 8.0], [9.0, 10.0]]
    assert predicted.old_perception is None and predicted.action is None


@pytest.mark.req("REP-1", "DATA-3")
def test_flexible_buffer_adds_new_dimensions_and_fills_older_rows_with_nan():
    buffer = make_buffer(inputs=["old_perception"], outputs=[], flexible_labels=True)
    buffer.add_episode(make_step(1.0))
    buffer.add_episode(Episode(old_perception=make_part(["x", "y", "z"], [[5.0, 6.0, 7.0]], [1.0])))

    assert "old_perception:z" in buffer.get_input_labels()
    data = buffer.main_buffer.read().sel(features="old_perception:z").values
    assert np.isnan(data[0]) and data[1] == 7.0
    x_train, _ = buffer.get_train_samples()
    assert x_train.shape == (2, 3)


@pytest.mark.req("REP-1", "DATA-3")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #25: with flexible_labels=False, update_labels adds a new "
    "dimension to input_labels but not to the buffer, so reading the samples raises KeyError",
)
def test_fixed_buffer_ignores_new_dimensions_and_still_reads_its_samples():
    buffer = make_buffer(inputs=["old_perception"], outputs=[])
    buffer.add_episode(make_step(1.0))
    buffer.add_episode(Episode(old_perception=make_part(["x", "y", "z"], [[5.0, 6.0, 7.0]], [1.0])))

    assert buffer.main_buffer.feature_labels == ["old_perception:x", "old_perception:y"]
    x_train, _ = buffer.get_train_samples()
    assert x_train.tolist() == [[1.0, 2.0], [5.0, 6.0]]


@pytest.mark.req("REP-1")
def test_utility_model_trace_buffer_keeps_only_the_perception_and_utility():
    buffer = make_buffer(TraceBuffer, main_size=3, inputs=["perception"], outputs=[])
    buffer.add_episode(make_step(1.0))
    buffer.add_episode(make_step(2.0), reward=1.0)

    assert buffer.traces_buffer.feature_labels == ["perception:x", "perception:y", "utility"]


@pytest.mark.req("REP-1")
def test_container_reading_a_flattened_episode_keeps_only_its_labels():
    flat = make_step(1.0, reward={"goal_a": 1.0}).obtain_flattened_episode()
    context = Container("context", 2, "perception", labels=["perception:y", "action:vel"])
    context.push(flat)

    assert context.read().values.tolist() == [[2.5, 10.0]]


# EP-3, episodic buffer: a bounded FIFO queue with configurable inputs and outputs and an optional
# secondary buffer for validation data


@pytest.mark.req("EP-3")
def test_main_buffer_is_a_bounded_fifo():
    buffer = make_buffer(main_size=3)
    for value in range(5):
        buffer.add_episode(make_step(float(value), t=float(value)))

    x_train, _ = buffer.get_train_samples()
    assert x_train[:, 0].tolist() == [2.0, 3.0, 4.0]
    assert buffer.main_size == 3
    assert buffer.main_max_size == 3
    assert buffer.get_sample(-1).sel(features="old_perception:x").item() == 4.0
    assert buffer.get_sample(0).sel(features="old_perception:x").item() == 2.0


@pytest.mark.req("EP-3")
def test_inputs_and_outputs_give_the_columns_of_the_training_set():
    buffer = make_buffer()
    for value in range(2):
        buffer.add_episode(make_step(float(value)))

    x_train, y_train = buffer.get_train_samples()
    assert x_train.tolist() == [[0.0, 1.0, 0.0], [1.0, 2.0, 10.0]]
    assert y_train.tolist() == [[0.5, 1.5], [1.5, 2.5]]


@pytest.mark.req("EP-3")
def test_episode_without_the_configured_fields_is_not_stored():
    buffer = make_buffer()
    only_rewards = Episode()
    only_rewards.container_size = 1
    only_rewards.update_reward({"goal_a": 1.0}, 0.0)

    buffer.add_episode(only_rewards)

    assert buffer.main_buffer is None
    assert buffer.main_size == 0


@pytest.mark.req("EP-3")
def test_secondary_buffer_is_unused_by_default():
    buffer = make_buffer()
    for value in range(3):
        buffer.add_episode(make_step(float(value)))

    x_test, y_test = buffer.get_test_samples()
    assert buffer.secondary_size == 0
    assert x_test.shape == (0, 3) and y_test.shape == (0, 2)


@pytest.mark.req("EP-3")
def test_train_split_routes_episodes_to_main_and_validation_buffers():
    buffer = make_buffer(main_size=100, secondary_size=100, train_split=0.5)
    for value in range(60):
        buffer.add_episode(make_step(float(value)))

    assert buffer.main_size > 0 and buffer.secondary_size > 0
    assert buffer.main_size + buffer.secondary_size == 60
    assert buffer.new_sample_count_main == buffer.main_size
    assert buffer.new_sample_count_secondary == buffer.secondary_size
    x_train, y_train, x_test, y_test = buffer.get_dataset()
    stored = set(x_train[:, 0]) | set(x_test[:, 0])
    assert stored == set(float(value) for value in range(60))
    assert set(x_train[:, 0]).isdisjoint(x_test[:, 0])
    assert y_train.shape == (buffer.main_size, 2) and y_test.shape == (buffer.secondary_size, 2)


@pytest.mark.req("EP-3")
def test_validation_buffer_is_a_bounded_fifo_as_well():
    buffer = make_buffer(main_size=5, secondary_size=2, train_split=0.0)
    for value in range(4):
        buffer.add_episode(make_step(float(value)))

    x_test, _ = buffer.get_test_samples()
    assert buffer.main_size == 0
    assert x_test[:, 0].tolist() == [2.0, 3.0]
    assert buffer.secondary_max_size == 2


@pytest.mark.req("EP-3")
def test_sampling_keeps_inputs_paired_with_their_outputs():
    buffer = make_buffer(main_size=10)
    for value in range(8):
        buffer.add_episode(make_step(float(value)))

    x_train, y_train = buffer.get_train_samples(shuffle=True, n_samples=5)

    assert x_train.shape == (5, 3)
    assert len(set(x_train[:, 0])) == 5
    assert (y_train[:, 0] == x_train[:, 0] + 0.5).all()


@pytest.mark.req("EP-3")
def test_new_sample_counter_counts_episodes_since_the_last_reset():
    buffer = make_buffer(main_size=3)
    for value in range(4):
        buffer.add_episode(make_step(float(value)))
    assert buffer.new_sample_count_main == 4

    buffer.reset_new_sample_count()
    buffer.add_episode(make_step(9.0))
    assert buffer.new_sample_count_main == 1


@pytest.mark.req("EP-3")
def test_dataframes_have_one_column_per_selected_label():
    buffer = make_buffer()
    buffer.add_episode(make_step(1.0))

    main_inputs, main_outputs, _, _ = buffer.get_dataframes()
    assert list(main_inputs.columns) == ["old_perception:x", "old_perception:y", "action:vel"]
    assert list(main_outputs.columns) == ["perception:x", "perception:y"]
    assert main_inputs.values.tolist() == [[1.0, 2.0, 10.0]]


@pytest.mark.req("EP-3")
def test_clear_empties_the_buffers_and_keeps_the_labels():
    buffer = make_buffer()
    buffer.add_episode(make_step(1.0))
    buffer.clear()

    assert buffer.main_size == 0
    assert buffer.new_sample_count_main == 0
    assert buffer.main_buffer.feature_labels == buffer.get_input_labels() + buffer.get_output_labels()
    buffer.add_episode(make_step(2.0))
    assert buffer.get_train_samples()[0].tolist() == [[2.0, 3.0, 20.0]]


@pytest.mark.req("EP-3")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: revision_errores_codigo.md §3, episodic_buffer.py clear: resets unused "
    "main_dataframe/secondary_dataframe, not the *_dataframe_inputs/outputs",
)
def test_dataframes_are_empty_after_clear():
    buffer = make_buffer()
    buffer.add_episode(make_step(1.0))
    buffer.get_dataframes()
    buffer.clear()

    main_inputs, main_outputs, _, _ = buffer.get_dataframes()
    assert main_inputs is None or len(main_inputs) == 0
    assert main_outputs is None or len(main_outputs) == 0


@pytest.mark.req("EP-3")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: revision_errores_codigo.md §3, episodic_buffer.py main_max_size: before the "
    "first episode it returns the current size (0), not the configured one",
)
def test_configured_bounds_are_reported_before_the_first_episode():
    buffer = make_buffer(main_size=3, secondary_size=2)

    assert buffer.main_max_size == 3
    assert buffer.secondary_max_size == 2


# EP-3, trace buffer: stores the sequence of episodes leading to a goal and supports evaluating its steps
# and extracting training sets


def trace_buffer(main_size=4, **kwargs):
    return make_buffer(TraceBuffer, main_size=main_size, secondary_size=0, **kwargs)


def add_trace_of(buffer, values, reward=1.0):
    for value in values[:-1]:
        buffer.add_episode(make_step(float(value), t=float(value)))
    buffer.add_episode(make_step(float(values[-1]), t=float(values[-1])), reward=reward)


@pytest.mark.req("EP-3")
def test_trace_in_progress_stays_in_the_main_buffer_until_a_reward():
    buffer = trace_buffer()
    for value in range(3):
        buffer.add_episode(make_step(float(value)), reward=0.0)

    assert buffer.n_traces == 0
    assert buffer.main_size == 3


@pytest.mark.req("EP-3")
def test_reward_stores_the_sequence_of_episodes_that_led_to_the_goal():
    buffer = trace_buffer()
    add_trace_of(buffer, [0, 1, 2])

    assert buffer.n_traces == 1
    assert buffer.main_size == 0
    stored = buffer.traces_buffer.read_flattened(None)
    assert stored.sel(features="old_perception:x").values.tolist() == [0.0, 1.0, 2.0]
    assert stored.coords["timestamp"].values.tolist() == [0.0, 1.0, 2.0]
    assert buffer.traces_buffer.feature_labels[-1] == "utility"
    assert stored.sel(features="utility").values[-1] == 1.0


@pytest.mark.req("EP-3")
def test_trace_keeps_only_the_last_steps_that_fit_in_the_buffer():
    buffer = trace_buffer(main_size=3)
    add_trace_of(buffer, [0, 1, 2, 3, 4])

    stored = buffer.traces_buffer.read_flattened(None)
    assert stored.sel(features="old_perception:x").values.tolist() == [2.0, 3.0, 4.0]


@pytest.mark.req("EP-3")
def test_trace_buffer_keeps_the_newest_traces_up_to_max_traces():
    buffer = trace_buffer(max_traces=2)
    for start in (0, 10, 20):
        add_trace_of(buffer, [start, start + 1])

    assert buffer.n_traces == 2
    stored = buffer.traces_buffer.read_flattened(None)
    assert stored.sel(features="old_perception:x").values.tolist() == [10.0, 11.0, 20.0, 21.0]


@pytest.mark.req("EP-3")
def test_trace_buffer_accepts_only_episodes():
    with pytest.raises(ValueError):
        trace_buffer().add_episode(make_step(1.0).obtain_flattened_episode())


@pytest.mark.req("EP-3")
def test_stored_utilities_follow_the_evaluation_method():
    buffer = trace_buffer(main_size=5, evaluation_method="linear")
    add_trace_of(buffer, [0, 1, 2], reward=2.0)

    utilities = buffer.traces_buffer.read_flattened(None).sel(features="utility").values
    expected = buffer.evaluate_trace(2.0, n=3).reshape(-1)
    assert np.allclose(utilities, expected)
    assert np.all(np.diff(utilities) > 0)


@pytest.mark.req("EP-3")
@pytest.mark.parametrize("method", ["linear", "exponential"])
def test_shaped_utilities_grow_towards_the_goal_from_the_minimum(method):
    evaluate = getattr(TraceBuffer, f"eval_{method}")
    values = np.array(evaluate(1.0, 0.01, 1.0, 5, 5))

    assert len(values) == 5
    assert values[0] == pytest.approx(0.01)
    assert values[-1] == pytest.approx(1.0)
    assert np.all(np.diff(values) > 0)


@pytest.mark.req("EP-3")
@pytest.mark.parametrize("method", ["linear", "exponential"])
def test_shorter_trace_gets_the_utilities_of_the_last_steps_of_a_full_trace(method):
    evaluate = getattr(TraceBuffer, f"eval_{method}")
    full = evaluate(1.0, 0.01, 1.0, 5, 5)
    short = evaluate(1.0, 0.01, 1.0, 3, 5)

    assert np.allclose(short, full[-3:])


@pytest.mark.req("EP-3")
def test_goal_only_evaluation_rewards_only_the_last_step_scaled_by_the_factor():
    assert TraceBuffer.eval_goal_only(1.0, 0.01, 2.0, 3, 5) == [0.0, 0.0, 2.0]


@pytest.mark.req("EP-3")
def test_reward_factor_scales_the_final_utility():
    values = TraceBuffer.eval_linear(1.0, 0.01, 3.0, 3, 3)
    assert values[-1] == pytest.approx(3.0)
    assert values[0] == pytest.approx(0.01)


@pytest.mark.req("EP-3")
def test_unknown_evaluation_method_is_rejected_when_a_trace_is_evaluated():
    buffer = trace_buffer(evaluation_method="no_such_method")
    buffer.add_episode(make_step(1.0))

    with pytest.raises(NotImplementedError):
        buffer.evaluate_trace(1.0, n=1)


@pytest.mark.req("EP-3")
def test_training_set_pairs_each_stored_step_with_its_utility():
    buffer = trace_buffer()
    add_trace_of(buffer, [0, 1, 2])
    add_trace_of(buffer, [10, 11])

    x_ordered, y_ordered = buffer.get_dataset(shuffle=False)
    x_shuffled, y_shuffled = buffer.get_dataset(shuffle=True)

    assert x_ordered.shape == (5, 5)
    assert x_ordered[:, 0].tolist() == [0.0, 1.0, 2.0, 10.0, 11.0]
    assert y_ordered.shape == (5,)
    pairs = {(row[0], utility) for row, utility in zip(x_ordered, y_ordered)}
    assert {(row[0], utility) for row, utility in zip(x_shuffled, y_shuffled)} == pairs


@pytest.mark.req("EP-3")
def test_training_set_can_be_limited_to_a_number_of_traces():
    buffer = trace_buffer()
    for start in (0, 10, 20):
        add_trace_of(buffer, [start, start + 1])

    x_train, y_train = buffer.get_dataset(n_samples=1)
    assert x_train.shape == (2, 5) and y_train.shape == (2,)


@pytest.mark.req("EP-3")
def test_flattened_traces_are_returned_as_an_episode_with_utilities():
    buffer = trace_buffer()
    add_trace_of(buffer, [0, 1])

    episode, utilities = buffer.get_flattened_traces(buffer.traces_buffer)

    assert isinstance(episode, Episode)
    assert episode.old_perception.read().values.tolist() == [[0.0, 1.0], [1.0, 2.0]]
    assert episode.action.read().values.tolist() == [[0.0], [10.0]]
    assert utilities[-1] == 1.0 and len(utilities) == 2


@pytest.mark.req("EP-3")
def test_antitrace_needs_enough_traces_and_stores_zero_utility():
    buffer = trace_buffer(min_traces=1)
    buffer.add_episode(make_step(5.0))
    buffer.add_antitrace()
    assert buffer.n_antitraces == 0
    assert buffer.main_size == 1

    buffer.clear()
    add_trace_of(buffer, [0, 1])
    buffer.add_episode(make_step(7.0))
    buffer.add_episode(make_step(8.0))
    buffer.add_antitrace()

    assert buffer.n_antitraces == 1
    assert buffer.main_size == 0
    stored = buffer.antitraces_buffer.read_flattened(None)
    assert stored.sel(features="old_perception:x").values.tolist() == [7.0, 8.0]
    assert stored.sel(features="utility").values.tolist() == [0.0, 0.0]
    x_train, _ = buffer.get_dataset(shuffle=False)
    assert x_train[:, 0].tolist() == [0.0, 1.0]


@pytest.mark.req("EP-3")
def test_complete_trace_can_be_added_at_once_without_touching_the_trace_in_progress():
    buffer = trace_buffer(main_size=3)
    trace = Episode(
        old_perception=make_part(["x", "y"], [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]], [0.0, 1.0, 2.0]),
        action=make_part(["vel"], [[0.0], [10.0], [20.0]], [0.0, 1.0, 2.0], container_type="action"),
        perception=make_part(["x", "y"], [[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]], [1.0, 2.0, 3.0]),
    )
    buffer.add_trace(trace, reward=1.0)
    buffer.add_episode(make_step(9.0))
    buffer.add_trace(trace, reward=1.0)

    assert buffer.n_traces == 2
    assert buffer.main_size == 1
    utilities = buffer.traces_buffer.read_flattened(0).sel(features="utility").values
    assert np.allclose(utilities, [0.01, 0.505, 1.0])


@pytest.mark.req("EP-3")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: revision_errores_codigo.md §3, episodic_buffer.py _add_trace: "
    "'if not reward_trace' on an array raises ValueError",
)
def test_complete_trace_can_carry_precomputed_utilities():
    buffer = trace_buffer(main_size=3)
    trace = Episode(
        old_perception=make_part(["x", "y"], [[0.0, 1.0], [1.0, 2.0]], [0.0, 1.0]),
        action=make_part(["vel"], [[0.0], [10.0]], [0.0, 1.0], container_type="action"),
        perception=make_part(["x", "y"], [[0.5, 1.5], [1.5, 2.5]], [1.0, 2.0]),
    )
    buffer.add_trace(trace, reward=1.0, reward_trace=np.array([[0.3], [0.9]]))

    utilities = buffer.traces_buffer.read_flattened(None).sel(features="utility").values
    assert utilities.tolist() == [0.3, 0.9]


@pytest.mark.req("EP-3")
def test_reset_of_the_counter_counts_new_traces():
    buffer = trace_buffer()
    add_trace_of(buffer, [0, 1])
    add_trace_of(buffer, [2, 3])
    assert buffer.new_traces == 2

    buffer.reset_new_sample_count()
    assert buffer.new_traces == 0


@pytest.mark.req("EP-2")
def test_flattened_data_array_converts_back_into_the_same_episode():
    flat = make_step(1.0, policy="policy_a").obtain_flattened_episode()

    episode = container_to_episode_obj(flat.read())
    assert episode.parent_policy == "policy_a"
    assert episode.perception.read().values.tolist() == [[1.5, 2.5]]
