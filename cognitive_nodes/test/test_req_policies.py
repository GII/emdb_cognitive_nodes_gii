"""
Requirement tests of the learned reactive policies (specification sections 3.2 and 3.10): POL-2, POL-3
and the implemented part of MC-2 (confidence in [0, 1]; learned policies scale their activation with their
recent success rate).

``PolicyLearned`` is a ROS node: it is built for real with the ``ros_context`` fixture and its methods are
called directly, without spinning. Its constructor also creates a ``Reaction`` process (another node, with
a thread that waits for the LTM); the ``make_policy`` fixture skips that step and the tests replace the
reaction with a mock when they execute the policy. ``Reaction.reaction_cycle`` is tested on its own, with
the thread of the process disabled and the services it calls mocked. SAC is tiny (few gradient steps,
small batches) and seeded.
"""

import asyncio
import csv
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from cognitive_node_interfaces.msg import Activation
from cognitive_node_interfaces.srv import Execute
from core.container import Container
from cognitive_nodes.episode import Episode, episode_obj_to_msg
from cognitive_nodes.policy import PolicyLearned

SEED = 7
GOAL = "goal_a"
ACTUATION = {"arm": ["x"]}


# ---------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------


def make_container(name, container_type, labels, rows, t=0.0):
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    container = Container(name, len(rows), container_type, labels=list(labels))
    container.push(rows, timestamps=np.arange(len(rows), dtype=float) + t)
    return container


def perception(p, q, t=0.0):
    return make_container("perception", "perception", ["p", "q"], [[p, q]], t)


def step(i, reward=0.0, parent_policy="deliberation_um", goal=GOAL):
    """One transition of a 2-D world with a 1-D action, and the reward of the goal."""
    t = float(i)
    episode = Episode(
        old_perception=perception(0.1 * i, 0.5, t),
        action=make_container("action", "action", ["x"], [[0.5]], t),
        perception=perception(0.1 * (i + 1), 0.5, t),
        parent_policy=parent_policy,
    )
    episode.update_reward({goal: reward}, t)
    return episode


def trace(n_steps, parent_policies=("deliberation_um",), reward=1.0):
    """Episodes of a trace that reaches the goal at its last step."""
    return [
        step(i, reward if i == n_steps - 1 else 0.0, parent_policies[i % len(parent_policies)])
        for i in range(n_steps)
    ]


def feed(policy, episodes):
    for episode in episodes:
        policy.episode_callback(episode_obj_to_msg(episode))


def store_traces(policy, n_traces, n_steps=3):
    """Store traces in the buffer of the policy without going through the episode callback."""
    for _ in range(n_traces):
        for i, episode in enumerate(trace(n_steps)):
            policy.episodic_buffer.add_episode(episode, 1.0 if i == n_steps - 1 else 0.0)


def make_mature(policy, n_traces=None):
    """Enough traces and one training, done synchronously (the callback would start a thread)."""
    store_traces(policy, n_traces or policy.min_traces)
    policy._train_step()
    assert policy._sac._n_updates > 0


def cnode_activations(value):
    return {"cnode_a": {"data": Activation(activation=value), "updated": True}}


def activation(policy, cnode=0.8):
    return asyncio.run(policy.calculate_activation(activation_list=cnode_activations(cnode))).activation


def own_turn(policy, success):
    """Execute the policy once, with a mocked reaction that reaches the goal or not."""
    summary = Episode(old_perception=perception(0.0, 0.5), parent_policy=policy.name)
    summary.update_reward({GOAL: 1.0 if success else 0.0}, 0.0)
    policy.reaction = SimpleNamespace(run_cycle=AsyncMock(), summary_episode=summary)
    return asyncio.run(policy.execute_callback(Execute.Request(), Execute.Response()))


def wait_until(condition, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@pytest.fixture
def make_policy(ros_context, tmp_path, monkeypatch):
    """Build PolicyLearned nodes (CSV logs in a temporary folder, no Reaction process) and destroy them."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(PolicyLearned, "setup_reaction", lambda self: None)
    created = []

    def factory(name, **params):
        settings = dict(
            actuation_config=ACTUATION, obs_dim=2, buffer_size=1000, min_traces=2, train_every=1,
            gradient_steps=2, batch_size=4, max_steps=5, save_every=0, random_seed=SEED,
        )
        settings.update(params)
        policy = PolicyLearned(name=name, **settings)
        created.append(policy)
        return policy

    yield factory
    for policy in created:
        policy.destroy_node()


# ---------------------------------------------------------------------------------------------------------
# POL-2: reactive policies are learned with deep reinforcement learning from the episodes that any skill
# produces during normal operation. These episodes are collected passively and used to train the policy in
# the background, with no separate training phase.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("POL-2")
def test_policy_is_a_soft_actor_critic_agent_sized_to_perceptions_and_actions(make_policy):
    from stable_baselines3 import SAC

    policy = make_policy("pol2_sac")

    assert isinstance(policy._sac, SAC)
    assert policy._sac.observation_space.shape == (2,)
    assert policy._sac.action_space.shape == (1,)


@pytest.mark.req("POL-2")
def test_episodes_of_any_skill_are_collected_into_traces(make_policy, tmp_path):
    policy = make_policy("pol2_any_skill", min_traces=10)

    feed(policy, trace(3, parent_policies=("random_exploration", "deliberation_um", "pol2_any_skill")))
    feed(policy, trace(2, parent_policies=("llm_policy",)))

    assert policy.episodic_buffer.n_traces == 2
    with open(tmp_path / "logs" / "pol2_any_skill" / "traces.csv") as file:
        rows = list(csv.DictReader(file))
    sources = [(row["n_steps"], row["source_policy"]) for row in rows]
    assert sources == [("3", "pol2_any_skill"), ("2", "llm_policy")]


@pytest.mark.req("POL-2")
def test_world_reset_discards_the_trace_in_progress(make_policy):
    policy = make_policy("pol2_reset", min_traces=10)

    feed(policy, trace(4)[:2])
    feed(policy, [step(0, parent_policy="reset_world")])
    feed(policy, [step(0, reward=1.0)])

    assert policy.episodic_buffer.n_traces == 1
    flattened = policy.episodic_buffer.traces_buffer.read_flattened(-1)
    assert len(flattened) == 1


@pytest.mark.req("POL-2")
def test_stored_traces_reach_the_replay_buffer_with_their_utility_as_reward(make_policy):
    policy = make_policy("pol2_replay", min_traces=10)
    feed(policy, trace(3))

    policy._flush_traces()

    buffer = policy._sac.replay_buffer
    rewards = buffer.rewards[:buffer.size(), 0]
    assert buffer.size() == 3
    assert np.all(np.diff(rewards) > 0)  # the steps closer to the goal are worth more
    assert rewards[-1] == pytest.approx(1.0)
    assert np.all(buffer.dones[:buffer.size(), 0] == 1.0)


@pytest.mark.req("POL-2")
def test_td_learning_uses_every_transition_of_the_episodes(make_policy):
    policy = make_policy("pol2_td", min_traces=10, td_learning=True, td_reward=10.0)

    feed(policy, trace(4, parent_policies=("deliberation_um", "random_exploration")))
    added = policy._flush_transitions()

    buffer = policy._sac.replay_buffer
    assert added == 4
    assert buffer.rewards[:4, 0].tolist() == [0.0, 0.0, 0.0, 10.0]
    assert buffer.dones[:4, 0].tolist() == [0.0, 0.0, 0.0, 1.0]


@pytest.mark.req("POL-2")
def test_training_runs_in_a_background_thread_once_enough_traces_arrive(make_policy):
    policy = make_policy("pol2_thread", min_traces=2, train_every=1)
    started = threading.Event()
    threads = []

    def record_thread():
        threads.append(threading.current_thread())
        started.set()

    policy._train_step = record_thread

    feed(policy, trace(3))
    assert not started.wait(0.2)  # one trace is not enough
    feed(policy, trace(3))

    assert started.wait(5.0)
    assert threads[0] is not threading.main_thread()
    assert threads[0].daemon


@pytest.mark.req("POL-2")
def test_collection_goes_on_while_the_policy_trains(make_policy):
    policy = make_policy("pol2_no_phase", min_traces=1, train_every=1)
    training = threading.Event()
    release = threading.Event()

    def slow_training():
        training.set()
        release.wait(10.0)

    policy._train_step_inner = slow_training
    feed(policy, trace(3))  # starts the training
    assert training.wait(5.0)

    feed(policy, trace(2))  # the callback does not wait for the training
    release.set()

    assert policy.episodic_buffer.n_traces == 2


@pytest.mark.req("POL-2")
def test_passively_collected_episodes_train_the_actor(make_policy):
    policy = make_policy("pol2_trains", min_traces=2, train_every=1, gradient_steps=3, batch_size=4)
    assert policy._sac._n_updates == 0

    feed(policy, trace(3))
    feed(policy, trace(3))  # no explicit training call: the callback starts it

    assert wait_until(lambda: policy._n_trainings >= 1)
    assert policy._sac._n_updates == 3
    assert policy._sac.replay_buffer.size() == 6


@pytest.mark.req("POL-2")
def test_reaction_controls_with_the_actor_and_publishes_an_episode_per_step(ros_context, monkeypatch):
    from cognitive_processes.reaction import Reaction

    # The process thread would wait for the LTM: the cycle is run directly instead
    monkeypatch.setattr(Reaction, "start_process_thread", lambda self: None)
    owner = MagicMock(name="policy", neighbors=[])
    owner.name = "pol2_owner"
    owner._sac_lock = threading.Lock()
    owner._sac.predict.return_value = (np.array([0.2], dtype=np.float32), None)
    owner._perception_dict_to_obs = PolicyLearned._perception_dict_to_obs
    owner._action_vec_to_container = lambda vec, t: PolicyLearned._action_vec_to_container(
        SimpleNamespace(actuation_config=ACTUATION), vec, t)
    reaction = Reaction("pol2_reaction", owner, iterations=10, LTM_id="ltm_test", reward_threshold=0.1)
    try:
        reaction.read_perceptions = MagicMock(side_effect=[perception(0.1 * i, 0.5) for i in range(5)])
        reaction.get_current_world_model = MagicMock(return_value="world")
        reaction.update_activations = MagicMock()
        reaction.get_linked_goals = MagicMock(return_value=[GOAL])
        reaction.execute_action = MagicMock()
        reaction.get_goals_reward = MagicMock(side_effect=[{GOAL: 0.0}, {GOAL: 0.0}, {GOAL: 1.0}])
        published = []
        reaction.publish_episode = MagicMock(side_effect=lambda: published.append(
            (reaction.current_episode.parent_policy, reaction.current_episode.action.read().values.tolist())))
        reaction.start_flag.set()

        reaction.reaction_cycle()

        assert owner._sac.predict.call_count == 3  # one action per step, stopped at the goal
        assert reaction.execute_action.call_count == 3
        assert published == [("pol2_owner", [[pytest.approx(0.6)]])] * 3  # action (a + 1) / 2
        assert reaction.summary_episode.reward_list == {GOAL: 1.0}
        assert reaction.summary_episode.parent_policy == "pol2_owner"
    finally:
        reaction.destroy_node()


# ---------------------------------------------------------------------------------------------------------
# POL-3: a reactive policy starts inactive and progressively takes over the situations for which it has
# accumulated enough experience.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("POL-3")
def test_new_policy_is_inactive_even_when_its_context_is_active(make_policy):
    policy = make_policy("pol3_new")

    assert activation(policy, cnode=0.9) == 0.0


@pytest.mark.req("POL-3")
def test_policy_stays_inactive_until_it_has_min_traces(make_policy):
    policy = make_policy("pol3_min_traces", min_traces=3)
    make_mature(policy, n_traces=2)  # the actor has trained, but on too little experience

    assert activation(policy) == 0.0
    store_traces(policy, 1)
    assert activation(policy) > 0.0


@pytest.mark.req("POL-3")
def test_policy_stays_inactive_until_its_actor_has_trained(make_policy):
    policy = make_policy("pol3_untrained", min_traces=1)
    store_traces(policy, 2)  # 6 transitions, more than a batch

    assert activation(policy) == 0.0
    policy._train_step()
    assert activation(policy) > 0.0


@pytest.mark.req("POL-3")
def test_training_is_not_triggered_before_min_traces(make_policy):
    policy = make_policy("pol3_no_early_training", min_traces=3, train_every=1)
    policy._train_step = MagicMock(name="_train_step")

    feed(policy, trace(2))
    feed(policy, trace(2))
    time.sleep(0.1)
    assert not policy._train_step.called
    feed(policy, trace(2))
    assert wait_until(lambda: policy._train_step.called, timeout=5.0)


@pytest.mark.req("POL-3")
def test_first_turn_after_training_competes_with_the_activation_of_its_context(make_policy):
    policy = make_policy("pol3_trial", trial_turns=1)
    make_mature(policy)

    assert activation(policy, cnode=0.8) == pytest.approx(0.8)


@pytest.mark.req("POL-3")
def test_activation_grows_as_the_policy_succeeds(make_policy):
    policy = make_policy("pol3_grows", trial_turns=1, outcome_window=4)
    make_mature(policy)
    activations = []
    for success in (False, True, True, True, True):
        own_turn(policy, success)
        activations.append(activation(policy, cnode=0.5))

    assert activations == sorted(activations)
    assert activations[0] == pytest.approx(0.05)  # below the activation of its context after a failure
    assert activations[-1] == pytest.approx(1.0)  # twice the activation of its context: it takes over


@pytest.mark.req("POL-3")
def test_each_training_gives_the_new_version_a_neutral_trial(make_policy):
    policy = make_policy("pol3_retrial", trial_turns=1)
    make_mature(policy)
    own_turn(policy, False)
    assert activation(policy, cnode=0.5) == pytest.approx(0.05)

    store_traces(policy, 1)
    policy._train_step()

    assert activation(policy, cnode=0.5) == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------------------
# MC-2 (implemented part): each knowledge element has a confidence value in [0, 1]; learned policies scale
# their activation with their recent success rate.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("MC-2")
@pytest.mark.parametrize("outcomes", [[], [0.0], [1.0], [1.0, 0.0, 1.0], [0.0] * 30, [1.0] * 30])
def test_policy_confidence_is_between_0_and_1(make_policy, outcomes):
    policy = make_policy("mc2_range", outcome_window=20)
    policy._recent_outcomes = list(outcomes)

    policy.calculate_metacognitive_parameters()

    assert 0.0 <= policy.metacognitive_params["confidence"] <= 1.0


@pytest.mark.req("MC-2")
def test_policy_confidence_is_its_recent_success_rate(make_policy):
    policy = make_policy("mc2_rate", outcome_window=3)
    policy.calculate_metacognitive_parameters()
    assert policy.metacognitive_params["confidence"] == 0.5  # neutral before its first execution

    for success in (True, False, False, True, True):
        own_turn(policy, success)

    assert policy.metacognitive_params["confidence"] == pytest.approx(2 / 3)  # last 3 executions


@pytest.mark.req("MC-2")
@pytest.mark.parametrize("successes, expected_factor", [(0, 0.1), (1, 0.5), (2, 1.0), (3, 1.5), (4, 2.0)])
def test_effective_activation_is_modulated_by_the_confidence(make_policy, successes, expected_factor):
    policy = make_policy(f"mc2_modulation_{successes}", trial_turns=1, outcome_window=4)
    make_mature(policy)
    own_turn(policy, False)  # the trial turn, outside the window below
    for i in range(4):
        own_turn(policy, i < successes)

    confidence = policy.metacognitive_params["confidence"]
    assert activation(policy, cnode=0.5) == pytest.approx(0.5 * expected_factor)
    assert confidence == pytest.approx(successes / 4)
    assert expected_factor == pytest.approx(max(0.1, 2 * confidence))


@pytest.mark.req("MC-2")
@pytest.mark.parametrize("counts", [(0, 0, 0, 0), (0, 5, 3, 10), (5, 5, 0, 10), (2, 4, 1, 4), (1, 2, 1, 2)])
def test_share_against_other_processes_is_between_0_and_1(counts):
    share, factor = PolicyLearned.relative_scale(*counts)

    assert 0.0 <= share <= 1.0
    assert factor == pytest.approx(max(0.1, 2 * share))


@pytest.mark.req("MC-2")
def test_compared_policy_confidence_is_its_share_of_successes(make_policy):
    policy = make_policy("mc2_compare", compare_with="UtilityModel", trial_turns=1, min_traces=100)
    feed(policy, [step(0, 0.0, "mc2_compare"), step(1, 1.0, "mc2_compare")])  # own rate 1/2
    feed(policy, [step(i, 1.0 if i == 3 else 0.0, "UtilityModel_goal") for i in range(4)])  # rival rate 1/4
    own_turn(policy, False)  # past the trial

    factor = policy._activation_scale()

    assert policy.metacognitive_params["confidence"] == pytest.approx(2 / 3)
    assert factor == pytest.approx(4 / 3)


@pytest.mark.req("MC-2")
def test_published_activation_carries_the_confidence(make_policy):
    policy = make_policy("mc2_publish", trial_turns=1, outcome_window=4,
                         neighbors=[{"name": "cnode_a", "node_type": "CNode"}])
    make_mature(policy)
    for success in (False, True, True, False, True):
        own_turn(policy, success)
    policy.activation_inputs["cnode_a"]["data"] = Activation(activation=0.6)
    policy.activation_inputs["cnode_a"]["updated"] = True
    policy.publish_activation_topic = MagicMock(name="publisher")

    asyncio.run(policy.publish_activation_callback())

    message = policy.publish_activation_topic.publish.call_args.args[0]
    metacognition = message.metacognitive_params
    params = dict(zip(metacognition.parameter_names, metacognition.parameter_values))
    assert 0.0 <= params["confidence"] <= 1.0
    assert params["confidence"] == pytest.approx(0.75)
    assert message.activation == pytest.approx(0.6 * 1.5)


@pytest.mark.req("MC-2")
def test_without_scaling_the_confidence_is_still_the_success_rate(make_policy):
    policy = make_policy("mc2_no_scaling", scale_activation=False, outcome_window=4)
    make_mature(policy)
    for success in (False, False, False, True):
        own_turn(policy, success)

    assert activation(policy, cnode=0.5) == pytest.approx(0.5)
    assert policy.metacognitive_params["confidence"] == pytest.approx(0.25)
