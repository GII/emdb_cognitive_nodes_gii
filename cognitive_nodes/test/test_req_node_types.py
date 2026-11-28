"""
Requirement tests of the node types (specification section 4.3), with real nodes spinning in a graph:
NODE-2 and NODE-5.

Each test builds real cognitive nodes, adds them to the ``ros_graph`` executor and talks to them only
through their ROS services and topics, from the client node of the graph. Sensors and the robot are
doubles: small nodes that publish a reading periodically or answer the execution of a policy. The
utility models create a ``Deliberation`` process that needs an LTM; it is out of the scope of these
tests (see the deliberation tests of cognitive_processes), so the ``no_deliberation`` fixture replaces
it with a mock.
"""

import itertools
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from rclpy.node import Node
from std_msgs.msg import Float32, String

from cognitive_node_interfaces.msg import Activation, SuccessRate
from cognitive_node_interfaces.srv import (
    AddPoints, AddTrace, Execute, GetActivation, GetInformation, IsSatisfied, Policy as PolicySrv, Predict,
    PredictUtility, SendSpace, SetActivation,
)
from core.container import Container
from core_interfaces.msg import Container as ContainerMsg

from cognitive_nodes import utility_model
from cognitive_nodes.cnode import CNode
from cognitive_nodes.drive import DriveExponential
from cognitive_nodes.episode import Episode, container_msg_to_episode, episode_obj_to_msg
from cognitive_nodes.goal import GoalLearnedSpace, GoalMotiven
from cognitive_nodes.perception import DiscreteEventSimulatorPerception
from cognitive_nodes.pnode import PNode
from cognitive_nodes.policy import PolicyAsync, PolicyBlocking
from cognitive_nodes.robot_purpose import AlignmentMission, RobotPurpose
from cognitive_nodes.utility_model import LearnedUtilityModel, UtilityModel
from cognitive_nodes.world_model import WorldModel, WorldModelLearned

SEED = 7
SPACE = "cognitive_nodes.space.CentroidPointBasedSpace"
CONTROL = {
    "episodes_topic": "test_node_types/episodes",
    "episodes_msg": "core_interfaces.msg.Container",
}
_names = itertools.count()


# ---------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------


def unique(base):
    """A node name not used before in this run: the graph of a test does not see the nodes of another."""
    return f"{base}_{next(_names)}"


class SensorDouble(Node):
    """Double of a sensor (or of a drive input): publishes ``value`` as a Float32 every ``period`` s."""

    def __init__(self, topic, value, period=0.02):
        super().__init__(unique("sensor_double"))
        self.value = value
        self.publisher = self.create_publisher(Float32, topic, 10)
        self.timer = self.create_timer(period, self.tick)

    def tick(self):
        self.publisher.publish(Float32(data=float(self.value)))


class RobotDouble(Node):
    """Double of the robot that executes blocking policies: answers ``service`` after ``delay`` s."""

    def __init__(self, service, delay=0.2):
        super().__init__(unique("robot_double"))
        self.delay = delay
        self.executed = []
        self.service = self.create_service(PolicySrv, service, self.execute)

    def execute(self, request, response):
        time.sleep(self.delay)
        self.executed.append((request.policy, time.monotonic()))
        response.success = True
        return response


def make_container(name, container_type, labels, rows, t0=0.0):
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    container = Container(name, len(rows), container_type, labels=list(labels))
    container.push(rows, timestamps=np.arange(len(rows), dtype=float) + t0)
    return container


def points(rows, labels=("x", "y")):
    return make_container("points", "perception", labels, rows).to_msg()


def transition(old_x, action, new_x, t=0.0):
    """One-row episode of a 1-D world: perception ``x`` and action ``a``."""
    return Episode(
        old_perception=make_container("p", "perception", ["x"], [[old_x]], t),
        action=make_container("a", "action", ["a"], [[action]], t),
        perception=make_container("p", "perception", ["x"], [[new_x]], t),
        parent_policy="some_skill",
    )


def dynamics(x, a):
    """Dynamics of the 1-D world."""
    return 0.5 * x + 0.5 * a


def wait_for_activation(graph, name, condition=lambda msg: True, timeout=10.0):
    """Collect the activation of a node and return the first message that meets the condition."""
    received = graph.subscribe(Activation, f"cognitive_node/{name}/activation")
    graph.wait_for(lambda: any(condition(msg) for msg in received), timeout,
                   message=f"an activation of {name} that meets the condition")
    return next(msg for msg in received if condition(msg))


@pytest.fixture
def make(ros_graph):
    """Build a node, add it to the graph and return it (the graph destroys it at the end of the test)."""
    def factory(cls, *args, **params):
        return ros_graph.add(cls(*args, **params))
    return factory


@pytest.fixture
def no_deliberation(monkeypatch):
    """Replace the Deliberation process of the utility models with a mock (it needs a running LTM)."""
    monkeypatch.setattr(utility_model, "Deliberation", MagicMock(name="Deliberation"))
    monkeypatch.setattr(utility_model.UtilityModel, "spin_deliberation", lambda self: None)


# Representative class of each type of node, built with the minimal parameters it needs
def build_perception(name):
    return DiscreteEventSimulatorPerception(
        name=name, default_msg="std_msgs.msg.Float32", default_topic=f"test_node_types/{name}/sensor")


def build_need(name):
    return RobotPurpose(name=name, weight=0.3, drive_id=f"{name}_drive", purpose_type="Need")


def build_mission(name):
    return AlignmentMission(name=name, weight=0.6, drive_id=f"{name}_drive", purpose_type="Mission")


def build_drive(name):
    return DriveExponential(name=name, input_topic=f"test_node_types/{name}/input",
                            input_msg="std_msgs.msg.Float32")


def build_goal(name):
    return GoalMotiven(name=name)


def build_pnode(name):
    return PNode(name=name, space_class=SPACE, random_seed=SEED)


def build_cnode(name):
    return CNode(name=name)


def build_world_model(name):
    return WorldModel(name=name)


def build_utility_model(name):
    return UtilityModel(name=name, Control=CONTROL)


def build_policy(name):
    return PolicyAsync(name=name, publisher_msg="std_msgs.msg.String",
                       publisher_topic=f"test_node_types/{name}/run")


NODE_TYPES = [
    ("perception", build_perception, "Perception"),
    ("need", build_need, "RobotPurpose"),
    ("mission", build_mission, "RobotPurpose"),
    ("drive", build_drive, "Drive"),
    ("goal", build_goal, "Goal"),
    ("pnode", build_pnode, "PNode"),
    ("cnode", build_cnode, "CNode"),
    ("world_model", build_world_model, "WorldModel"),
    ("utility_model", build_utility_model, "UtilityModel"),
    ("policy", build_policy, "Policy"),
]


# ---------------------------------------------------------------------------------------------------------
# NODE-2: there are implementations of perceptions, needs and missions, drives, goals, P-nodes, C-nodes, world
# models, utility models and policies.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("NODE-2")
@pytest.mark.parametrize("kind, build, node_type", NODE_TYPES, ids=[kind for kind, _, _ in NODE_TYPES])
def test_node_of_each_type_joins_the_graph_and_publishes_its_activation(
        ros_graph, no_deliberation, kind, build, node_type):
    name = unique(f"node2_{kind}")
    ros_graph.add(build(name))

    information = ros_graph.call(GetInformation, f"cognitive_node/{name}/get_information")
    activation = wait_for_activation(ros_graph, name)

    assert (information.node_name, information.node_type) == (name, node_type)
    assert (activation.node_name, activation.node_type) == (name, node_type)


@pytest.mark.req("NODE-2")
@pytest.mark.parametrize("build, purpose_type", [(build_need, "Need"), (build_mission, "Mission")])
def test_needs_and_missions_are_purposes_of_their_own_kind(make, ros_graph, build, purpose_type):
    name = unique(f"node2_{purpose_type.lower()}")
    purpose = make(build, name)

    satisfaction = ros_graph.call(IsSatisfied, f"robot_purpose/{name}/get_satisfaction")
    activation = wait_for_activation(ros_graph, name)

    assert satisfaction.purpose_type == purpose_type
    assert activation.activation == pytest.approx(purpose.activation.activation)  # its weight


@pytest.mark.req("NODE-2")
def test_perception_publishes_its_readings_as_a_container(make, ros_graph):
    name = unique("node2_reading")
    make(build_perception, name)
    readings = ros_graph.subscribe(ContainerMsg, f"perception/{name}/value")
    ros_graph.add(SensorDouble(f"test_node_types/{name}/sensor", 0.25))

    ros_graph.wait_for(lambda: readings, message="a reading of the perception")

    reading = Container.from_msg(readings[-1])
    assert isinstance(readings[-1], ContainerMsg)
    assert (reading.name, reading.container_type) == (name, "perception")
    assert reading.feature_labels == ["data"]
    assert reading.read().values.tolist() == [[0.25]]


@pytest.mark.req("NODE-2")
def test_purpose_drive_and_goal_pass_the_activation_on(make, ros_graph):
    need, drive, goal = unique("node2_chain_need"), unique("node2_chain_drive"), unique("node2_chain_goal")
    input_topic = f"test_node_types/{drive}/input"
    make(RobotPurpose, name=need, weight=0.7, drive_id=drive, purpose_type="Need")
    make(DriveExponential, name=drive, input_topic=input_topic, input_msg="std_msgs.msg.Float32",
         neighbors=[{"name": need, "node_type": "RobotPurpose"}])
    make(GoalMotiven, name=goal, neighbors=[{"name": drive, "node_type": "Drive"}])
    ros_graph.add(SensorDouble(input_topic, 0.0))  # drive input 0: evaluation 1, the need is not satisfied

    goal_activation = wait_for_activation(ros_graph, goal, lambda msg: msg.activation > 0.0)
    drive_activation = wait_for_activation(ros_graph, drive, lambda msg: msg.activation > 0.0)

    assert drive_activation.activation == pytest.approx(0.7)  # weight of the need x evaluation of the drive
    assert goal_activation.activation == pytest.approx(0.7)


@pytest.mark.req("NODE-2")
def test_perception_pnode_cnode_and_policy_pass_the_activation_on(make, ros_graph):
    sensor, pnode, wm = unique("node2_ctx_sensor"), unique("node2_ctx_pnode"), unique("node2_ctx_wm")
    cnode, policy = unique("node2_ctx_cnode"), unique("node2_ctx_policy")
    make(build_perception, sensor)
    ros_graph.add(SensorDouble(f"test_node_types/{sensor}/sensor", 0.4))
    make(PNode, name=pnode, space_class=SPACE, random_seed=SEED,
         neighbors=[{"name": sensor, "node_type": "Perception"}])
    make(WorldModel, name=wm)
    make(CNode, name=cnode, neighbors=[{"name": wm, "node_type": "WorldModel"},
                                       {"name": pnode, "node_type": "PNode"}])
    make(PolicyAsync, name=policy, publisher_msg="std_msgs.msg.String",
         publisher_topic=f"test_node_types/{policy}/run", neighbors=[{"name": cnode, "node_type": "CNode"}])
    ros_graph.call(SetActivation, f"world_model/{wm}/set_activation", activation=0.8)
    # The current perception becomes a point of the P-node: its activation goes up to 1
    added = ros_graph.call(AddPoints, f"pnode/{pnode}/add_points",
                           points=points([[0.4]], labels=[f"{sensor}:data"]), confidences=[1.0])
    assert added.added

    cnode_activation = wait_for_activation(ros_graph, cnode, lambda msg: msg.activation > 0.5)
    policy_activation = wait_for_activation(ros_graph, policy, lambda msg: msg.activation > 0.5)

    assert cnode_activation.activation == pytest.approx(0.8, abs=1e-3)  # 0.8 (world model) x 1.0 (P-node)
    assert policy_activation.activation == pytest.approx(0.8, abs=1e-3)


# ---------------------------------------------------------------------------------------------------------
# NODE-5: nodes offer the services of their type: world models and utility models offer prediction or
# evaluation; policies offer execution; P-nodes and goals accept new points for their perceptual spaces.
# ---------------------------------------------------------------------------------------------------------


class AdditiveWorldModel(WorldModel):
    """Hand-coded world model of the 1-D world: x' = 0.5 * x + 0.5 * a."""

    def predict(self, input_episodes):
        x = input_episodes.old_perception.read().values
        a = input_episodes.action.read().values
        return Episode(perception=make_container("p", "perception", ["x"], dynamics(x, a)))


def prediction_request(xs, actions):
    inputs = Episode(old_perception=make_container("p", "perception", ["x"], [[x] for x in xs]),
                     action=make_container("a", "action", ["a"], [[a] for a in actions]))
    return Predict.Request(input_episodes=episode_obj_to_msg(inputs))


def predicted_xs(response):
    return container_msg_to_episode(response.output_episodes).perception.read().values.reshape(-1)


@pytest.mark.req("NODE-5")
def test_base_world_model_predicts_through_its_service(make, ros_graph):
    name = unique("node5_wm_base")
    make(WorldModel, name=name)

    request = prediction_request([0.1, 0.7], [0.9, 0.2])
    response = ros_graph.call(Predict, f"world_model/{name}/predict", request)

    assert predicted_xs(response).tolist() == pytest.approx([0.1, 0.7])  # the base model predicts no change


@pytest.mark.req("NODE-5")
def test_hand_coded_world_model_predicts_the_effect_of_actions_through_its_service(make, ros_graph):
    name = unique("node5_wm_custom")
    make(AdditiveWorldModel, name=name)

    request = prediction_request([0.2, 0.8], [0.6, 0.0])
    response = ros_graph.call(Predict, f"world_model/{name}/predict", request)

    assert predicted_xs(response).tolist() == pytest.approx([0.4, 0.4])


@pytest.mark.req("NODE-5")
def test_learned_world_model_predicts_through_its_service_what_it_learned_from_the_episodes(make, ros_graph):
    name = unique("node5_wm_learned")
    topic = f"test_node_types/{name}/episodes"
    wm = make(WorldModelLearned, name=name, episodes_topic=topic, main_size=40, secondary_size=5,
              train_sample=40, train_split=1.0, validation_split=0.0, random_seed=SEED,
              learner_params=dict(hidden_layers=[16], epochs=100, batch_size=8, learning_rate=0.01))
    publisher = ros_graph.publisher(ContainerMsg, topic)
    ros_graph.wait_for(lambda: publisher.get_subscription_count() > 0, message="the episode subscription")
    rng = np.random.default_rng(SEED)
    for i, (x, a) in enumerate(rng.uniform(0.0, 1.0, (40, 2))):
        publisher.publish(episode_obj_to_msg(transition(x, a, dynamics(x, a), t=float(i))))
        ros_graph.wait_for(lambda: wm.episodic_buffer.main_size == i + 1,
                           message=f"episode {i} in the buffer")
    ros_graph.wait_for(lambda: wm.learner.configured, timeout=30.0, message="the training of the world model")

    xs, actions = rng.uniform(0.0, 1.0, (2, 20))
    response = ros_graph.call(Predict, f"world_model/{name}/predict", prediction_request(xs, actions))

    predicted = predicted_xs(response)
    assert len(predicted) == 20
    expected = dynamics(xs, actions)
    assert np.mean(np.abs(predicted - expected)) < 0.5 * np.mean(np.abs(xs - expected))  # vs. no change


def states(xs):
    """Episode with one row per state ``x``: the states whose utility is asked."""
    return Episode(perception=make_container("p", "perception", ["x"], [[x] for x in xs]))


@pytest.mark.req("NODE-5")
def test_utility_model_evaluates_states_through_its_service(make, ros_graph, no_deliberation):
    name = unique("node5_um_base")
    um = make(UtilityModel, name=name, Control=CONTROL)
    um.episodic_buffer.configure_labels(states([0.0]))  # done by its deliberation process when it starts

    response = ros_graph.call(PredictUtility, f"utility_model/{name}/predict",
                              input_episodes=episode_obj_to_msg(states([0.1, 0.5, 0.9])))

    assert list(response.expected_utilities) == [1.0, 1.0, 1.0]  # constant utility of the base model


@pytest.mark.req("NODE-5")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #36: the predict service of LearnedUtilityModel does not answer: "
           "predict returns an (n, 1) array and UtilityModel.predict_callback assigns its tolist() "
           "(a list of lists) to the float32[] expected_utilities, which raises in the service callback",
)
def test_learned_utility_model_evaluates_states_through_its_service(make, ros_graph, no_deliberation):
    name = unique("node5_um_learned")
    um = make(LearnedUtilityModel, name=name, trace_length=6, min_traces=1, train_every=1, train_traces=5,
              max_traces=50, validation_split=0.0, hidden_layers=[16], epochs=80, batch_size=8,
              learning_rate=0.01, random_seed=SEED, Control=CONTROL)
    trace = episode_obj_to_msg(states([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))  # a trace that reaches the goal at 1.0
    for _ in range(8):
        assert ros_graph.call(AddTrace, f"utility_model/{name}/add_trace", episodes=trace, reward=1.0).added
    um.train_step()  # in operation, the training runs after each deliberation or new trace

    response = ros_graph.call(PredictUtility, f"utility_model/{name}/predict", timeout=3.0,
                              input_episodes=episode_obj_to_msg(states([0.0, 0.5, 1.0])))

    utilities = list(response.expected_utilities)
    assert len(utilities) == 3
    assert utilities[0] < utilities[1] < utilities[2]


@pytest.mark.req("NODE-5")
def test_async_policy_executes_through_its_service(make, ros_graph):
    name = unique("node5_policy_async")
    policy = make(PolicyAsync, name=name, publisher_msg="std_msgs.msg.String",
                  publisher_topic=f"test_node_types/{name}/run")
    commands = ros_graph.subscribe(String, f"test_node_types/{name}/run")
    ros_graph.wait_for(lambda: policy.publisher.get_subscription_count() > 0,
                       message="the command subscription")

    response = ros_graph.call(Execute, f"policy/{name}/execute")

    assert response.policy == name
    ros_graph.wait_for(lambda: commands, message="the command of the policy")
    assert [msg.data for msg in commands] == [name]


@pytest.mark.req("NODE-5")
def test_blocking_policy_executes_through_its_service_and_waits_for_the_robot(make, ros_graph):
    name = unique("node5_policy_blocking")
    robot = ros_graph.add(RobotDouble(f"test_node_types/{name}/robot", delay=0.3))
    make(PolicyBlocking, name=name, service_msg="cognitive_node_interfaces.srv.Policy",
         service_name=f"test_node_types/{name}/robot")

    response = ros_graph.call(Execute, f"policy/{name}/execute")
    answered = time.monotonic()

    assert response.policy == name
    assert [policy for policy, _ in robot.executed] == [name]
    assert robot.executed[0][1] <= answered  # the policy answered after the robot finished


@pytest.mark.req("NODE-5")
def test_pnode_accepts_points_through_its_service_and_its_activation_follows(make, ros_graph):
    sensor, pnode = unique("node5_pnode_sensor"), unique("node5_pnode")
    make(build_perception, sensor)
    ros_graph.add(SensorDouble(f"test_node_types/{sensor}/sensor", 0.6))
    make(PNode, name=pnode, space_class=SPACE, random_seed=SEED,
         neighbors=[{"name": sensor, "node_type": "Perception"}])
    before = wait_for_activation(ros_graph, pnode, lambda msg: msg.timestamp.sec > 0)
    assert before.activation == 0.0  # empty perceptual space

    response = ros_graph.call(AddPoints, f"pnode/{pnode}/add_points",
                              points=points([[0.6]], labels=[f"{sensor}:data"]), confidences=[1.0])

    assert response.added
    after = wait_for_activation(ros_graph, pnode, lambda msg: msg.activation > 0.0)
    assert after.activation == pytest.approx(1.0)


@pytest.mark.req("NODE-5")
def test_pnode_accepts_anti_points_through_its_service(make, ros_graph):
    name = unique("node5_pnode_anti")
    make(PNode, name=name, space_class=SPACE, random_seed=SEED)
    service = f"pnode/{name}/add_points"

    class_points = points([[0.0, 0.0], [1.0, 1.0]])
    assert ros_graph.call(AddPoints, service, points=class_points, confidences=[1.0, 1.0]).added
    assert ros_graph.call(AddPoints, service, points=points([[3.0, 3.0]]), confidences=[-1.0]).added

    activation = ros_graph.call(GetActivation, f"cognitive_node/{name}/get_activation",
                                perception=points([[0.0, 0.0], [3.0, 3.0]])).activation
    assert list(activation) == pytest.approx([1.0, -1.0])  # in the class / anti-point


@pytest.mark.req("NODE-5")
@pytest.mark.parametrize("service, build", [
    ("pnode/{}/add_points", lambda name: PNode(name=name, space_class=SPACE, random_seed=SEED)),
    ("goal/{}/add_points", lambda name: GoalLearnedSpace(name=name, space_class=SPACE, random_seed=SEED)),
], ids=["pnode", "goal"])
def test_points_without_one_confidence_each_are_rejected(ros_graph, service, build):
    name = unique("node5_reject")
    node = ros_graph.add(build(name))

    response = ros_graph.call(AddPoints, service.format(name), points=points([[0.0, 0.0], [1.0, 1.0]]),
                              confidences=[1.0])

    assert not response.added
    assert node.space.size == 0


@pytest.mark.req("NODE-5")
def test_goal_accepts_points_through_its_service(make, ros_graph):
    name = unique("node5_goal")
    goal = make(GoalLearnedSpace, name=name, space_class=SPACE, space_parameters={"random_seed": 3},
                history_size=4, min_confidence=0.4)
    confidences = ros_graph.subscribe(SuccessRate, f"goal/{name}/confidence")
    ros_graph.wait_for(lambda: goal.success_publisher.get_subscription_count() > 0,
                       message="the confidence subscription")
    space_before = ros_graph.call(SendSpace, f"goal/{name}/send_space").space

    response = ros_graph.call(AddPoints, f"goal/{name}/add_points", points=points([[0.0, 0.0]]),
                              confidences=[1.0])

    assert response.added
    assert space_before.n_rows == 0
    space_after = Container.from_msg(ros_graph.call(SendSpace, f"goal/{name}/send_space").space)
    assert len(space_after) == 1
    probe = make_container("probe", "perception", ["x", "y"], [[0.0, 0.0], [4.0, 4.0]])
    inside, outside = goal.get_expected_reward(probe)
    assert inside == pytest.approx(1.0) and outside < inside
    ros_graph.wait_for(lambda: confidences, message="the confidence of the goal")
