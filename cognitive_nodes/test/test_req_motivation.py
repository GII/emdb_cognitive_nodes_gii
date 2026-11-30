"""
Requirement tests of the motivational system (specification sections 3.3 and 3.5): GOAL-3, MOT-3 and
MOT-6.

Drives, goals and purposes are ROS nodes: they are built for real with the ``ros_context`` fixture
and their methods are called directly, without spinning them. Topic messages are delivered by
calling the subscription callbacks, and publishers are replaced by mocks.
"""

import asyncio
from math import exp
from unittest.mock import MagicMock

import numpy as np
import pytest

from builtin_interfaces.msg import Time as TimeMsg
from cognitive_node_interfaces.msg import Activation, Evaluation, SuccessRate
from cognitive_node_interfaces.srv import IsReached, IsSatisfied, SetActivation
from core.container import Container
from core_interfaces.msg import Container as ContainerMsg
from std_msgs.msg import Float32

from cognitive_nodes.cnode import CNode
from cognitive_nodes.drive import DriveExponential, DriveLLM
from cognitive_nodes.effectance import DriveEffectanceInternal
from cognitive_nodes.goal import GoalLearnedSpace, GoalMotiven
from cognitive_nodes.novelty import DriveNovelty
from cognitive_nodes.robot_purpose import RobotPurpose

DRIVE = {"name": "drive_test", "node_type": "Drive"}
PURPOSE = {"name": "need_test", "node_type": "RobotPurpose"}


def evaluation(value, sec, drive_name="drive_test"):
    msg = Evaluation()
    msg.drive_name = drive_name
    msg.evaluation = float(value)
    msg.timestamp = TimeMsg(sec=sec)
    return msg


def set_inputs(node, values, sec=1):
    """Fill the activation inputs of a node as its subscriptions would, and mark them as updated."""
    for name, value in values.items():
        msg = Activation()
        msg.activation = float(value)
        msg.timestamp = TimeMsg(sec=sec)
        msg.node_name = name
        msg.node_type = node.activation_inputs[name]["node_type"]
        node.activation_inputs[name]["data"] = msg
        node.activation_inputs[name]["updated"] = True


def state(x, y, ts=1.0):
    container = Container("state", 1, "perception", labels=["x", "y"])
    container.push(np.array([[x, y]], dtype=float), timestamps=np.array([ts]))
    return container


def send_input(drive, value):
    drive.read_input_callback(Float32(data=float(value)))


@pytest.fixture
def make_node(ros_context):
    nodes = []

    def factory(cls, name, **params):
        node = cls(name=name, **params)
        nodes.append(node)
        return node

    yield factory
    for node in nodes:
        node.destroy_node()


@pytest.fixture
def drive(make_node):
    return make_node(
        DriveExponential,
        "drive_test",
        input_topic="drive_test/input",
        input_msg="std_msgs.msg.Float32",
        neighbors=[PURPOSE],
    )


@pytest.fixture
def learned_goal(make_node):
    """GoalLearnedSpace whose region (around (0, 0)) has been learned from three rewarded visits."""
    goal = make_node(
        GoalLearnedSpace,
        "goal_learned",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        space_parameters={"random_seed": 3},
        history_size=4,
        min_confidence=0.4,
        neighbors=[DRIVE],
    )
    for _ in range(3):
        goal.update_space(state(0.0, 0.0), 1.0)
    assert goal.learned_space
    return goal


# GOAL-3: a goal is a region of the state space whose achievement reduces at least one drive; it
# evaluates whether it has been achieved and produces a reward signal when its drive decreases


@pytest.mark.req("GOAL-3")
def test_goal_rewards_when_its_drive_decreases(make_node):
    goal = make_node(GoalMotiven, "goal_test", neighbors=[DRIVE])
    goal.read_evaluation_callback(evaluation(0.8, sec=1))
    goal.read_evaluation_callback(evaluation(0.3, sec=2))

    reward, timestamp = goal.get_reward()

    assert reward == 1.0
    assert timestamp.sec == 2


@pytest.mark.req("GOAL-3")
def test_goal_gives_a_negative_reward_when_its_drive_increases(make_node):
    goal = make_node(GoalMotiven, "goal_test", neighbors=[DRIVE])
    goal.read_evaluation_callback(evaluation(0.3, sec=1))
    goal.read_evaluation_callback(evaluation(0.8, sec=2))

    assert goal.get_reward()[0] == -1.0


@pytest.mark.req("GOAL-3")
def test_goal_reward_is_given_once(make_node):
    goal = make_node(GoalMotiven, "goal_test", neighbors=[DRIVE])
    goal.read_evaluation_callback(evaluation(0.8, sec=1))
    goal.read_evaluation_callback(evaluation(0.3, sec=2))
    goal.get_reward()

    assert goal.get_reward()[0] == 0.0


@pytest.mark.req("GOAL-3")
def test_goal_ignores_unchanged_old_and_foreign_evaluations(make_node):
    goal = make_node(GoalMotiven, "goal_test", neighbors=[DRIVE])
    goal.read_evaluation_callback(evaluation(0.8, sec=5))
    # Consume the reward of the first evaluation. Its value is not checked: it is compared with the empty
    # initial evaluation (0.0), so today it counts as an increase (-1), which the requirement does not ask.
    goal.get_reward()
    goal.read_evaluation_callback(evaluation(0.8, sec=6))  # unchanged
    goal.read_evaluation_callback(evaluation(0.1, sec=4))  # older than the last one
    goal.read_evaluation_callback(evaluation(0.1, sec=7, drive_name="other_drive"))  # not its drive

    assert goal.get_reward()[0] == 0.0


@pytest.mark.req("GOAL-3")
def test_goal_is_not_active_outside_its_domain(make_node):
    goal = make_node(
        GoalMotiven, "goal_test", neighbors=[DRIVE, {"name": "wm_test", "node_type": "WorldModel"}]
    )
    set_inputs(goal, {"drive_test": 0.7, "wm_test": 1.0})
    goal.calculate_activation(None, goal.activation_inputs)
    assert goal.activation.activation == pytest.approx(0.7)

    set_inputs(goal, {"drive_test": 0.7, "wm_test": 0.0})
    goal.calculate_activation(None, goal.activation_inputs)
    assert goal.activation.activation == -1.0


@pytest.mark.req("GOAL-3")
def test_goal_region_is_learned_from_rewarded_states(make_node):
    goal = make_node(
        GoalLearnedSpace,
        "goal_region",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        space_parameters={"random_seed": 3},
        neighbors=[DRIVE],
    )
    goal.update_space(state(0.0, 0.0), 1.0)
    goal.update_space(state(3.0, 3.0), -1.0)
    goal.update_space(state(1.0, 1.0), 0.0)  # zero reward near the region: not added

    assert goal.space.memberships.reshape(-1).tolist() == [1.0, -1.0]
    assert goal.get_expected_reward(state(0.0, 0.0)) == pytest.approx(1.0)
    assert goal.get_expected_reward(state(3.0, 3.0)) == 0.0


@pytest.mark.req("GOAL-3")
def test_goal_with_drive_rewards_and_learns_the_reached_state(make_node):
    goal = make_node(
        GoalLearnedSpace,
        "goal_region",
        space_class="cognitive_nodes.space.CentroidPointBasedSpace",
        space_parameters={"random_seed": 3},
        neighbors=[DRIVE],
    )
    goal.read_evaluation_callback(evaluation(0.9, sec=1))
    goal.read_evaluation_callback(evaluation(0.2, sec=2))

    reward, timestamp = asyncio.run(goal.get_reward(state(4.0, 4.0), state(0.0, 0.0), update_space=True))

    assert (reward, timestamp.sec) == (1.0, 2)
    assert goal.space.members.tolist() == [[0.0, 0.0]]


@pytest.mark.req("GOAL-3")
def test_learned_goal_evaluates_its_achievement_when_its_drive_is_inactive(learned_goal):
    reward, _ = asyncio.run(learned_goal.get_reward(state(5.0, 5.0), state(0.05, 0.0)))
    assert reward == 1.0


@pytest.mark.req("GOAL-3")
def test_learned_goal_is_not_achieved_by_leaving_or_staying_away_from_its_region(learned_goal):
    leaving, _ = asyncio.run(learned_goal.get_reward(state(0.0, 0.0), state(5.0, 5.0)))
    away, _ = asyncio.run(learned_goal.get_reward(state(5.0, 5.0), state(6.0, 6.0)))
    unchanged, _ = asyncio.run(learned_goal.get_reward(state(0.0, 0.0), state(0.0, 0.0)))

    assert (leaving, away, unchanged) == (0.0, 0.0, 0.0)


@pytest.mark.req("GOAL-3")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #13: is_reached applies isclose() to the "
    "(reward, timestamp) tuple of the motivated goals",
)
def test_goal_reports_that_it_has_been_reached(make_node):
    goal = make_node(GoalMotiven, "goal_test", neighbors=[DRIVE])
    goal.read_evaluation_callback(evaluation(0.8, sec=1))
    goal.read_evaluation_callback(evaluation(0.3, sec=2))
    request = IsReached.Request()
    request.old_perception = state(5.0, 5.0).to_msg()
    request.perception = state(0.0, 0.0).to_msg()

    response = asyncio.run(goal.is_reached_callback(request, IsReached.Response()))

    assert response.reached


# MOT-3: each drive evaluates, through a drive function, how far the robot is from satisfying its
# purpose (implemented part: drive functions defined by the designer, including intrinsic drives)


@pytest.mark.req("MOT-3")
@pytest.mark.parametrize("value", [0.0, 0.1, 0.4, 0.7])
def test_exponential_drive_function(drive, value):
    send_input(drive, value)
    assert drive.evaluation.evaluation == pytest.approx(exp(-5 * value), rel=1e-6)


@pytest.mark.req("MOT-3")
def test_drive_evaluation_falls_as_the_robot_approaches_satisfaction(drive):
    evaluations = []
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        send_input(drive, value)
        evaluations.append(drive.evaluation.evaluation)

    assert evaluations == sorted(evaluations, reverse=True)
    assert evaluations[0] == pytest.approx(1.0)
    assert evaluations[-1] == 0.0


@pytest.mark.req("MOT-3")
def test_drive_minimum_evaluation_and_negative_input(make_node):
    drive = make_node(
        DriveExponential, "drive_min", input_topic="drive_min/input", input_msg="std_msgs.msg.Float32",
        min_eval=0.2,
    )
    send_input(drive, 0.9)
    assert drive.evaluation.evaluation == pytest.approx(0.8 * exp(-4.5) + 0.2, rel=1e-6)
    send_input(drive, -1.0)
    assert drive.evaluation.evaluation == 1.0


@pytest.mark.req("MOT-3")
def test_drive_rewards_when_its_evaluation_decreases(drive):
    send_input(drive, 0.0)
    send_input(drive, 0.5)
    assert drive.get_reward()[0] == 1.0
    assert drive.get_reward()[0] == 0.0

    send_input(drive, 0.1)
    assert drive.get_reward()[0] == 0.0


@pytest.mark.req("MOT-3")
def test_drive_evaluation_is_published(drive):
    drive.evaluation_publisher = MagicMock()
    send_input(drive, 0.5)

    drive.publish_evaluation_callback()

    published = drive.evaluation_publisher.publish.call_args.args[0]
    assert published.drive_name == "drive_test"
    assert published.evaluation == pytest.approx(exp(-2.5), rel=1e-6)


@pytest.mark.req("MOT-3")
def test_novelty_drive_is_never_satisfied(make_node):
    drive = make_node(DriveNovelty, "drive_novelty")
    assert drive.evaluate().evaluation == 1.0


@pytest.mark.req("MOT-3")
def test_internal_effectance_drive_is_unsatisfied_by_a_learned_pnode_without_goal(make_node):
    drive = make_node(DriveEffectanceInternal, "drive_effectance", ltm_id="ltm_test", min_confidence=0.5)
    assert drive.evaluate().evaluation == 0.0

    drive.pnode_success_callback(SuccessRate(node_name="pnode_a", success_rate=0.6, flag=False))
    assert drive.evaluate().evaluation == 1.0

    drive.pnode_success_callback(SuccessRate(node_name="pnode_a", success_rate=0.6, flag=True))
    assert drive.evaluate().evaluation == 0.0


@pytest.mark.req("MOT-3")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: tareas_pendientes.md §1 #3: DriveLLM subscribes to perceptions with "
    "PerceptionStamped, but perceptions publish core_interfaces/Container",
)
def test_generated_drive_reads_the_perceptions_as_published(make_node):
    drive = make_node(DriveLLM, "drive_llm", drive_function="1 - ball.x")
    assert drive.input_subscriptions[0].msg_type is ContainerMsg


# MOT-6: an unsatisfied purpose activates its drive according to its importance and to how far it
# is from satisfaction; this activation propagates through the goal structure down to the C-nodes


@pytest.mark.req("MOT-6")
def test_purpose_activation_is_its_weight(make_node):
    purpose = make_node(RobotPurpose, "need_test", weight=0.6, drive_id="drive_test", purpose_type="Need")
    assert purpose.calculate_activation().activation == pytest.approx(0.6)

    request = SetActivation.Request()
    request.activation = 0.9
    assert purpose.set_activation_callback(request, SetActivation.Response()).set
    assert purpose.calculate_activation().activation == pytest.approx(0.9)


@pytest.mark.req("MOT-6")
def test_purpose_is_satisfied_when_its_drive_evaluation_is_zero(make_node):
    purpose = make_node(RobotPurpose, "need_test", weight=0.6, drive_id="drive_test", purpose_type="Need")
    purpose.read_evaluation_callback(evaluation(0.4, sec=1))
    assert not purpose.calculate_satisfaction()

    purpose.read_evaluation_callback(evaluation(0.0, sec=2))
    request = IsSatisfied.Request()
    request.timestamp = TimeMsg(sec=1)
    response = purpose.get_satisfaction_callback(request, IsSatisfied.Response())
    assert response.satisfied
    assert response.updated
    assert response.purpose_type == "Need"


@pytest.mark.req("MOT-6")
@pytest.mark.parametrize("weight, value", [(1.0, 0.0), (0.6, 0.0), (0.6, 0.3), (0.2, 0.5)])
def test_drive_activation_combines_purpose_weight_and_distance_to_satisfaction(drive, weight, value):
    set_inputs(drive, {"need_test": weight})
    send_input(drive, value)

    result = drive.calculate_activation(activation_list=drive.activation_inputs)

    assert result.activation == pytest.approx(weight * exp(-5 * value), rel=1e-5)


@pytest.mark.req("MOT-6")
def test_satisfied_purpose_does_not_activate_its_drive(drive):
    set_inputs(drive, {"need_test": 1.0})
    send_input(drive, 1.0)
    assert drive.calculate_activation(activation_list=drive.activation_inputs).activation == 0.0


@pytest.mark.req("MOT-6")
def test_more_important_purpose_activates_its_drive_more(make_node):
    drives = []
    for name, weight in (("drive_low", 0.3), ("drive_high", 0.9)):
        drive = make_node(
            DriveExponential, name, input_topic=f"{name}/input", input_msg="std_msgs.msg.Float32",
            neighbors=[{"name": f"need_{name}", "node_type": "RobotPurpose"}],
        )
        set_inputs(drive, {f"need_{name}": weight})
        send_input(drive, 0.2)
        drives.append(drive.calculate_activation(activation_list=drive.activation_inputs).activation)

    assert drives[1] > drives[0] > 0.0


@pytest.mark.req("MOT-6")
def test_drive_publishes_its_activation_after_new_input(drive):
    drive.publish_activation_topic = MagicMock()
    set_inputs(drive, {"need_test": 0.5})

    send_input(drive, 0.0)
    asyncio.run(drive.publish_activation_callback())

    published = drive.publish_activation_topic.publish.call_args.args[0]
    assert published.activation == pytest.approx(0.5)
    assert not drive.input_flag


@pytest.mark.req("MOT-6")
def test_goal_activation_follows_its_drive_and_attenuates_through_subgoals(make_node):
    goal = make_node(GoalMotiven, "goal_test", neighbors=[DRIVE])
    set_inputs(goal, {"drive_test": 0.4})
    goal.calculate_activation(None, goal.activation_inputs)
    assert goal.activation.activation == pytest.approx(0.4)

    subgoal = make_node(
        GoalMotiven, "subgoal_test", attenuation=0.5, neighbors=[{"name": "goal_test", "node_type": "Goal"}]
    )
    set_inputs(subgoal, {"goal_test": 0.4})
    subgoal.calculate_activation(None, subgoal.activation_inputs)
    assert subgoal.activation.activation == pytest.approx(0.2)


@pytest.mark.req("MOT-6", "CN-2")
def test_purpose_activation_propagates_down_to_the_cnode(make_node, drive):
    purpose = make_node(RobotPurpose, "need_test", weight=0.8, drive_id="drive_test", purpose_type="Need")
    goal = make_node(GoalMotiven, "goal_test", neighbors=[DRIVE])
    cnode = make_node(
        CNode,
        "cnode_test",
        neighbors=[
            {"name": "goal_test", "node_type": "Goal"},
            {"name": "wm_test", "node_type": "WorldModel"},
            {"name": "pnode_test", "node_type": "PNode"},
        ],
    )

    set_inputs(drive, {"need_test": purpose.calculate_activation().activation})
    send_input(drive, 0.1)
    drive_activation = drive.calculate_activation(activation_list=drive.activation_inputs).activation
    set_inputs(goal, {"drive_test": drive_activation})
    goal.calculate_activation(None, goal.activation_inputs)
    set_inputs(cnode, {"goal_test": goal.activation.activation, "wm_test": 1.0, "pnode_test": 0.5})
    result = asyncio.run(cnode.calculate_activation(activation_list=cnode.activation_inputs))

    assert result.activation == pytest.approx(0.8 * exp(-0.5) * 0.5, rel=1e-5)
