"""
Requirement tests of the C-nodes (specification section 3.7): CN-2.

``CNode`` and ``Policy`` are ROS nodes: they are built for real with the ``ros_context`` fixture and
their methods are called directly, without spinning them. Service clients and publishers are
replaced by mocks.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from builtin_interfaces.msg import Time as TimeMsg
from cognitive_node_interfaces.msg import Activation
from core.container import Container
from cognitive_nodes.cnode import CNode, CNodeWorldPreactive
from cognitive_nodes.policy import Policy

NEIGHBORS = [
    {"name": "wm", "node_type": "WorldModel"},
    {"name": "goal", "node_type": "Goal"},
    {"name": "pnode", "node_type": "PNode"},
]


def activation(value, sec=1, nanosec=0, name="", node_type=""):
    msg = Activation()
    msg.activation = float(value)
    msg.timestamp = TimeMsg(sec=sec, nanosec=nanosec)
    msg.node_name = name
    msg.node_type = node_type
    return msg


def set_inputs(node, values, timestamps=None):
    """Fill the activation inputs of a node as its subscriptions would, and mark them as updated."""
    timestamps = timestamps or {name: (1, 0) for name in values}
    for name, value in values.items():
        sec, nanosec = timestamps[name]
        node_type = node.activation_inputs[name]["node_type"]
        node.activation_inputs[name]["data"] = activation(value, sec, nanosec, name, node_type)
        node.activation_inputs[name]["updated"] = True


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
def cnode(make_node):
    return make_node(CNode, "cnode_test", neighbors=NEIGHBORS)


# CN-2: the activation of a C-node is the product of the activations of its world model, goal and
# P-node, and it is propagated to the associated skill


@pytest.mark.req("CN-2")
def test_cnode_listens_to_its_world_model_goal_and_pnode(cnode):
    assert set(cnode.activation_inputs) == {"wm", "goal", "pnode"}


@pytest.mark.req("CN-2")
@pytest.mark.parametrize(
    "wm, goal, pnode",
    [(1.0, 1.0, 1.0), (1.0, 0.8, 0.5), (0.5, 0.5, 0.5), (0.9, 0.3, 0.7), (1.0, 1.0, 0.0), (0.0, 1.0, 1.0)],
)
def test_cnode_activation_is_the_product_of_its_inputs(cnode, wm, goal, pnode):
    set_inputs(cnode, {"wm": wm, "goal": goal, "pnode": pnode})

    result = asyncio.run(cnode.calculate_activation(activation_list=cnode.activation_inputs))

    assert result.activation == pytest.approx(wm * goal * pnode, abs=1e-6)


@pytest.mark.req("CN-2")
def test_any_inactive_input_deactivates_the_cnode(cnode):
    for inactive in ("wm", "goal", "pnode"):
        values = {"wm": 0.9, "goal": 0.9, "pnode": 0.9}
        values[inactive] = 0.0
        set_inputs(cnode, values)
        result = asyncio.run(cnode.calculate_activation(activation_list=cnode.activation_inputs))
        assert result.activation == 0.0, inactive


@pytest.mark.req("CN-2")
def test_cnode_activation_takes_the_oldest_input_timestamp(cnode):
    set_inputs(
        cnode,
        {"wm": 1.0, "goal": 0.5, "pnode": 0.5},
        timestamps={"wm": (5, 0), "goal": (3, 200), "pnode": (4, 0)},
    )

    result = asyncio.run(cnode.calculate_activation(activation_list=cnode.activation_inputs))

    assert (result.timestamp.sec, result.timestamp.nanosec) == (3, 200)


@pytest.mark.req("CN-2")
def test_cnode_publishes_the_product_once_every_input_is_updated(cnode):
    cnode.publish_activation_topic = MagicMock()
    set_inputs(cnode, {"wm": 1.0, "goal": 0.6, "pnode": 0.5})
    cnode.activation_inputs["pnode"]["updated"] = False

    asyncio.run(cnode.publish_activation_callback())
    cnode.publish_activation_topic.publish.assert_not_called()

    cnode.activation_inputs["pnode"]["updated"] = True
    asyncio.run(cnode.publish_activation_callback())
    published = cnode.publish_activation_topic.publish.call_args.args[0]
    assert published.activation == pytest.approx(0.3, abs=1e-6)
    assert not any(entry["updated"] for entry in cnode.activation_inputs.values())


@pytest.mark.req("CN-2")
def test_cnode_activation_for_a_perception_asks_its_neighbors_except_the_policy(make_node):
    cnode = make_node(
        CNode, "cnode_ask", neighbors=NEIGHBORS + [{"name": "policy", "node_type": "Policy"}]
    )
    answers = {"wm": 1.0, "goal": 0.5, "pnode": 0.4, "policy": 0.1}
    clients = {}
    for name, value in answers.items():
        client = MagicMock()
        client.send_request_async = AsyncMock(return_value=activation(value))
        clients[name] = client
        cnode.node_clients[f"cognitive_node/{name}/get_activation"] = client
    reading = Container("sensor", 1, "perception", labels=["x"])
    reading.push(np.array([[0.0]]), timestamps=np.array([1.0]))

    result = asyncio.run(cnode.calculate_activation(perception=reading))

    assert result.activation == pytest.approx(0.2, abs=1e-6)
    for name in ("wm", "goal", "pnode"):
        clients[name].send_request_async.assert_awaited_once()
    clients["policy"].send_request_async.assert_not_awaited()


@pytest.mark.req("CN-2")
def test_cnode_activation_is_propagated_to_its_skill(make_node):
    policy = make_node(
        Policy,
        "policy_test",
        neighbors=[{"name": "cnode_a", "node_type": "CNode"}, {"name": "cnode_b", "node_type": "CNode"}],
    )
    set_inputs(policy, {"cnode_a": 0.3, "cnode_b": 0.7})

    result = asyncio.run(policy.calculate_activation(activation_list=policy.activation_inputs))

    assert result.activation == pytest.approx(0.7, abs=1e-6)


@pytest.mark.req("CN-2")
def test_skill_asks_its_cnodes_for_the_activation_of_a_perception(make_node):
    policy = make_node(Policy, "policy_ask", neighbors=[{"name": "cnode_a", "node_type": "CNode"}])
    client = MagicMock()
    client.send_request_async = AsyncMock(return_value=activation(0.45))
    policy.node_clients["cognitive_node/cnode_a/get_activation"] = client
    reading = Container("sensor", 1, "perception", labels=["x"])
    reading.push(np.array([[0.0]]), timestamps=np.array([1.0]))

    asyncio.run(policy.calculate_activation(perception=reading))

    client.send_request_async.assert_awaited_once()
    assert policy.activation.activation == pytest.approx(0.45, abs=1e-6)


@pytest.mark.req("CN-2")
def test_preactive_cnode_keeps_the_product_while_its_world_model_is_active(make_node):
    # CNodeWorldPreactive only departs from the product when the world model is inactive (activation 0)
    cnode = make_node(CNodeWorldPreactive, "cnode_preactive", neighbors=NEIGHBORS, preactive_factor=0.5)
    set_inputs(cnode, {"wm": 0.8, "goal": 0.5, "pnode": 0.5})

    result = asyncio.run(cnode.calculate_activation(activation_list=cnode.activation_inputs))

    assert result.activation == pytest.approx(0.2, abs=1e-6)
