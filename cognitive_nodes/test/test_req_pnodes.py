"""
Requirement tests of the P-nodes (specification section 3.6): PN-1 and PN-2.

The spaces of ``cognitive_nodes.space`` are used as plain objects. ``PNode`` is a ROS node: it is
built for real with the ``ros_context`` fixture and its methods are called directly, without
spinning it.
"""

import numpy as np
import pytest

from core.container import Container, consolidate_containers
from cognitive_node_interfaces.msg import Activation
from cognitive_node_interfaces.srv import AddPoints
from cognitive_nodes.pnode import PNode
from cognitive_nodes.space import ANNSpace, ExactClosestPointBasedSpace, SVMSpace

LABELS = ["x", "y"]
SEED = 7

# Class near the origin, anti-class near (5, 5)
CLASS_POINTS = [[0.0, 0.0], [0.2, 0.1], [0.1, 0.3], [-0.2, 0.1], [0.0, -0.2], [0.3, -0.1],
                [-0.1, -0.3], [0.2, 0.2], [-0.3, 0.0], [0.1, -0.1], [0.25, 0.05], [-0.15, 0.2],
                [0.05, 0.25], [-0.25, -0.15], [0.15, -0.25], [0.0, 0.15]]
ANTI_POINTS = [[5.0 + dx, 5.0 + dy] for dx, dy in CLASS_POINTS]


def perception(rows, labels=LABELS, name="sensor", first_ts=1_000_000_000):
    """Container of perceptions, with timestamps in nanoseconds (as the perception nodes stamp them)."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, len(labels))
    container = Container(name, len(rows), "perception", labels=list(labels))
    container.push(rows, timestamps=np.arange(first_ts, first_ts + len(rows), dtype=np.float64))
    return container


@pytest.fixture
def make_pnode(ros_context):
    """Build real P-nodes and destroy them at the end of the test."""
    nodes = []

    def factory(space_class="cognitive_nodes.space.CentroidPointBasedSpace", name="pnode_test", **params):
        node = PNode(name=name, space_class=space_class, random_seed=SEED, **params)
        nodes.append(node)
        return node

    yield factory
    for node in nodes:
        node.destroy_node()


def add_one_by_one(pnode, rows, confidence):
    for row in rows:
        pnode.add_points(perception([row]), np.array([confidence]))


def activation_inputs(rows, ts=2_000_000_000):
    """Activation inputs of a P-node as filled by its perception subscriptions: one container per sensor."""
    return {"sensor": {"data": perception(rows, first_ts=ts), "updated": True}}


def experience(rows):
    """Perceptions as the P-node sees them: sensors consolidated, labels "sensor:x" and "sensor:y"."""
    return consolidate_containers([perception(rows)], name="perception", container_type="perception")


# PN-1: a P-node represents a perceptual equivalence class, created bottom-up from experience


@pytest.mark.req("PN-1")
def test_new_pnode_has_no_class_before_experience(make_pnode):
    pnode = make_pnode()

    assert pnode.space.size == 0
    assert pnode.calculate_activation(perception=perception([[0.0, 0.0], [5.0, 5.0]])) == [0.0, 0.0]


@pytest.mark.req("PN-1")
def test_class_is_created_from_an_experienced_perception(make_pnode):
    pnode = make_pnode()
    experienced = [1.0, 2.0]

    pnode.add_points(perception([experienced]), np.array([1.0]))

    assert pnode.space.size == 1
    assert pnode.space.feature_labels == LABELS
    assert pnode.calculate_activation(perception=perception([experienced]))[0] == pytest.approx(1.0)


@pytest.mark.req("PN-1")
def test_class_groups_perceptions_similar_to_the_experienced_ones(make_pnode):
    pnode = make_pnode()
    add_one_by_one(pnode, CLASS_POINTS[:4], 1.0)

    near, far = pnode.calculate_activation(perception=perception([[0.05, 0.05], [3.0, 3.0]]))
    assert near > far > 0.0


@pytest.mark.req("PN-1")
def test_class_keeps_only_the_features_of_the_space(make_pnode):
    pnode = make_pnode()
    pnode.add_points(perception([[0.0, 0.0]]), np.array([1.0]))

    # A perception with an extra sensor is evaluated with the features of the class only
    wider = perception([[0.0, 0.0, 99.0]], labels=["x", "y", "z"])
    assert pnode.calculate_activation(perception=wider)[0] == pytest.approx(1.0)


@pytest.mark.req("PN-1")
@pytest.mark.parametrize(
    "space_class",
    [
        "cognitive_nodes.space.ClosestPointBasedSpace",
        "cognitive_nodes.space.CentroidPointBasedSpace",
        "cognitive_nodes.space.NormalCentroidPointBasedSpace",
        "cognitive_nodes.space.ExactClosestPointBasedSpace",
    ],
)
def test_every_point_based_space_starts_empty_and_learns_from_experience(make_pnode, space_class):
    pnode = make_pnode(space_class=space_class)
    assert pnode.calculate_activation(perception=perception([[0.0, 0.0]])) == [0.0]

    pnode.add_points(perception([[0.0, 0.0]]), np.array([1.0]))
    assert pnode.calculate_activation(perception=perception([[0.0, 0.0]]))[0] > 0.0


# PN-2: the class is learned from points and anti-points; the activation says whether the
# current perception belongs to the class


@pytest.mark.req("PN-2")
@pytest.mark.parametrize(
    "space_class, space_parameters",
    [
        ("cognitive_nodes.space.ClosestPointBasedSpace", None),
        ("cognitive_nodes.space.CentroidPointBasedSpace", None),
        ("cognitive_nodes.space.NormalCentroidPointBasedSpace", None),
        ("cognitive_nodes.space.SVMSpace", {"kernel": "rbf"}),
        ("cognitive_nodes.space.ANNSpace", {"bootstrap_updates": 200, "device": "cpu"}),
    ],
)
def test_space_separates_class_from_antipoints(make_pnode, space_class, space_parameters):
    pnode = make_pnode(space_class=space_class, space_parameters=space_parameters)
    if space_class == "cognitive_nodes.space.SVMSpace":
        # One row per call: SVMSpace.add_point fails with several rows (see the xfail test below)
        add_one_by_one(pnode, CLASS_POINTS, 1.0)
        add_one_by_one(pnode, ANTI_POINTS, -1.0)
    else:
        pnode.add_points(perception(CLASS_POINTS), np.ones(len(CLASS_POINTS)))
        pnode.add_points(perception(ANTI_POINTS), -np.ones(len(ANTI_POINTS)))

    inside, outside = pnode.calculate_activation(perception=perception([[0.05, 0.05], [5.05, 4.95]]))
    assert inside > 0.0
    assert inside > outside
    if space_class != "cognitive_nodes.space.ANNSpace":
        assert outside <= 0.0
    else:
        assert pnode.space.configured
        assert outside < 0.5 < inside


@pytest.mark.req("PN-2")
def test_points_and_antipoints_are_stored_with_the_sign_of_their_confidence(make_pnode):
    pnode = make_pnode()
    pnode.add_points(perception([[0.0, 0.0], [1.0, 1.0]]), np.array([1.0, 1.0]))
    pnode.add_points(perception([[3.0, 3.0]]), np.array([-1.0]))

    memberships = pnode.space.memberships.reshape(-1)
    assert pnode.space.members.tolist() == [[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]]
    assert memberships.tolist() == [1.0, 1.0, -1.0]


@pytest.mark.req("PN-2")
def test_antipoint_removes_a_perception_from_the_class(make_pnode):
    pnode = make_pnode()
    pnode.add_points(perception([[0.0, 0.0], [1.0, 1.0]]), np.array([1.0, 1.0]))
    probe = perception([[3.0, 3.0]])
    assert pnode.calculate_activation(perception=probe)[0] > 0.0

    pnode.add_points(perception([[3.0, 3.0]]), np.array([-1.0]))

    assert pnode.calculate_activation(perception=probe)[0] == pytest.approx(-1.0)
    assert pnode.calculate_activation(perception=perception([[0.0, 0.0]]))[0] == pytest.approx(1.0)


@pytest.mark.req("PN-2")
def test_antipoint_for_which_the_class_is_not_active_is_discarded():
    # Documented rule of PointBasedSpace.add_point: an anti-point is only stored if the space activates for it
    space = ExactClosestPointBasedSpace(ident="exact", random_seed=SEED)
    space.add_point(perception([[0.0, 0.0]]), np.array([1.0]))

    assert space.add_point(perception([[2.0, 2.0]]), np.array([-1.0])) == -1
    assert space.size == 1


@pytest.mark.req("PN-2")
def test_node_activation_tells_whether_the_current_perception_belongs_to_the_class(make_pnode):
    pnode = make_pnode()
    pnode.add_points(experience([[0.0, 0.0], [1.0, 1.0]]), np.array([1.0, 1.0]))
    pnode.add_points(experience([[3.0, 3.0]]), np.array([-1.0]))

    inside = pnode.calculate_activation(activation_list=activation_inputs([[0.0, 0.0]]))
    assert isinstance(inside, Activation)
    assert inside.activation == pytest.approx(1.0)

    outside = pnode.calculate_activation(activation_list=activation_inputs([[3.0, 3.0]]))
    # The node's activation is clipped at 0 (the space gives -1)
    assert outside.activation == pytest.approx(0.0)


@pytest.mark.req("PN-2")
def test_node_activation_carries_the_timestamp_of_the_perception(make_pnode):
    pnode = make_pnode()
    pnode.add_points(experience([[0.0, 0.0]]), np.array([1.0]))

    activation = pnode.calculate_activation(activation_list=activation_inputs([[0.0, 0.0]], ts=7_500_000_000))
    assert (activation.timestamp.sec, activation.timestamp.nanosec) == (7, 500_000_000)


@pytest.mark.req("PN-2")
def test_node_activation_follows_the_current_perception(make_pnode):
    pnode = make_pnode()
    pnode.add_points(experience([[0.0, 0.0]]), np.array([1.0]))
    pnode.add_points(experience([[4.0, 4.0]]), np.array([-1.0]))
    inputs = activation_inputs([[0.0, 0.0]])

    assert pnode.calculate_activation(activation_list=inputs).activation == pytest.approx(1.0)

    inputs["sensor"]["data"].push(np.array([[4.0, 4.0]]), timestamps=np.array([3_000_000_000.0]))
    assert pnode.calculate_activation(activation_list=inputs).activation == pytest.approx(0.0)


@pytest.mark.req("PN-2")
def test_activation_is_recalculated_after_new_antipoints(make_pnode):
    pnode = make_pnode()
    pnode.add_points(perception([[0.0, 0.0]]), np.array([1.0]))
    probe = perception([[2.0, 2.0]])
    before = pnode.calculate_activation(perception=probe)[0]

    pnode.add_points(perception([[2.0, 2.0]]), np.array([-1.0]))

    assert before > 0.0
    assert pnode.calculate_activation(perception=probe)[0] < 0.0


@pytest.mark.req("PN-2")
def test_add_points_service_adds_points_and_antipoints(make_pnode):
    pnode = make_pnode()
    request = AddPoints.Request()
    request.points = perception([[0.0, 0.0], [1.0, 1.0]]).to_msg()
    request.confidences = [1.0, 1.0]
    assert pnode.add_points_callback(request, AddPoints.Response()).added

    request.points = perception([[3.0, 3.0]]).to_msg()
    request.confidences = [-1.0]
    assert pnode.add_points_callback(request, AddPoints.Response()).added

    assert pnode.space.memberships.reshape(-1).tolist() == [1.0, 1.0, -1.0]


@pytest.mark.req("PN-2")
def test_add_points_service_rejects_points_without_one_confidence_each(make_pnode):
    pnode = make_pnode()
    request = AddPoints.Request()
    request.points = perception([[0.0, 0.0], [1.0, 1.0]]).to_msg()
    request.confidences = [1.0]

    assert not pnode.add_points_callback(request, AddPoints.Response()).added
    assert pnode.space.size == 0


@pytest.mark.req("PN-2")
def test_svm_space_needs_an_antipoint_to_learn_the_class():
    space = SVMSpace(ident="svm", random_seed=SEED, kernel="rbf")
    for row in CLASS_POINTS[:4]:
        space.add_point(perception([row]), np.array([1.0]))
    # Only points: the class is not learned yet and every perception is accepted
    assert not space.configured
    assert space.get_probability(perception([[9.0, 9.0]])).tolist() == [1.0]

    space.add_point(perception([[5.0, 5.0]]), np.array([-1.0]))
    assert space.configured
    assert space.get_probability(perception([[5.0, 5.0]]))[0] < 0.0


@pytest.mark.req("PN-2")
def test_ann_space_is_trained_once_it_has_enough_points_and_antipoints():
    space = ANNSpace(ident="ann", random_seed=SEED, device="cpu", backup_space=None)
    space.add_point(perception(CLASS_POINTS), np.ones(len(CLASS_POINTS)))
    # Warm-up: not enough antipoints, constant activation
    assert not space.configured
    assert space.get_probability(perception([[0.0, 0.0]])).tolist() == [pytest.approx(0.1)]

    space.add_point(perception(ANTI_POINTS), -np.ones(len(ANTI_POINTS)))
    assert space.configured


@pytest.mark.req("PN-2")
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: revision_errores_codigo.md §3 (cn/space.py SVMSpace.add_point): "
    "'and' on arrays fails with more than one row",
)
def test_svm_space_learns_several_points_at_once():
    space = SVMSpace(ident="svm", random_seed=SEED, kernel="rbf")
    space.add_point(perception(CLASS_POINTS[:4]), np.ones(4))
    assert space.size == 4
