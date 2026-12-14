import rclpy
from copy import copy
from collections import deque
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.time import Time
import numpy as np
import inspect
from math import isclose

from core.cognitive_node import CognitiveNode
from core.service_client import ServiceClientAsync
from cognitive_nodes.space import PointBasedSpace
from cognitive_nodes.feature_selection import (
    FeatureSelector,
    FeatureSelectionNotReady,
    remember_failed_feature_set,
)
from core.utils import class_from_classname, compare_perceptions
from core.container import Container

from core_interfaces.msg import Container as ContainerMsg
from cognitive_node_interfaces.srv import AddPoints, SetActivation, IsReached, GetReward, SendSpace, ContainsSpace
from cognitive_node_interfaces.msg import Evaluation, Perception, SuccessRate
from cognitive_processes_interfaces.msg import ControlMsg
from simulators_interfaces.srv import ObjectTooFar, CalculateClosestPosition, ObjectPickableWithTwoHands
from builtin_interfaces.msg import Time as TimeMsg


class Goal(CognitiveNode):
    """
    Base class for Goal nodes.

    A Goal describes a state the agent wants to reach. Subclasses implement
    :meth:`get_reward`, which gives the reward obtained for a transition between two perceptions.
    The base class cannot calculate rewards (its :meth:`get_reward` raises ``NotImplementedError``).

    Services:

    - ``goal/<name>/set_activation``: :class:`cognitive_node_interfaces.srv.SetActivation`.
    - ``goal/<name>/is_reached``: :class:`cognitive_node_interfaces.srv.IsReached`. It is true when the value returned by :meth:`get_reward` is close to 1.0.
    - ``goal/<name>/get_reward``: :class:`cognitive_node_interfaces.srv.GetReward`.
    - ``goal/<name>/add_points``: :class:`cognitive_node_interfaces.srv.AddPoints`.
    - ``goal/<name>/send_space``: :class:`cognitive_node_interfaces.srv.SendSpace`. The base class returns an empty message.
    """
    def __init__(self, name='goal', class_name = 'cognitive_nodes.goal.Goal', node_type="Goal", duplicate_from=None, **params):
        """
        Constructor of the Goal class

        Initializes a Goal with the given name and registers it in the LTM.

        :param name: The name of the Goal.
        :type name: str
        :param class_name: The name of the Goal class.
        :type class_name: str
        :param node_type: The type of the node, defaults to "Goal".
        :type node_type: str
        :param duplicate_from: Name of the Goal this one is a duplicate of (kept as an attribute; it is not passed to the base class).
        :type duplicate_from: str or None
        :param params: Additional parameters passed to :class:`core.cognitive_node.CognitiveNode`. They are also stored to be included in duplicates.
        :type params: dict
        """
        super().__init__(name, class_name, node_type=node_type, duplicate_from=None, **params)
        self.reward = 0.0
        self.duplicate_from = duplicate_from
        self.duplicate_count = 0
        self.base_params = params

        self.cbgroup_reward=MutuallyExclusiveCallbackGroup()
        
        # N: Set Activation Service
        self.set_activation_service = self.create_service(
            SetActivation,
            'goal/' + str(name) + '/set_activation',
            self.set_activation_callback, 
            callback_group=self.cbgroup_server
        )

        # N: Is Reached Service
        self.is_reached_service = self.create_service(
            IsReached,
            'goal/' + str(name) + '/is_reached',
            self.is_reached_callback,
            callback_group=self.cbgroup_server
        )

        # N: Get Reward Service
        self.get_reward_service = self.create_service(
            GetReward,
            'goal/' + str(name) + '/get_reward',
            self.get_reward_callback,
            callback_group=self.cbgroup_reward
        )

        self.add_point_service = self.create_service(
            AddPoints,
            'goal/' + str(name) + '/add_points',
            self.add_points_callback,
            callback_group=self.cbgroup_server
        )

        self.send_goal_space_service = self.create_service(
            SendSpace, 
            'goal/' + str(name) + '/send_space', 
            self.send_goal_space_callback, 
            callback_group=self.cbgroup_server
        )

    def get_duplicate_parameters(self, include_neighbors=True):
        """
        Include the mutable Goal constructor parameters in a duplicate.

        :param include_neighbors: If False, ``neighbors`` is removed from the parameters returned.
        :type include_neighbors: bool
        :return: Parameters of the base class updated with the constructor parameters of the Goal.
        :rtype: dict
        """
        parameters = super().get_duplicate_parameters(include_neighbors)
        base_params = copy(self.base_params)
        if not include_neighbors:
            base_params.pop("neighbors", None)
        parameters.update(base_params)
        return parameters

    def set_activation_callback(self, request, response):
        """
        Drives can modify a goals's activation.

        :param request: The request that contains the new activation value.
        :type request: cognitive_node_interfaces.srv.SetActivation.Request
        :param response: The response indicating if the activation was set.
        :type response: cognitive_node_interfaces.srv.SetActivation.Response
        :return: The response indicating if the activation was set.
        :rtype: cognitive_node_interfaces.srv.SetActivation.Response
        """
        activation = request.activation
        self.get_logger().info('Setting activation ' + str(activation) + '...')
        self.activation.activation = activation
        self.activation.timestamp = self.get_clock().now().to_msg()
        response.set = True
        return response
    
    def add_points_callback(self, request, response):
        """
        Callback method for adding points (or anti-points) to a specific Goal. The points are added with :meth:`update_space`.
        The response is False if the request has no points or if the number of points and confidences differ.

        :param request: The request that contains the points (a :class:`core_interfaces.msg.Container`) that are added and their confidences.
        :type request: cognitive_node_interfaces.srv.AddPoints.Request
        :param response: The response indicating if the point was added to the Goal.
        :type response: cognitive_node_interfaces.srv.AddPoints.Response
        :return: The response indicating if the point was added to the Goal.
        :rtype: cognitive_node_interfaces.srv.AddPoints.Response
        """
        if request.points:
            points = Container.from_msg(request.points) 
            confidences = np.asarray(request.confidences)
            if len(points) != len(confidences):
                self.get_logger().error(f"Number of points and confidences do not match. Points: {len(points)}, Confidences: {len(confidences)}")
                response.added = False
                return response
            self.update_space(points, confidences)
            response.added = True
            self.get_logger().info(f'Added: {len(points)} points with mean confidence: {np.mean(confidences)}')
        else:
            response.added = False
        return response

    def send_goal_space_callback(self, request, response):
        """
        Callback that sends the goal space data.

        :param request: Empty request.
        :type request: cognitive_node_interfaces.srv.SendSpace.Request
        :param response: Response that contains the goal space data.
        :type response: cognitive_node_interfaces.srv.SendSpace.Response
        :return: Response containing the goal space data.
        :rtype: cognitive_node_interfaces.srv.SendSpace.Response
        """
        # The default goal class does not have a space, returns an empty message. See GoalLearnedSpace for an example of goal with space.
        response.space = ContainerMsg()
        return response


    async def is_reached_callback(self, request, response):
        """
        Check if the goal has been reached. This is a coroutine and must be awaited if called directly.
        The goal is reached if the reward returned by :meth:`get_reward` for the perceptions of the request is close to 1.0.

        :param request: Request that includes the previous and the new perceptions (:class:`core_interfaces.msg.Container`).
        :type request: cognitive_node_interfaces.srv.IsReached.Request
        :param response: Response that indicates if the goal is reached or not.
        :type response: cognitive_node_interfaces.srv.IsReached.Response
        :return: Response that indicates if the goal is reached or not.
        :rtype: cognitive_node_interfaces.srv.IsReached.Response
        """
        self.get_logger().info('Checking if is reached..')
        self.old_perception = Container.from_msg(request.old_perception)
        self.perception = Container.from_msg(request.perception)
        if inspect.iscoroutinefunction(self.get_reward):
            reward = await self.get_reward(self.old_perception, self.perception)
        else:
            reward = self.get_reward(self.old_perception, self.perception)
        if isclose(reward, 1.0):
            response.reached = True
        else:
            response.reached = False
        return response
    
    async def get_reward_callback(self, request, response):
        """
        Callback method to calculate the reward obtained. This is a coroutine and must be awaited if called directly.
        It calls :meth:`get_reward` (awaiting it if it is a coroutine), which must return a
        ``(reward, timestamp)`` tuple. ``updated`` is True if that timestamp is newer than ``request.timestamp``.

        :param request: Request that includes the previous and the new perceptions (:class:`core_interfaces.msg.Container`), the ``update_space`` flag and the ``timestamp`` of the last reward the caller has already seen.
        :type request: cognitive_node_interfaces.srv.GetReward.Request
        :param response: Response that contais the reward.
        :type response: cognitive_node_interfaces.srv.GetReward.Response
        :return: Response that contais the reward.
        :rtype: cognitive_node_interfaces.srv.GetReward.Response
        """
        self.point_msg=request.perception
        self.old_perception = Container.from_msg(request.old_perception)
        self.perception = Container.from_msg(request.perception)
        update_space = request.update_space
        if inspect.iscoroutinefunction(self.get_reward):
            reward, timestamp = await self.get_reward(self.old_perception, self.perception, update_space=update_space)
        else:
            reward, timestamp = self.get_reward(self.old_perception, self.perception, update_space=update_space)
        response.reward = reward
        if Time.from_msg(timestamp).nanoseconds > Time.from_msg(request.timestamp).nanoseconds:
            response.updated = True
        else:
            response.updated = False
        self.get_logger().info("Obtaining reward from " + self.name + " => " + str(reward))
        return response
    
    async def get_reward(self, old_perception=None, perception=None, update_space=False):
        """
        Calculate the reward for the current sensor values.

        This is a placeholder for the get reward method that must be implemented according
        to the required experiment/application. It is a asyncio corrutine so that service
        calls can be awaited; subclasses may override it with a plain method, as the callers
        check it.

        The contract expected by :meth:`get_reward_callback` is a ``(reward, timestamp)`` tuple
        (:class:`builtin_interfaces.msg.Time` timestamp), as returned by :class:`GoalMotiven` and :class:`GoalLearnedSpace`.

        :param old_perception: The previous perception data. Defaults to None.
        :type old_perception: core.container.Container or None
        :param perception: The current perception data. Defaults to None.
        :type perception: core.container.Container or None
        :param update_space: Whether the space of the goal may be updated with the result. Defaults to False.
        :type update_space: bool
        :raises NotImplementedError: If the method is not overridden in a subclass.
        """
        raise NotImplementedError

    
    def update_space(self, points, confidences):
        """
        Placeholder method in base goals. To be implemented in derived classes. It does nothing and returns False.
        
        :param points: The points that are added to the Goal.
        :type points: core.container.Container
        :param confidences: Indicates if the perceptions added are points or antipoints.
        :type confidences: numpy.ndarray
        :return: Always False in the base class.
        :rtype: bool
        """
        return False
    
class GoalObjectInBoxStandalone(Goal):
    """
    Goal representing the desire of putting an object in a box.
    
    --DEPRECATED, Use the GoalMotiven class--

    This class cannot be instantiated: its constructor raises ``DeprecationWarning``
    (after calling the base constructor). The methods below are legacy code, left for
    reference, and work on the old dictionary-based perceptions.
    """

    def __init__(self, name='goal', data=None, class_name='cognitive_nodes.goal.Goal', space_class=None, space=None, robot_service='simulator', normalize_data=None, **params):
        """
        Constructor of the GoalObjectInBoxStandalone class.

        :param name: Name of the goal.
        :type name: str
        :param data: Configuration data for the goal.
        :type data: dict
        :param class_name: Class name of the goal, defaults to 'cognitive_nodes.goal.Goal'
        :type class_name: str
        :param space_class: Class of the space to be used.
        :type space_class: str
        :param space: Predefined space object.
        :type space: object
        :param robot_service: Name of the robot service.
        :type robot_service: str
        :param normalize_data: Normalization data for sensor values
        :type normalize_data: dict

        :param params: Additional parameters passed to :class:`Goal`.
        :type params: dict
        :raises DeprecationWarning: Always: this class is deprecated, use GoalMotiven instead.
        """
        super().__init__(name, class_name, **params)
        raise DeprecationWarning("GoalObjectInBoxStandalone is deprecated, use GoalMotiven instead")
        self.robot_service = robot_service

        #Service clients
        service_name_pickable = robot_service + '/object_pickable_with_two_hands'
        self.pickable_client = ServiceClientAsync(self, ObjectPickableWithTwoHands, service_name_pickable, self.cbgroup_client)

        service_name_too_far = self.robot_service + '/object_too_far'
        self.too_far_client = ServiceClientAsync(self, ObjectTooFar, service_name_too_far, self.cbgroup_client)

        service_name_closest_position = self.robot_service + '/calculate_closest_position'
        self.closest_position_client = ServiceClientAsync(self, CalculateClosestPosition, service_name_closest_position, self.cbgroup_client)

        self.normalize_values=normalize_data

        if data:
            self.new_from_configuration_file(data)
        else:
            self.space = (
                space
                if space
                else class_from_classname(space_class)(
                    ident=self.name + " space",
                    random_seed=getattr(self, 'random_seed', 0),
                )
            )

        self.iteration_subscriber = self.create_subscription(ControlMsg, 'main_loop/control', self.get_iteration_callback, 1)

    def new_from_configuration_file(self, data):
        """
        Create attributes from the data configuration dictionary.

        :param data: The configuration file.
        :type data: dict
        """
        self.space = class_from_classname(data.get("space"))(
            ident=self.name + " space",
            random_seed=getattr(self, 'random_seed', 0),
        )
        self.start = data.get("start")
        self.end = data.get("end")
        self.period = data.get("period")
        for point in data.get("points", []):
            self.space.add_point(point, 1.0)

    def object_too_far(self, distance, angle):
        """
        Check is an object is too far.

        :param distance: Distance of the object relative to the robot.
        :type distance: float
        :param angle: Angle of the object relative to the robot.
        :type angle: float
        :return: Value that indicates if the objet is too far or not.
        :rtype: bool
        """
        too_far = self.too_far_client.send_request_async(distance = self.denormalize('distance', distance), angle = self.denormalize('angle', angle))
        return too_far
    
    async def calculate_closest_position(self, angle):
        """
        Calculate the closest position from a given cylinder angle.

        :param angle: The given angle.
        :type angle: float
        :return: The closest distance and angle.
        :rtype: float, float
        """
        response = await self.closest_position_client.send_request_async(angle = angle)
        return response.dist_near, response.ang_near
    
    def object_pickable_with_two_hands_request(self, distance, angle):
        """
        Check of an object is pickable with the two hands of the robot.

        :param distance: The distance of the object relative to the robot (normalized; it is denormalized before calling the service).
        :type distance: float
        :param angle: The angle of the object relative to the robot (normalized; it is denormalized before calling the service).
        :type angle: float
        :return: The result of the asynchronous request to the ``<robot_service>/object_pickable_with_two_hands`` service, which indicates if the object is pickable or not.
        :rtype: object
        """
        pickable = self.pickable_client.send_request_async(distance = self.denormalize('distance', distance), angle = self.denormalize('angle', angle))
        return pickable
    
    async def object_in_close_box(self):
        """
        Check if there is an object inside of a box.

        :return: A value that indicates if the object is inside or not.
        :rtype: bool
        """
        inside = False
        for box in self.perception["boxes"]:
            if not (await self.object_too_far(box["distance"], box["angle"])).too_far:
                for cylinder in self.perception["cylinders"]:
                    inside = (abs(box["distance"] - cylinder["distance"]) < 0.03) and (
                        abs(box["angle"] - cylinder["angle"]) < 0.02
                    )
                    if inside:
                        break
        return inside
    
    async def object_in_far_box(self):
        """
        Check if there is an object inside of a box.

        :return: A value that indicates if the object is inside or not.
        :rtype: bool
        """
        inside = False
        for box in self.perception["boxes"]:
            if (await self.object_too_far(box["distance"], box["angle"])).too_far:
                for cylinder in self.perception["cylinders"]:
                    inside = (abs(box["distance"] - cylinder["distance"]) < 0.03) and (
                        abs(box["angle"] - cylinder["angle"]) < 0.02
                    )
                    if inside:
                        break
        return inside
    
    async def object_with_robot(self):
        """
        Check if there is an object adjacent to the robot.

        :return: A value that indicates if the object is adjacent or not.
        :rtype: bool
        """
        together = False
        if not self.object_held():
            for cylinder in self.perception["cylinders"]:
                dist_near, ang_near = await self.calculate_closest_position(cylinder["angle"])
                together = (abs(cylinder["distance"] - dist_near) < 0.03) and (
                    abs(cylinder["angle"] - ang_near) < 0.02
                )
                if together:
                    break
        return together

    def object_held_with_left_hand(self):
        """
        Check if an object is held with the left hand.

        :return: A value that indicates if the object is held or not.
        :rtype: bool
        """
        return self.perception['ball_in_left_hand'][0]['data']

    def object_held_with_right_hand(self):
        """
        Check if an object is held with the right hand.

        :return: A value that indicates if the object is held or not.
        :rtype: bool
        """
        return self.perception['ball_in_right_hand'][0]['data']

    def object_held(self):
        """
        Check if an object is held with one hand.

        :return: A value that indicates if the object is held or not.
        :rtype: bool
        """
        return self.object_held_with_left_hand() or self.object_held_with_right_hand()

    def object_held_before(self):
        """
        Check if an object was held with one hand.

        :return: A value that indicates if the object was held or not.
        :rtype: bool
        """
        if self.old_perception:
            return (
                self.old_perception['ball_in_left_hand'][0]['data']
                or self.old_perception['ball_in_right_hand'][0]['data']
            )
        else:
            return False

    def object_held_with_two_hands(self):
        """
        Check if an object is held with two hands.

        :return: A value that indicates if the object is held or not.
        :rtype: bool
        """
        return (
            self.perception['ball_in_left_hand'][0]['data']
            and self.perception['ball_in_right_hand'][0]['data']
        )

    def ball_and_box_on_the_same_side(self):
        """
        Check if an object and a box are on the same side.

        :return: A value that indicates if the object is in the same side or not.
        :rtype: bool
        """
        same_side = False
        for box in self.perception["boxes"]:
            same_side = (self.perception['ball_in_left_hand'][0]['data'] and box['angle'] > 0.5) or (
                self.perception['ball_in_right_hand'][0]['data'] and not (box['angle'] > 0.5)
            )
            if same_side:
                break
        return same_side

    async def object_pickable_with_two_hands(self):
        """
        Check if an object can be hold with two hands.

        :return: A value that indicates if the object can be hold or not.
        :rtype: bool
        """
        pickable = False
        for cylinder in self.perception["cylinders"]:
            pickable = (await self.object_pickable_with_two_hands_request(cylinder["distance"], cylinder["angle"])).pickable and not self.object_held()
            if pickable:
                break
        return pickable

    async def object_was_approximated(self):
        """
        Check if an object was moved towards the robot's reachable area.

        :return: A value that indicates if the object can be moved or not.
        :rtype: bool
        """
        approximated = False
        if self.old_perception:
            for old, cur in zip(
                self.old_perception["cylinders"], self.perception["cylinders"]
            ):
                approximated = not (await self.object_too_far(
                    cur["distance"],
                    cur["angle"],
                )).too_far and (await self.object_too_far(old["distance"], old["angle"])).too_far
                if approximated:
                    break
        else:
            approximated = False
        return approximated

    def hand_was_changed(self):
        """
        Check if the held object changed from one hand to another.

        :return: A value that indicates if the hand changed moved or not
        :rtype: bool
        """
        return (
            (
                self.perception['ball_in_left_hand'][0]['data']
                and (not self.perception['ball_in_left_hand'][0]['data'])
            )
            and (
                (not self.old_perception['ball_in_left_hand'][0]['data'])
                and self.old_perception['ball_in_right_hand'][0]['data']
            )
        ) or (
            (
                (not self.perception['ball_in_left_hand'][0]['data'])
                and self.perception['ball_in_left_hand'][0]['data']
            )
            and (
                self.old_perception['ball_in_left_hand'][0]['data']
                and (not self.old_perception['ball_in_right_hand'][0]['data'])
            )
        )
    
    def get_iteration_callback(self, msg:ControlMsg):
        """
        Get the iteration of the experiment, if necessary.

        :param msg: The control message containing the iteration information.
        :type msg: ControlMsg
        """
        self.iteration=msg.iteration
        # if msg.command == "reset_world":
        #     self.perception = {}
    
    def sensorial_changes(self):
        """
        Return false if all perceptions have the same value as the previous step. True otherwise.
        Legacy code, for the old dictionary-based perceptions.

        :return: Value that indicates if the percepction values changed or not.
        :rtype: bool
        """
        if not self.old_perception and self.perception:
            return True
        else:
            for sensor in self.perception:
                for perception, perception_old in zip(self.perception[sensor], self.old_perception[sensor]):
                    if isinstance(perception, dict):
                        for attribute in perception:
                            difference = abs(perception[attribute] - perception_old[attribute])
                            if difference > 0.007:
                                return True
                    else:
                        if abs(perception[0] - perception_old[0]) > 0.007:
                            return True
            return False
        
    def calculate_activation(self, perception = None, activation_list = None):
        """
        Returns the the activation value of the goal.

        :param perception: Perception does not influence the activation.
        :type perception: core.container.Container or None
        :param activation_list: List of activations. Not used.
        :type activation_list: list
        :return: The activation of the goal and its timestamp.
        :rtype: cognitive_node_interfaces.msg.Activation
        """
        iteration=self.iteration
        if self.end:
            if(iteration % self.period >= self.start) and (
                iteration % self.period <= self.end 
            ):
                self.activation.activation = 1.0
            else:
                self.activation.activation = 0.0
        self.activation.timestamp = self.get_clock().now().to_msg()
        return self.activation

    async def get_reward(self, old_perception=None, perception=None, update_space=False):
        """
        Calculate the reward for the current sensor values.

        :param old_perception: The previous perception. Not used (``self.perception`` and ``self.old_perception`` are used instead).
        :type old_perception: core.container.Container or None
        :param perception: The current perception. Not used.
        :type perception: core.container.Container or None
        :param update_space: Not used.
        :type update_space: bool
        :return: The reward obtained (a float, not a tuple).
        :rtype: float
        """
        self.reward = 0.0
        # This is not coherent at all. I need to change it...
        # Or self.activation is not a list any longer...
        # or perceptions should be flattened
        for activation in [self.activation.activation]: #Ugly HACK: support activations as list
            if (self.sensorial_changes()) and isclose(activation, 1.0):
                if (await self.object_in_close_box()) or (await self.object_in_far_box()):
                    self.reward = 1.0
                elif self.object_held():
                    if self.object_held_with_two_hands():
                        self.reward = 0.6
                    elif self.ball_and_box_on_the_same_side():
                        self.reward = 0.6
                    elif not self.object_held_before():
                        self.reward = 0.3
                elif not self.object_held_before():
                    if (await self.object_pickable_with_two_hands()):
                        self.reward = 0.3
                    elif (await self.object_was_approximated()):
                        self.reward = 0.2
        return self.reward
    
    def denormalize(self, type, value):
        """
        Denormalize a normalized value based on the type of measurement.

        :param type: The type of measurement (e.g., 'distance', 'angle', 'diameter').
        :type type: str
        :param value: The normalized value to be denormalized.
        :type value: float
        :raises Exception: If normalization values are not defined.
        :raises ValueError: If the type is not recognized.
        :return: The denormalized value.
        :rtype: float
        """
        raw=0
        norm_max=0
        norm_min=0

        if not self.normalize_values:
            raise Exception('Normalization values not defined')

        if type=='distance':
            norm_max=self.normalize_values["distance_max"]
            norm_min=self.normalize_values["distance_min"]

        elif type=='angle':
            norm_max=self.normalize_values["angle_max"]
            norm_min=self.normalize_values["angle_min"]

        elif type=='diameter':
            norm_max=self.normalize_values["diameter_max"]
            norm_min=self.normalize_values["diameter_min"]

        else:
            raise ValueError
        
        raw= value*(norm_max-norm_min)+norm_min
            

        return raw

class GoalMotiven(Goal):
    """
    Goal that aims at minimizing the evaluation of the Drives it is connected to.

    The node subscribes to the evaluation of its neighbor Drives. When the evaluation of a Drive
    decreases the reward of the goal becomes 1.0, and when it increases it becomes -1.0.
    The reward is returned (and reset to 0.0) by :meth:`get_reward`.
    Its activation is calculated from the activation of the neighbor Drives and Goals (see :meth:`calculate_activation`).
    """    
    def __init__(self, name='goal', class_name='cognitive_nodes.goal.Goal', attenuation=0.7, **params):
        """
        Constructor of the GoalMotiven class.

        :param name: Name of the node.
        :type name: str
        :param class_name: The name of the base Goal class, defaults to 'cognitive_nodes.goal.Goal'.
        :type class_name: str
        :param attenuation: The attenuation factor for subgoals, defaults to 0.7.
        :type attenuation: float
        :param params: Additional parameters passed to :class:`Goal`.
        :type params: dict
        """        
        super().__init__(name, class_name, **params)
        self.attenuation = attenuation
        self.register_duplicate_parameters(attenuation=attenuation)
        self.drive_inputs = {}
        self.old_drive_inputs = {}
        self.configure_activation_inputs(self.neighbors)
        self.configure_drive_inputs(self.neighbors)
        self.reward_timestamp=TimeMsg()
    

    def configure_drive_inputs(self, neighbors):
        """
        Reads the neighbors list of the goal and configures inputs for each drive.

        :param neighbors: Dictionary with the information of the node [{'name': <name>, 'node_type': <node_type>}, .... ].
        :type neighbors: dict
        """        
        drive_list = [node for node in neighbors if node['node_type']== 'Drive']
        for drive in drive_list:
            self.create_drive_input(drive)
    
    def create_drive_input(self, drive: dict):
        """
        Creates a new drive input if it does not already exist.

        :param drive: A dictionary containing the drive's name and node type.
        :type drive: dict
        :raises KeyError: If the 'name' or 'node_type' key is missing in the drive dictionary.
        """        
        name = drive['name']
        node_type = drive['node_type']
        if name not in self.drive_inputs:
            if node_type == 'Drive':
                subscriber = self.create_subscription(Evaluation, 'drive/' + str(name) + '/evaluation', self.read_evaluation_callback, 1, callback_group=self.cbgroup_reward)
                data = Evaluation()
                updated = False
                new_input = dict(subscriber=subscriber, data=data, updated=updated)
                self.drive_inputs[name]=new_input
                self.get_logger().debug(f'Created new Drive input: {name}')

            else:
                self.get_logger().debug(f'Node {name} of type {node_type} is not a Drive')
        else:
            self.get_logger().error(f'Tried to add {name} to drive inputs more than once')

    def delete_drive_input(self, drive: dict):
        """
        Deletes the drive input and its associated subscription.

        :param drive: Dictionary with the ``name`` of the drive input to be deleted.
        :type drive: dict
        """        
        name = drive['name']
        if name in self.drive_inputs:
            self.destroy_subscription(self.drive_inputs[name]['subscription'])
            self.activation_inputs.pop(name)

    def add_neighbor_callback(self, request, response):
        """
        This method extends the base add_neighbor_callback by handling the addition of a Drive node.

        :param request: The request that contains the neighbor info.
        :type request: cognitive_node_interfaces.srv.AddNeighbor.Request
        :param response: The response that indicates if the neighbor was added.
        :type response: cognitive_node_interfaces.srv.AddNeighbor.Response
        :return: The response that indicates if the neighbor was added.
        :rtype: cognitive_node_interfaces.srv.AddNeighbor.Response
        """        
        node_name = request.neighbor_name
        node_type = request.neighbor_type
        response = super().add_neighbor_callback(request, response)
        if node_type == 'Drive':
            drive = {'name':node_name, 'node_type':node_type}
            self.create_drive_input(drive)
            response.added = True
        return response

    def delete_neighbor_callback(self, request, response):
        """
        This method extends the base delete_neighbor_callback by handling the deletion of a Drive node.

        :param request: The request that contains the neighbor info. 
        :type request: cognitive_node_interfaces.srv.DeleteNeighbor.Request
        :param response: The response that indicates if the neighbor was deleted.
        :type response: cognitive_node_interfaces.srv.DeleteNeighbor.Response
        :return: The response that indicates if the neighbor was deleted.
        :rtype: cognitive_node_interfaces.srv.DeleteNeighbor.Response
        """

        node_name = request.neighbor_name
        node_type = request.neighbor_type
        neighbor_to_delete = {'name':node_name, 'node_type':node_type}
        response = super().delete_neighbor_callback(request, response)

        if node_type == 'Drive':
            drive_list = [node for node in self.neighbors if node['node_type']== 'Drive']
            for drive in drive_list:
                if drive == neighbor_to_delete:
                    self.delete_drive_input(neighbor_to_delete)
                    response.deleted = True

                else:
                    response.deleted = False

        return response    

    def read_evaluation_callback(self, msg: Evaluation):
        """
        Callback that reads the evaluation of a Drive node. If the evaluation is newer than the last one stored, it keeps the previous one and updates the reward of the goal (see :meth:`calculate_reward`).

        :param msg: Message containing the evaluation of the Drive node
        :type msg: cognitive_node_interfaces.msg.Evaluation
        """        
        drive_name = msg.drive_name
        if drive_name in self.drive_inputs:
            if Time.from_msg(msg.timestamp).nanoseconds>Time.from_msg(self.drive_inputs[drive_name]['data'].timestamp).nanoseconds:
                self.old_drive_inputs[drive_name] = copy(self.drive_inputs[drive_name])
                self.drive_inputs[drive_name]['data']=msg
                self.drive_inputs[drive_name]['updated']=True
                self.calculate_reward(drive_name)
                self.reward_timestamp=msg.timestamp
            elif Time.from_msg(msg.timestamp).nanoseconds<Time.from_msg(self.drive_inputs[drive_name]['data'].timestamp).nanoseconds:
                self.get_logger().warn(f'Detected jump back in time, evaluation of Drive: {drive_name}')
    
    def calculate_activation(self, perception, activation_list):
        """
        Calculates the activation of the goal based on the activations of the neighboring drives and goals.

        The activation is the maximum of the activations of the neighbor Drives and the activations of
        the neighbor Goals multiplied by ``attenuation``; its timestamp is that of the node that gives the maximum.
        Without Drive and Goal neighbors it is 0.0. If the neighbors include World Models and the maximum
        of their activations is 0.0, the activation is set to -1.0, meaning that the goal does not belong to the current domain.
        The result is stored in ``self.activation``; nothing is returned.

        :param perception: Unused perception.
        :type perception: core.container.Container or None
        :param activation_list: Activations of the neighboring nodes, as kept in ``activation_inputs`` (``{name: {'data': Activation, ...}}``).
        :type activation_list: dict
        """        
        goal_activations = {}
        goal_timestamps = {}
        domain_activations = {}
        for node in activation_list.keys():
            if activation_list[node]['data'].node_type == "Drive":
                goal_activations[node] = activation_list[node]['data'].activation
                goal_timestamps[node] = activation_list[node]['data'].timestamp
            if activation_list[node]['data'].node_type == "Goal":
                goal_activations[node] = activation_list[node]['data'].activation * self.attenuation
                goal_timestamps[node] = activation_list[node]['data'].timestamp
            if activation_list[node]['data'].node_type == "WorldModel":
                domain_activations[node] = activation_list[node]['data'].activation
        if goal_activations:
            activation=max(zip(goal_activations.values(), goal_activations.keys()))
            self.activation.activation=activation[0]
            self.activation.timestamp=goal_timestamps[activation[1]]
        else:
            self.activation.activation = 0.0
            self.activation.timestamp=self.get_clock().now().to_msg()

        # Check domain activation
        domain_activation_max = max(domain_activations.values()) if domain_activations else 1.0
        if isclose(domain_activation_max, 0.0):
            self.activation.activation = -1.0 # If the domain activation is zero, it means that the goal does not correspond to the current domain
            
    def calculate_reward(self, drive_name):
        """
        Calculates the reward of the goal based on the evaluation of the Drive node: 1.0 if the
        evaluation has decreased, -1.0 if it has increased, and unchanged otherwise.

        :param drive_name: Name of the drive node.
        :type drive_name: str
        """        
        # Remember the case in which one drive reduces its evaluation and another increases
        if self.drive_inputs[drive_name]['data'].evaluation < self.old_drive_inputs[drive_name]['data'].evaluation:
            self.get_logger().info(f"REWARD DETECTED. Drive: {drive_name}, eval: {self.drive_inputs[drive_name]['data'].evaluation}, old_eval: {self.old_drive_inputs[drive_name]['data'].evaluation}")
            self.reward = 1.0
        elif self.drive_inputs[drive_name]['data'].evaluation > self.old_drive_inputs[drive_name]['data'].evaluation:
            self.get_logger().info(f"DRIVE VALUE INCREASED. Drive: {drive_name}, eval: {self.drive_inputs[drive_name]['data'].evaluation}, old_eval: {self.old_drive_inputs[drive_name]['data'].evaluation}")
            self.reward = -1.0

    def get_reward(self, old_perception=None, perception=None, update_space=False):
        """
        Returns the reward of the goal and resets it to 0.0.

        :param old_perception: Unused perception, defaults to None.
        :type old_perception: core.container.Container or None
        :param perception: Unused perception.
        :type perception: core.container.Container or None
        :param update_space: Unused.
        :type update_space: bool
        :return: Reward of the goal and the timestamp of the Drive evaluation that produced it.
        :rtype: tuple (float, builtin_interfaces.msg.Time)
        """        
        self.get_logger().info(f"Calculating reward: {self.reward}, Drives: {self.drive_inputs}")
        reward = self.reward
        self.reward = 0.0
        return reward, self.reward_timestamp

class GoalLearnedSpace(GoalMotiven):
    """
    Class that extends the functionality of the GoalMotiven class by adding a space that stores the perceptions in which the goal was (or was not) reached.

    The perceptions that received a reward from the linked Drive are added to the space (positive rewards
    as points and negative ones as antipoints), so that the reward can be predicted from the space
    when the Drive is not active. A confidence is calculated from the last ``history_size`` outcomes, and the
    space is considered learned when it exceeds ``min_confidence``. The confidence is published on ``goal/<name>/confidence``
    (:class:`cognitive_node_interfaces.msg.SuccessRate`).

    Services added: ``goal/<name>/contains_space`` (:class:`cognitive_node_interfaces.srv.ContainsSpace`);
    ``send_space`` returns the space of the goal.
    """    
    def __init__(self, name='goal', class_name='cognitive_nodes.goal.Goal', space_class=None, space=None, history_size=50, min_confidence=0.85, ltm_id=None, perception=None, space_parameters=None, reward_threshold=0.8, reward_delta_threshold=0.5, low_reward_threshold=0.1, hard_negative_threshold=0.1, hard_negative_radius=None, hard_negative_radius_fraction=0.5, **params):
        """
        Constructor of the GoalLearnedSpace class.

        :param name: Name of the node.
        :type name: str
        :param class_name: The name of the base Goal class, defaults to 'cognitive_nodes.goal.Goal'.
        :type class_name: str
        :param space_class: Class of the space. If given, the space is created from it.
        :type space_class: str
        :param space: Provided space object. It is used if ``space_class`` is not given.
        :type space: space.Space, optional
        :param history_size: Samples to consider for confidence calculation.
        :type history_size: int
        :param min_confidence: Minimum confidence to consider Goal as learned.
        :type min_confidence: float
        :param ltm_id: Id of the LTM that includes the nodes.
        :type ltm_id: str
        :param perception: Perception to add (as a point with confidence 1.0) when initializing the space.
        :type perception: core.container.Container
        :param space_parameters: Parameters for the space initialization. The ``random_seed`` of the node is used unless it is included here.
        :type space_parameters: dict
        :param reward_threshold: Expected reward above which the space predicts a reward, and above which a positive reward counts as expected in the confidence history. Defaults to 0.8.
        :type reward_threshold: float
        :param reward_delta_threshold: Minimum increase of the expected reward between the old and the new perception to predict a reward from the space. Defaults to 0.5.
        :type reward_delta_threshold: float
        :param low_reward_threshold: Expected reward above which a negative reward is recorded as a failure in the confidence history. Defaults to 0.1.
        :type low_reward_threshold: float
        :param hard_negative_threshold: Minimum predicted Goal membership for a zero-reward state to be considered a contradictory hard negative. Defaults to 0.5.
        :type hard_negative_threshold: float
        :param hard_negative_radius: Optional fixed minimum distance from a confirmed positive before a zero-reward state is considered a hard negative. If None, derive it from stored data.
        :type hard_negative_radius: float
        :param hard_negative_radius_fraction: Fraction of the minimum positive-negative distance used as the hard-negative radius. Used only when hard_negative_radius is None. Defaults to 0.5.
        :type hard_negative_radius_fraction: float
        :param params: Additional parameters passed to :class:`GoalMotiven`.
        :type params: dict
        """        
        super().__init__(
            name,
            class_name,
            space_class=space_class,
            space=space,
            history_size=history_size,
            min_confidence=min_confidence,
            ltm_id=ltm_id,
            perception=perception,
            space_parameters=space_parameters,
            **params,
        )
        self.register_duplicate_parameters(
            space_class=space_class,
            history_size=history_size,
            min_confidence=min_confidence,
            ltm_id=ltm_id,
            space_parameters=space_parameters,
            reward_threshold=reward_threshold,
            reward_delta_threshold=reward_delta_threshold,
            low_reward_threshold=low_reward_threshold,
            hard_negative_threshold=hard_negative_threshold,
            hard_negative_radius=hard_negative_radius,
            hard_negative_radius_fraction=hard_negative_radius_fraction,
        )
        if space_class:
            # Forward the node's random_seed to the space (explicit
            # space_parameters random_seed takes precedence).
            space_kwargs = dict(space_parameters) if space_parameters else {}
            space_kwargs.setdefault('random_seed', getattr(self, 'random_seed', 0))
            self.spaces = [space if space else class_from_classname(
                    space_class)(ident=name + " space", **space_kwargs)]
            self.space=self.spaces[0]
        elif space:
            self.spaces = [space]
            self.space=space
        else:
            self.spaces = None
            self.space = None
        self.point_msg=None
        self.added_point = False
        self.LTM_id=ltm_id
        self.min_confidence=min_confidence
        self.contains_space_service = self.create_service(ContainsSpace, 'goal/' + str(
            name) + '/contains_space', self.contains_space_callback, callback_group=self.cbgroup_server)
        self.success_publisher = self.create_publisher(
            SuccessRate, f'goal/{str(name)}/confidence', 0)
        self.data_labels = []
        self.history_size = history_size
        self.history = deque([], history_size)
        self.confidence=0.0
        self.learned_space=False
        if perception:
            self._add_points(perception, 1.0)

        # Constants for reward thresholds
        self.reward_threshold = reward_threshold
        self.reward_delta_threshold = reward_delta_threshold
        self.low_reward_threshold = low_reward_threshold
        self.hard_negative_threshold = hard_negative_threshold
        self.hard_negative_radius = hard_negative_radius
        self.hard_negative_radius_fraction = hard_negative_radius_fraction

    def send_goal_space_callback(self, request, response):
        """
        Callback that sends the space of the goal. The response is left empty if the goal has no space.

        :param request: Empty request
        :type request: cognitive_node_interfaces.srv.SendSpace.Request
        :param response: Response that contains the space of the goal.
        :type response: cognitive_node_interfaces.srv.SendSpace.Response
        :return: Response that contains the space of the goal.
        :rtype: cognitive_node_interfaces.srv.SendSpace.Response
        """        
        if self.space:
            response.space = self.space.to_msg()

        return response

    def contains_space_callback(self, request, response):
        """
        Callback that checks if the space of the goal contains a given space. The answer is False if the goal has no space.

        :param request: Request that contains the space to check.
        :type request: cognitive_node_interfaces.srv.ContainsSpace.Request
        :param response: Response that indicates if the space is contained.
        :type response: cognitive_node_interfaces.srv.ContainsSpace.Response
        :return: Response that indicates if the space is contained.
        :rtype: cognitive_node_interfaces.srv.ContainsSpace.Response
        """        
        space_data = Container.from_msg(request.space)
        if self.space and space_data is not None:
            response.contained=self.space.contains(space_data)
        else:
            response.contained=False
        return response

    def _add_points(self, point, confidences):
        """
        Add a new point (or anti-point) to the Goal.
        
        :param point: The point that is added to the Goal.
        :type point: core.container.Container
        :param confidences: Indicates if each perception added is a point or an antipoint.
        :type confidences: numpy.ndarray
        :return: Insertion positions returned by the space, or None if no space is defined.
        """
        if not self.space:
            self.get_logger().error("No space defined for the Goal. Cannot add points.")
            return
        added_positions = self.space.add_point(point, confidences)
        self.added_point = True
        return added_positions

    async def get_reward(self, old_perception=None, perception=None, update_space=False):
        """
        Calculate the reward of the goal based on the evaluation of the linked Drive or, if the Drive is not linked or inactive and the space is learned, on the reward predicted by the space.
        This is a coroutine and must be awaited if called directly.

        If both perceptions are equivalent (see :func:`core.utils.compare_perceptions`) the reward is 0.0.
        Otherwise:

        - With a linked Drive, the reward is the one accumulated from its evaluation (which is reset). If ``update_space`` is True and the reward is not 0.0, the space is updated with ``perception`` and the reward.
        - If the space is learned, the Drive activation is 0.0 and there is no reward, the reward is 1.0 if the expected reward of ``perception`` is above ``reward_threshold`` and it has increased more than ``reward_delta_threshold`` with respect to ``old_perception``, and 0.0 otherwise.

        The reward returned is never negative.

        :param old_perception: Perception before the transition.
        :type old_perception: core.container.Container
        :param perception: Perception after the transition. It is the one added to the space.
        :type perception: core.container.Container
        :param update_space: Whether the space is updated with the reward obtained from the Drive.
        :type update_space: bool
        :return: The reward obtained and its timestamp.
        :rtype: Tuple (float, builtin_interfaces.msg.Time)
        """
        reward=0.0
        drive_reward = self.reward
        self.reward = 0.0
        timestamp=self.get_clock().now().to_msg()
        if not compare_perceptions(old_perception, perception):
            drive_activation, drive_timestamp = self.get_drive_activation()
            if self.linked_drive(): # If drive is linked, reward is obtained from the drive evaluation
                reward = drive_reward
                timestamp=self.reward_timestamp
                if update_space:
                    # Update on zero reward too: a high-confidence state that is
                    # reached without reward is useful evidence if it is outside
                    # the confirmed positive region.
                    self.update_space(perception, reward)
                # return reward, timestamp

            # This blocks applies in two cases:
            # 1. If the drive is not linked, we can check the expected reward from the space
            # 2. If the drive is linked but inactive, we can check the expected reward from the space.
            # In all cases, space must be learned, otherwise we cannot check the expected reward.

            if self.learned_space and isclose(drive_activation, 0.0) and isclose(reward, 0.0): # If there is no reward and the drive is not activated, we can check the expected reward from the space
                if perception:
                    expected_reward=self.get_expected_reward(perception)
                    expected_reward_old = self.get_expected_reward(old_perception)
                else:
                    return reward, timestamp
                high_exp_reward = expected_reward>self.reward_threshold
                high_reward_delta = expected_reward-expected_reward_old>self.reward_delta_threshold
                reward = 1.0 if high_exp_reward and high_reward_delta else 0.0
                timestamp = drive_timestamp #TODO Check if we should use the drive timestamp or the current time
                self.publish_success_rate()
            return max(0.0, reward), timestamp
        else:
            return reward, timestamp

    def get_expected_reward(self, perception:Container):
        """
        Calculate the expected reward of the goal based on the perception and the goal state. It is 0.0 if the space is empty (no point has been added).

        :param perception: One or more perceptions to evaluate.
        :type perception: core.container.Container
        :return: Expected reward for a single perception or an array of expected rewards for a batch.
        :rtype: float | numpy.ndarray
        """
        if self.space and self.added_point:
            reward_value = self.space.get_probability(perception).reshape(-1)
            reward_value = np.maximum(0.0, reward_value)
            if len(perception) > 1:
                return reward_value
            return float(reward_value[0]) if reward_value.size else 0.0
        expected_reward = 0.0 if len(perception) == 1 else np.zeros(len(perception), dtype=float)
        return expected_reward

    def get_drive_activation(self):
        """
        Get the activation of the drive linked to the goal. If there is no linked Drive (or it is not in the activation inputs) it returns 0.0 and the current time.

        :return: Activation value and timestamp of the drive.
        :rtype: tuple (float, builtin_interfaces.msg.Time)
        """
        drive_name = self.get_drive()
        if not drive_name:
            self.get_logger().debug("No linked drive found for this goal.")
            return 0.0, self.get_clock().now().to_msg()
        if drive_name in self.activation_inputs:
            return self.activation_inputs[drive_name]['data'].activation, self.activation_inputs[drive_name]['data'].timestamp
        else:
            self.get_logger().error(f"Drive {drive_name} not found in activation inputs.")
            return 0.0, self.get_clock().now().to_msg()

    def _nearest_positive_distance(self, perceptions):
        """
        Return the minimum normalized distance from each perception to a confirmed
        positive point in this Goal's space.
        """
        if not isinstance(self.space, PointBasedSpace) or self.space.size == 0:
            return np.full(perceptions.size, np.inf, dtype=float)

        positive_indexes = np.flatnonzero(
            self.space.memberships.reshape(-1) > 0.0
        )
        if positive_indexes.size == 0:
            return np.full(perceptions.size, np.inf, dtype=float)

        positive_members = self.space.members[positive_indexes]
        perception_values, _ = perceptions.read_numpy()

        labels = perceptions.feature_labels
        space_labels = self.space.feature_labels
        common_indexes = [
            (labels.index(label), space_labels.index(label))
            for label in labels
            if label in space_labels
        ]
        if not common_indexes:
            return np.full(perceptions.size, np.inf, dtype=float)

        perception_indexes = [pair[0] for pair in common_indexes]
        positive_indexes = [pair[1] for pair in common_indexes]
        candidate_values = perception_values[:, perception_indexes]
        candidate_positive = positive_members[:, positive_indexes]

        differences = (
            candidate_values[:, np.newaxis, :]
            - candidate_positive[np.newaxis, :, :]
        )
        distances = np.linalg.norm(differences, axis=2)
        return distances.min(axis=1) / np.sqrt(candidate_values.shape[1])

    def _hard_negative_radius_from_data(self):
        """
        Derive the hard-negative radius from stored positive and negative samples.

        If both classes exist, use a fraction of the minimum normalized
        positive-negative distance. Before enough negatives exist, use a fraction
        of the median nearest-positive spacing so rewarded states are protected
        from being immediately mined as antipoints.
        """
        if self.hard_negative_radius is not None:
            return float(self.hard_negative_radius)

        if not isinstance(self.space, PointBasedSpace) or self.space.size == 0:
            return 0.0

        memberships = self.space.memberships.reshape(-1)
        members = self.space.members
        positive_indexes = np.flatnonzero(memberships > 0.0)
        negative_indexes = np.flatnonzero(memberships <= 0.0)
        if positive_indexes.size == 0:
            return 0.0

        positive_members = members[positive_indexes]
        feature_count = positive_members.shape[1]
        if feature_count == 0:
            return 0.0

        if positive_indexes.size > 1:
            differences = (
                positive_members[:, np.newaxis, :]
                - positive_members[np.newaxis, :, :]
            )
            distances = np.linalg.norm(differences, axis=2)
            np.fill_diagonal(distances, np.inf)
            nearest_positive_spacing = distances.min(axis=1)
            nearest_positive_spacing = nearest_positive_spacing[
                np.isfinite(nearest_positive_spacing)
            ]
        else:
            nearest_positive_spacing = np.array([], dtype=float)

        fraction = max(
            0.0,
            min(1.0, float(self.hard_negative_radius_fraction)),
        )

        if negative_indexes.size > 0:
            negative_members = members[negative_indexes]
            differences = (
                positive_members[:, np.newaxis, :]
                - negative_members[np.newaxis, :, :]
            )
            cross_distances = np.linalg.norm(differences, axis=2)
            minimum_cross_distance = float(cross_distances.min())
            return fraction * minimum_cross_distance / np.sqrt(feature_count)

        if nearest_positive_spacing.size > 0:
            median_positive_spacing = float(
                np.median(nearest_positive_spacing)
            )
            return fraction * median_positive_spacing / np.sqrt(feature_count)

        return 0.0

    def update_space(self, perceptions, rewards):
        """
        Update the space of the goal based on the reward obtained and the expected reward.
        Accepts either a single perception and reward or a batch of perceptions and rewards.

        Positively rewarded perceptions are added as points (confidence 1.0) and negatively rewarded ones as antipoints
        (confidence -1.0); perceptions with reward 0.0 are not added. Then the confidence history is updated
        and the goal is marked as learned if ``min_confidence`` is exceeded. The confidence is halved while the space is not configured.
        The success rate is published at the end. Note that when the goal receives points through the ``add_points`` service
        the confidences of the request are used as rewards here.

        :param perceptions: Perception(s) that correspond to the reward(s) obtained.
        :type perceptions: core.container.Container
        :param rewards: Real reward(s) (from a Drive) obtained.
        :type rewards: float | list[float] | numpy.ndarray
        :raises ValueError: If the number of perceptions and rewards differ.
        """
        if not self.space:
            self.get_logger().error("No space defined for the Goal. Cannot add points.")
            return

        if not isinstance(perceptions, Container):
            self.get_logger().error("Perceptions must be a Container instance.")
            return

        rewards = np.asarray(rewards, dtype=float).reshape(-1)
        if rewards.ndim != 1:
            rewards = rewards.reshape(-1)

        if perceptions.size != rewards.size:
            raise ValueError(
                f"Number of perceptions ({perceptions.size}) and rewards ({rewards.size}) do not match."
            )

        expected_rewards = self.get_expected_reward(perceptions)
        if np.isscalar(expected_rewards):
            expected_rewards = np.asarray([expected_rewards], dtype=float)
        else:
            expected_rewards = np.asarray(expected_rewards, dtype=float).reshape(-1)

        confidences = np.zeros(perceptions.size, dtype=float)
        positive_reward = rewards > 0.0
        negative_reward = rewards < 0.0
        positive_expected = expected_rewards > self.reward_threshold
        negative_not_expected = expected_rewards > self.low_reward_threshold

        confidences[positive_reward] = 1.0
        confidences[negative_reward] = -1.0

        # Zero reward is not a general negative. It becomes an antipoint only
        # when the model predicts Goal membership but the state is outside the
        # confirmed positive region. This preserves a rewarded state that remains
        # in place: repeated observations of it receive zero reward but stay near
        # a confirmed positive, so they are not turned into antipoints.
        zero_reward = np.isclose(rewards, 0.0)
        positive_distances = self._nearest_positive_distance(perceptions)
        hard_negative_radius = self._hard_negative_radius_from_data()
        hard_negative = (
            zero_reward
            & (expected_rewards >= self.hard_negative_threshold)
            & (positive_distances > hard_negative_radius)
        )
        confidences[hard_negative] = -1.0

        nonzero_mask = ~np.isclose(confidences, 0.0)
        for idx in range(perceptions.size):
            if positive_reward[idx]:
                reason = "positive reward; stored as a point"
            elif negative_reward[idx]:
                if expected_rewards[idx] > 0.0:
                    reason = "negative reward; antipoint passes the space prediction filter"
                else:
                    reason = "negative reward; antipoint will be filtered because predicted probability is 0"
            elif hard_negative[idx]:
                reason = (
                    "zero reward; predicted membership exceeds hard-negative threshold "
                    f"and distance {positive_distances[idx]:.6g} exceeds radius "
                    f"{hard_negative_radius:.6g}"
                )
            else:
                reason = (
                    "zero reward; not a hard negative "
                    f"(predicted={expected_rewards[idx]:.6g}, "
                    f"threshold={self.hard_negative_threshold:.6g}, "
                    f"distance={positive_distances[idx]:.6g}, "
                    f"radius={hard_negative_radius:.6g})"
                )
            submitted = bool(nonzero_mask[idx])
            self.get_logger().info(
                f"Space update for {self.name}, sample {idx}: "
                f"{'submitted' if submitted else 'not submitted'}; "
                f"reward={rewards[idx]:.6g}, predicted={expected_rewards[idx]:.6g}, "
                f"confidence={confidences[idx]:.1f}; {reason}."
            )

        if np.any(nonzero_mask):
            filtered_perceptions = Container.from_dataarray(
                perceptions.read(ordered=True).isel(sample=nonzero_mask),
                container_type=perceptions.container_type,
                name=perceptions.name,
            )
            added_positions = self._add_points(
                filtered_perceptions,
                confidences[nonzero_mask],
            )
            if isinstance(added_positions, (int, np.integer)) and added_positions == -1:
                result = "space rejected all submitted samples"
            elif isinstance(added_positions, np.ndarray) and added_positions.size == 0:
                result = "space rejected all submitted samples"
            elif np.isscalar(added_positions):
                result = f"space returned insertion position {added_positions}"
            else:
                result = f"space returned insertion positions {np.asarray(added_positions).tolist()}"
            self.get_logger().info(
                f"Space insertion result for {self.name}: "
                f"{int(np.count_nonzero(nonzero_mask))} sample(s) submitted; {result}."
            )

        for idx in np.flatnonzero(positive_reward):
            self.history.appendleft(bool(positive_expected[idx])) # In positively rewarded cases, we consider the confidence to be True if the expected reward was also positive.
        for idx in np.flatnonzero(negative_reward):
            if negative_not_expected[idx]:
                self.history.appendleft(False)
        for idx in np.flatnonzero(hard_negative):
            self.history.appendleft(False)

        space_configured_penalty = 1.0 if self.space.configured else 0.5
        self.confidence = (sum(self.history) / self.history.maxlen) * space_configured_penalty
        # Set goal as learned if min_confidence is exceeded
        if not self.learned_space and self.confidence > self.min_confidence:
            self.learned_space = True
        # Flag goal if confidence goes below 75% of learned confidence 
        # (TODO: THIS MIGHT NOT BE THE BEST IDEA IF THERE ARE NODES ALREADY CREATED THAT DEPEND ON THE REWARDS OBTAINED FROM THE SPACE OF THIS GOAL, THEN, THE CODE IS COMMENTED OUT FOR NOW)
        # if self.learned_space and self.confidence < self.min_confidence * 0.75:
        #     self.learned_space = False
        self.get_logger().info(f"DEBUG - GOAL: {self.name} REWARD: {rewards} PRED_REWARD: {expected_rewards} CONF: {self.confidence}")
        self.publish_success_rate()

    def publish_success_rate(self):
        """
        Publish the confidence of the goal (``success_rate``) and whether it is learned (``flag``) on ``goal/<name>/confidence``.
        """        
        msg = SuccessRate()
        msg.node_name=self.name
        msg.node_type=self.node_type
        msg.flag=self.learned_space
        msg.success_rate=self.confidence
        self.success_publisher.publish(msg)

    def linked_drive(self):
        """
        Check if there is a drived linked to the goal.

        :return: Value that indicates if there is a linked drive.
        :rtype: bool
        """        
        for neighbor in self.neighbors:
            if neighbor["node_type"]=="Drive":
                return True
        return False

    def get_drive(self):
        """
        Returns the name of the linked drive (the first Drive among the neighbors).

        :return: Drive name, or None if there is none.
        :rtype: str
        """
        for neighbor in self.neighbors:
            if neighbor["node_type"]=="Drive":
                return neighbor["name"]         


class GoalLearnedSpaceFeatureSelection(GoalLearnedSpace):
    """Optional learned Goal that selects active features as confidence changes."""

    def __init__(
        self,
        name="goal",
        class_name="cognitive_nodes.goal.GoalLearnedSpaceFeatureSelection",
        feature_selection_trigger=None,
        feature_selection_reselect_up_ratio=1.25,
        feature_selection_reselect_down_ratio=0.75,
        feature_selection_restore_ratio=0.1,
        feature_selection_stagnation_window=100,
        feature_selection_stagnation_count=0,
        feature_selection_target_column="confidence",
        feature_selection_validation_split=0.2,
        feature_selection_error_tolerance=0.1,
        feature_selection_min_samples=20,
        feature_selection_model_cache_size=4,
        feature_selector_class="cognitive_nodes.feature_selection.LassoFeatureSelector",
        feature_selector_parameters=None,
        feature_selection_features=None,
        feature_selection_reference_confidence=None,
        feature_selection_failed_sets=None,
        space_parameters=None,
        min_confidence=0.85,
        **params,
    ):
        trigger = (
            0.5 * min_confidence
            if feature_selection_trigger is None
            else feature_selection_trigger
        )
        if not 0.0 <= trigger <= 1.0:
            raise ValueError("feature_selection_trigger must be between 0 and 1")
        if not 0.0 <= feature_selection_restore_ratio < 1.0:
            raise ValueError("feature_selection_restore_ratio must be in [0, 1)")
        if feature_selection_reselect_up_ratio <= 1.0:
            raise ValueError(
                "feature_selection_reselect_up_ratio must be greater than 1"
            )
        if not 0.0 < feature_selection_reselect_down_ratio < 1.0:
            raise ValueError(
                "feature_selection_reselect_down_ratio must be between 0 and 1"
            )
        if feature_selection_stagnation_window < 1:
            raise ValueError("feature_selection_stagnation_window must be at least 1")
        if not 0 <= feature_selection_stagnation_count < feature_selection_stagnation_window:
            raise ValueError(
                "feature_selection_stagnation_count must be non-negative and "
                "less than feature_selection_stagnation_window"
            )
        if not 0.0 < feature_selection_validation_split < 1.0:
            raise ValueError("feature_selection_validation_split must be between 0 and 1")
        if feature_selection_error_tolerance < 0.0:
            raise ValueError("feature_selection_error_tolerance cannot be negative")
        if feature_selection_min_samples < 2:
            raise ValueError("feature_selection_min_samples must be at least 2")
        if feature_selection_model_cache_size < 0:
            raise ValueError("feature_selection_model_cache_size cannot be negative")
        selector_class = class_from_classname(feature_selector_class)
        if not issubclass(selector_class, FeatureSelector):
            raise TypeError("feature_selector_class must inherit from FeatureSelector")
        feature_selector_parameters = dict(feature_selector_parameters or {})
        if feature_selection_reference_confidence is not None and not (
            0.0 <= feature_selection_reference_confidence <= 1.0
        ):
            raise ValueError(
                "feature_selection_reference_confidence must be between 0 and 1"
            )

        space_parameters = dict(space_parameters or {})
        space_parameters.setdefault(
            "feature_model_cache_size", feature_selection_model_cache_size
        )
        if feature_selection_features is not None:
            feature_selection_features = list(feature_selection_features)
            space_parameters["active_feature_labels"] = feature_selection_features

        super().__init__(
            name=name,
            class_name=class_name,
            space_parameters=space_parameters,
            min_confidence=min_confidence,
            **params,
        )
        self.feature_selection_trigger = trigger
        self.feature_selection_reselect_up_ratio = feature_selection_reselect_up_ratio
        self.feature_selection_reselect_down_ratio = feature_selection_reselect_down_ratio
        self.feature_selection_restore_ratio = feature_selection_restore_ratio
        self.feature_selection_stagnation_window = feature_selection_stagnation_window
        self.feature_selection_stagnation_count = feature_selection_stagnation_count
        self.feature_selection_target_column = feature_selection_target_column
        self.feature_selection_validation_split = feature_selection_validation_split
        self.feature_selection_error_tolerance = feature_selection_error_tolerance
        self.feature_selection_min_samples = feature_selection_min_samples
        self.feature_selection_model_cache_size = feature_selection_model_cache_size
        self.feature_selector_class = feature_selector_class
        self.feature_selector_parameters = feature_selector_parameters
        self.feature_selector = selector_class(**feature_selector_parameters)
        self.feature_selection_features = feature_selection_features
        self.feature_selection_weights = {}
        self.feature_selection_failed_sets = []
        for failed_set in feature_selection_failed_sets or []:
            self.feature_selection_failed_sets = remember_failed_feature_set(
                self.feature_selection_failed_sets,
                failed_set,
            )
        self._feature_selection_space_parameters = dict(space_parameters)
        self._feature_selection_has_run = feature_selection_features is not None
        self._feature_selection_reference_confidence = (
            feature_selection_reference_confidence
        )
        self.register_duplicate_parameters(
            feature_selection_trigger=feature_selection_trigger,
            feature_selection_reselect_up_ratio=feature_selection_reselect_up_ratio,
            feature_selection_reselect_down_ratio=feature_selection_reselect_down_ratio,
            feature_selection_restore_ratio=feature_selection_restore_ratio,
            feature_selection_stagnation_window=feature_selection_stagnation_window,
            feature_selection_stagnation_count=feature_selection_stagnation_count,
            feature_selection_target_column=feature_selection_target_column,
            feature_selection_validation_split=feature_selection_validation_split,
            feature_selection_error_tolerance=feature_selection_error_tolerance,
            feature_selection_min_samples=feature_selection_min_samples,
            feature_selection_model_cache_size=feature_selection_model_cache_size,
            feature_selector_class=feature_selector_class,
            feature_selector_parameters=dict(feature_selector_parameters),
            feature_selection_features=feature_selection_features,
            feature_selection_failed_sets=(
                list(self.feature_selection_failed_sets)
            ),
            feature_selection_reference_confidence=(
                self._feature_selection_reference_confidence
            ),
        )

    def get_duplicate_parameters(self, include_neighbors=True):
        """Reset the clone's selection baseline while keeping its active labels."""
        parameters = super().get_duplicate_parameters(include_neighbors)
        parameters.update(
            feature_selection_stagnation_count=0,
            feature_selection_failed_sets=[],
            feature_selection_reference_confidence=None,
        )
        return parameters

    def _select_active_features(self, preferred_feature_labels=None):
        data = self.space.data_container
        if data is None or len(data) < self.feature_selection_min_samples:
            sample_count = len(data) if data is not None else 0
            self.get_logger().info(
                f"DEBUG - Feature selection for Goal {self.name} is waiting "
                f"for samples: found {sample_count}, need "
                f"{self.feature_selection_min_samples}."
            )
            return False
        try:
            selected, weights = self.feature_selector.select_features(
                data,
                target_column=self.feature_selection_target_column,
                validation_split=self.feature_selection_validation_split,
                error_tolerance=self.feature_selection_error_tolerance,
                min_samples=self.feature_selection_min_samples,
                random_seed=getattr(self, "random_seed", 0),
                excluded_feature_sets=self.feature_selection_failed_sets,
                preferred_feature_labels=preferred_feature_labels,
                preferred_improvement_margin=(
                    self.feature_selection_error_tolerance * 0.5
                ),
                logger=self.get_logger(),
            )
        except FeatureSelectionNotReady as error:
            self.get_logger().info(
                f"DEBUG - Feature selection for Goal {self.name} is not ready: "
                f"{error}."
            )
            return False

        self.space.set_feature_labels(
            selected,
            validation_split=self.feature_selection_validation_split,
        )
        self.feature_selection_features = selected
        self.feature_selection_weights = weights
        self._feature_selection_reference_confidence = self.confidence
        self._feature_selection_space_parameters["active_feature_labels"] = list(
            selected
        )
        self.register_duplicate_parameters(
            feature_selection_features=selected,
            space_parameters=dict(self._feature_selection_space_parameters),
            feature_selection_reference_confidence=(
                self._feature_selection_reference_confidence
            ),
        )
        self.get_logger().info(
            f"DEBUG - Active feature labels for Goal {self.name}: {selected}; "
            f"available labels: {self.space.data_feature_labels}."
        )
        return True

    def _remember_failed_feature_set(self):
        self.feature_selection_failed_sets = remember_failed_feature_set(
            self.feature_selection_failed_sets,
            self.space.feature_labels,
        )
        self.register_duplicate_parameters(
            feature_selection_failed_sets=(
                list(self.feature_selection_failed_sets)
            )
        )

    def _set_feature_selection_stagnation_count(self, count):
        self.feature_selection_stagnation_count = count
        self.register_duplicate_parameters(
            feature_selection_stagnation_count=count
        )

    def _update_feature_selection(self):
        if not self.space or self.feature_selection_trigger == 0.0:
            return

        trigger = self.feature_selection_trigger
        confidence = self.confidence
        all_features = self.space.data_feature_labels
        if not all_features:
            return
        if (
            not self._feature_selection_has_run
            or self._feature_selection_reference_confidence is None
        ):
            if confidence >= trigger:
                self.get_logger().info(
                    f"DEBUG - Goal {self.name} confidence {confidence:.3f} "
                    f"reached feature-selection trigger {trigger:.3f}."
                )
                preferred_feature_labels = (
                    list(self.space.feature_labels)
                    if self.feature_selection_features is not None
                    else None
                )
                if self._select_active_features(
                    preferred_feature_labels=preferred_feature_labels
                ):
                    self._feature_selection_has_run = True
                    self._set_feature_selection_stagnation_count(0)
            return

        is_reduced = self.space.feature_labels != all_features
        if is_reduced and confidence < trigger * self.feature_selection_restore_ratio:
            self._set_feature_selection_stagnation_count(0)
            self.space.set_feature_labels(
                all_features,
                validation_split=self.feature_selection_validation_split,
            )
            self.feature_selection_features = None
            self._feature_selection_has_run = False
            self._feature_selection_reference_confidence = None
            self._feature_selection_space_parameters["active_feature_labels"] = list(
                all_features
            )
            self.register_duplicate_parameters(
                feature_selection_features=None,
                space_parameters=dict(self._feature_selection_space_parameters),
                feature_selection_reference_confidence=None,
            )
            self.get_logger().warning(
                f"DEBUG - Restored all feature labels for Goal {self.name}: "
                f"{all_features}; confidence {confidence:.3f} is below restore "
                f"threshold {trigger * self.feature_selection_restore_ratio:.3f}."
            )
        elif confidence < trigger * self.feature_selection_restore_ratio:
            self._set_feature_selection_stagnation_count(0)
            self._feature_selection_has_run = False
            self._feature_selection_reference_confidence = None
            self.feature_selection_features = None
            self.register_duplicate_parameters(
                feature_selection_features=None,
                feature_selection_reference_confidence=None,
            )
        else:
            reference = self._feature_selection_reference_confidence
            if reference is None:
                self._feature_selection_reference_confidence = confidence
                self._set_feature_selection_stagnation_count(0)
                self.register_duplicate_parameters(
                    feature_selection_reference_confidence=confidence
                )
                return

            upper_band = reference * self.feature_selection_reselect_up_ratio
            lower_band = reference * self.feature_selection_reselect_down_ratio
            if confidence >= upper_band or confidence <= lower_band:
                direction = "above" if confidence >= upper_band else "below"
                boundary = upper_band if direction == "above" else lower_band
                self._set_feature_selection_stagnation_count(0)
                self.get_logger().info(
                    f"DEBUG - Goal {self.name} confidence {confidence:.3f} is "
                    f"{direction} its reselection band boundary {boundary:.3f} "
                    f"(reference={reference:.3f}); re-running feature selection."
                )
                if direction == "below":
                    self._remember_failed_feature_set()
                    self._select_active_features()
                else:
                    self._select_active_features(
                        preferred_feature_labels=list(self.space.feature_labels)
                    )
            elif confidence >= self.min_confidence:
                self._set_feature_selection_stagnation_count(0)
            else:
                self._set_feature_selection_stagnation_count(
                    self.feature_selection_stagnation_count + 1
                )
                if (
                    self.feature_selection_stagnation_count
                    >= self.feature_selection_stagnation_window
                ):
                    self.get_logger().info(
                        f"DEBUG - Goal {self.name} confidence {confidence:.3f} "
                        f"remained below min_confidence "
                        f"{self.min_confidence:.3f} without crossing a "
                        "reselection band for "
                        f"{self.feature_selection_stagnation_window} messages; "
                        "treating as decline."
                    )
                    self._remember_failed_feature_set()
                    self._set_feature_selection_stagnation_count(0)
                    self._select_active_features()

    def update_space(self, perceptions, rewards):
        result = super().update_space(perceptions, rewards)
        self._update_feature_selection()
        return result


def main(args=None):
    rclpy.init(args=args)

    goal = Goal()

    rclpy.spin(goal)

    goal.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
