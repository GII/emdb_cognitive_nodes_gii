import threading
import yaml
import numpy as np
from numpy import bool_, float_

from collections import deque
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from cognitive_nodes.drive import Drive
from cognitive_nodes.policy import Policy
from cognitive_nodes.episode import Episode, container_msg_to_episode, episode_obj_to_msg
from cognitive_nodes.utils import EpisodeSubscription
from core.container import Container
from core.service_client import ServiceClientAsync
from core.utils import resolve_seed, class_from_classname

from std_msgs.msg import String
from core_interfaces.srv import GetNodeFromLTM
from cognitive_node_interfaces.srv import Execute, Predict
from core_interfaces.msg import Container as ContainerMsg


class DriveNovelty(Drive):
    """
    DriveNovelty Class, represents a drive to explore the environment.
    Its evaluation is constant (1.0), so the drive is never satisfied.
    """    
    def __init__(self, name="drive", class_name="cognitive_nodes.drive.Drive", **params):
        """
        Constructor of the DriveNovelty class.

        :param name: The name of the Drive instance.
        :type name: str
        :param class_name: The name of the Drive class, defaults to "cognitive_nodes.drive.Drive".
        :type class_name: str
        :param params: Additional parameters passed to :class:`cognitive_nodes.drive.Drive`.
        :type params: dict
        """        
        super().__init__(name, class_name, **params)

    def evaluate(self, perception=None):
        """
        Evaluation that always returns 1.0, as the drive is always active.

        :param perception: Unused perception.
        :type perception: core.container.Container or None
        :return: Evaluation of the Drive.
        :rtype: cognitive_node_interfaces.msg.Evaluation
        """        
        self.evaluation.evaluation = 1.0
        self.evaluation.timestamp = self.get_clock().now().to_msg()
        return self.evaluation
    
class PolicyNovelty(Policy):
    """
    PolicyNovelty Class, represents a policy that selects a policy from the LTM and executes it.

    The eligible policies (all the Policies in the LTM except those in ``exclude_list`` and the node itself)
    are kept in a queue that is shuffled with a random generator seeded from ``random_seed``.
    Each execution takes the next policy of the queue, and the queue is shuffled again after all of them have been selected.
    The queue is updated when the LTM changes (``/state`` topic). If no change has been received when the first execution
    arrives, the LTM is requested through its ``get_node`` service.
    """    
    def __init__(self, name='policy_novelty', exclude_list=[], ltm_id=None, **params):
        """
        Constructor of the PolicyNovelty class.

        :param name: Name of the node.
        :type name: str
        :param exclude_list: List of policies that should not be selected for executions, defaults to [].
        :type exclude_list: list
        :param ltm_id: Id of the LTM that includes the nodes.
        :type ltm_id: str
        :param params: Additional parameters passed to :class:`cognitive_nodes.policy.Policy`.
        :type params: dict
        """        
        super().__init__(name, **params)
        self.policies = PolicyQueue()
        self.LTM_id = ltm_id
        self.exclude_list=exclude_list
        self.exclude_list.append(self.name)
        self.policies_configured = False
        self.setup()
        self.counter=0
        self.ltm_subscriber = self.create_subscription(String, "/state", self.ltm_change_callback, 1, callback_group=self.cbgroup_client)
        

    def setup(self):
        """
        Setup method that configures the PolicyNovelty node.

        The policies are configured from the LTM changes topic or, if no change has been
        received yet, from an LTM request in the first execution (see execute_callback).
        """        
        random_seed = getattr(self, 'random_seed', None)
        self.rng = np.random.default_rng(resolve_seed(random_seed))
        self.ltm_client = ServiceClientAsync(self, GetNodeFromLTM, "/" + str(self.LTM_id) + "/get_node", self.cbgroup_client)

    async def request_ltm(self):
        """
        Requests data from the LTM.

        :return: LTM dump.
        :rtype: dict
        """        
        ltm_response = await self.ltm_client.send_request_async(name="")
        ltm = yaml.safe_load(ltm_response.data)
        return ltm
    
    def ltm_change_callback(self, msg):
        """
        Callback that reads the LTM change and updates the policies accordingly.

        :param msg: LTM change message.
        :type msg: std_msgs.msg.String
        """        
        self.get_logger().debug("Reading LTM Change...")
        ltm = yaml.safe_load(msg.data)
        self.configure_policies(ltm)

    def configure_policies(self, ltm_cache):
        """
        Creates a list of eligible policies to be executed and shuffles it.

        :param ltm_cache: LTM cache.
        :type ltm_cache: dict
        """        
        # Excluded policies are filtered out before merging, so that the queue is only reshuffled when the set of eligible policies changes
        policies = [policy for policy in ltm_cache["Policy"] if policy not in self.exclude_list]
        self.get_logger().info(f"Configuring Policies: {policies}")
        changes = self.policies.merge(policies)
        if changes:
            self.policies.shuffle(self.rng)
            self.counter=0
        self.policies_configured = True
        self.get_logger().info(f"Configured policies: {self.policies.queue}")

    def select_policy(self):
        """
        Selects a policy from the queue. It begins by selecting the front policy and rotates the queue, once all the queue has been iterated, the policies are shuffled.

        :return: Selected policy.
        :rtype: str
        """        
        policy=self.policies.select_policy()
        self.counter+=1

        if self.counter%len(self.policies) == 0:
            self.get_logger().info(f"DEBUG: Shuffling Policies (Counter: {self.counter} Policies: {len(self.policies)})")
            self.policies.shuffle(self.rng)
            self.counter=0

        return policy

    async def execute_callback(self, request, response):
        """
        Callback that selects a policy and then executes it. This is a coroutine and must be awaited if called directly:
        it waits for the execution of the selected policy (``policy/<name>/execute``) before answering.

        :param request: Execution request, whose perception is passed to the selected policy
        :type request: cognitive_node_interfaces.srv.Execute.Request
        :param response: Response of the execution. Includes the name of the selected policy.
        :type response: cognitive_node_interfaces.srv.Execute.Response
        :return: Response of the execution.
        :rtype: cognitive_node_interfaces.srv.Execute.Response
        """        
        if not self.policies_configured:
            self.configure_policies(await self.request_ltm())
            self.get_logger().info("Configured Novelty Policy.")
        policy = self.select_policy()
        if policy not in self.node_clients:
            self.node_clients[policy] = ServiceClientAsync(self, Execute, f"policy/{policy}/execute", callback_group=self.cbgroup_client)
        self.get_logger().info('Executing policy: ' + policy + '...')
        await self.node_clients[policy].send_request_async(perception=request.perception)
        response.policy = policy
        return response
    

class PolicyNoveltyPerception(PolicyNovelty, EpisodeSubscription):
    """
    Novelty policy that looks at the perception: it executes the policy that is predicted to lead to the perception
    that differs most from the recent ones. It is, for discrete policies, what :class:`cognitive_nodes.utility_model.NoveltyUtilityModel`
    does for continuous actions (the candidate whose predicted perception is farthest from the last perceptions).

    Every value of the perception is used, and nothing has to be configured for a particular experiment:

    - **What each policy does** is asked to the world model: its ``predict`` service receives the current perception and
      the policy (``parent_policy``) and answers the predicted perception. The world model is the one given in
      ``world_model`` or, by default, the one with the highest activation in the LTM. It must predict the effect of a policy,
      as :class:`cognitive_nodes.world_model.WorldModelLearnedPolicies` does.
    - **Which values of the perception count.** The weight of each value in the distances is its predictability, which the
      world model publishes in ``world_model/<name>/predictability``, or 0 if it is below ``min_predictability`` or the
      value has never changed. So a value that the policies never change, or that changes in a way that cannot be
      predicted, does not count; a value that the policies change in a repeatable way does. Until the world model publishes
      it, all the weights are 1.
    - **How exact the predictions are.** A learned world model predicts each value with some error, which it can publish
      in ``world_model/<name>/prediction_error_values`` (see :class:`cognitive_nodes.world_model.EvaluatorWorldModelPolicies`).
      A difference between a predicted perception and a remembered one counts only in what exceeds that error: a smaller
      difference cannot be told from an error of the model, so it is not something new. Until the world model publishes
      it, the error is 0 (the predictions are taken as exact).
    - **Where it has been.** The last ``memory_size`` perceptions, read from the episodes that the cognitive process
      publishes. With ``clear_on_reset`` they are forgotten when the world is reset, so the values that are only drawn at the
      reset cancel out (within a trial they are the same in every perception).
    - **Where each policy has been tried.** The perceptions in which each policy was executed (the last ``experience_size``),
      also read from the episodes.

    The score of each eligible policy (those of :class:`PolicyNovelty`) is::

        distance(predicted perception, closest remembered perception)     [beyond the error of the world model]
        + familiarity * distance(current perception, closest perception in which the policy was executed before)

    and the policy with the highest score is executed (ties are decided at random). A policy that has never been executed
    gets the highest score. Distances are Euclidean, with the weights above.
    """
    def __init__(self, name='policy_novelty', exclude_list=[], ltm_id=None, world_model=None, memory_size=20, experience_size=500, familiarity=1.0,
                 min_predictability=0.5, clear_on_reset=True, episodes_topic=None, episodes_msg=None, control_topic=None, control_msg=None,
                 **params):
        """
        Constructor of the PolicyNoveltyPerception class.

        :param name: Name of the node.
        :type name: str
        :param exclude_list: List of policies that should not be selected for executions, defaults to [].
        :type exclude_list: list
        :param ltm_id: Id of the LTM that includes the nodes.
        :type ltm_id: str
        :param world_model: Name of the world model that predicts the effect of the policies. Defaults to the one with the highest activation in the LTM.
        :type world_model: str
        :param memory_size: Number of perceptions remembered (the last ones), defaults to 20.
        :type memory_size: int
        :param experience_size: Number of executions of each policy whose perception is remembered (the last ones), defaults to 500.
        :type experience_size: int
        :param familiarity: Weight of the second term of the score: how far the current perception is from the ones in which the policy was executed before. Defaults to 1.0.
        :type familiarity: float
        :param min_predictability: Predictability that a value of the perception needs to count in the distances, defaults to 0.5.
        :type min_predictability: float
        :param clear_on_reset: Forget the remembered perceptions when the world is reset, defaults to True.
        :type clear_on_reset: bool
        :param episodes_topic: Topic where the episodes are published. Defaults to the one of the ``Control`` section of the experiment file.
        :type episodes_topic: str
        :param episodes_msg: Class of the message of the episodes. Defaults to the one of the ``Control`` section.
        :type episodes_msg: str
        :param control_topic: Control topic, where the resets of the world are notified. Defaults to the one of the ``Control`` section.
        :type control_topic: str
        :param control_msg: Class of the message of the control topic. Defaults to the one of the ``Control`` section.
        :type control_msg: str
        :param params: Additional parameters passed to :class:`PolicyNovelty`.
        :type params: dict
        :raises ValueError: If the topics are neither given nor defined in the ``Control`` section of the experiment file.
        """
        self.model_lock = threading.Lock()   # The episodes arrive in a callback, the policy is selected in another one
        self.world_model = world_model
        self.world_models = {}               # World models of the LTM, with their activation
        self.predict_clients = {}
        self.predictability_subscriptions = {}
        self.predictability = {}             # Per value of the perception: the last one published by the world model
        self.error_subscriptions = {}
        self.prediction_error = {}           # Per value of the perception: the error of the predictions, published by the world model
        super().__init__(name, exclude_list=exclude_list, ltm_id=ltm_id, **params)
        self.memory_size = int(memory_size)
        self.experience_size = int(experience_size)
        self.familiarity = float(familiarity)
        self.min_predictability = float(min_predictability)
        self.clear_on_reset = clear_on_reset
        self.reset_memory(None)
        control = getattr(self, "Control", None) or {}
        episodes_topic = episodes_topic or control.get("episodes_topic")
        episodes_msg = episodes_msg or control.get("episodes_msg")
        control_topic = control_topic or control.get("control_topic")
        control_msg = control_msg or control.get("control_msg")
        if not (episodes_topic and episodes_msg and control_topic and control_msg):
            raise ValueError("PolicyNoveltyPerception needs the episodes and control topics: give them as parameters or define them in Control")
        self.cbgroup_novelty = MutuallyExclusiveCallbackGroup()
        self.configure_episode_subscription(episodes_topic, episodes_msg, self.cbgroup_novelty)
        self.control_subscription = self.create_subscription(class_from_classname(control_msg), control_topic, self.control_callback, 10, callback_group=self.cbgroup_novelty)

    def reset_memory(self, labels):
        """
        Forgets everything, and prepares the memories for perceptions with the given values.

        :param labels: Labels of the values of the perception, or None if they are not known yet.
        :type labels: list
        """
        self.labels = list(labels) if labels else None
        self.recent = deque(maxlen=self.memory_size)   # Last perceptions
        self.tried = {}        # Per policy: perceptions in which it was executed (a ring of experience_size rows)
        self.executions = {}   # Per policy: number of executions seen so far
        self.update_weights()

    def update_weights(self):
        """
        Weights of the values of the perception in the distances, from the predictability published by the world model,
        and error of the predictions of each value, also published by the world model.
        """
        if not self.labels:
            self.weights = np.ones(0)
        elif not self.predictability:
            self.weights = np.ones(len(self.labels))
        else:
            values = np.array([self.predictability.get(label, np.nan) for label in self.labels], dtype=float)
            self.weights = np.where(np.nan_to_num(values, nan=0.0) >= self.min_predictability, np.nan_to_num(values, nan=0.0), 0.0)
        # Error of the predictions of each value: 0 for those that the world model has not published
        self.errors = np.nan_to_num(np.array([self.prediction_error.get(label, 0.0) for label in (self.labels or [])], dtype=float), nan=0.0)

    def perception_values(self, perception, learn_labels=True):
        """
        Values of a perception as an array, in the order of the first perception received.

        :param perception: The perception. Only its last sample is used.
        :type perception: core.container.Container
        :param learn_labels: If the values of the perception are not the known ones (other labels), forget everything and
            start again with them (True) or return None (False).
        :type learn_labels: bool
        :return: The values, or None if there is no perception.
        :rtype: numpy.ndarray | None
        """
        if perception is None or len(perception) == 0:
            return None
        values, _ = perception.read_numpy()
        labels = list(perception.feature_labels)
        if self.labels is None or set(labels) != set(self.labels):
            if not learn_labels:
                return None
            if self.labels is not None:
                self.get_logger().warning("The values of the perception have changed: novelty starts again.")
            self.reset_memory(labels)
        row = np.asarray(values, dtype=float).reshape(len(perception), -1)[-1]
        if labels != self.labels:
            row = row[[labels.index(label) for label in self.labels]]
        return row

    def distance(self, difference):
        """
        Weighted Euclidean norm of one or several differences between perceptions.

        :param difference: Differences, one per row (or a single one).
        :type difference: numpy.ndarray
        :return: The norms.
        :rtype: numpy.ndarray | float
        """
        return np.sqrt((self.weights * difference ** 2).sum(axis=-1))

    def stored(self, policy):
        """
        Number of executions of a policy whose perception is remembered.

        :param policy: Name of the policy.
        :type policy: str
        :return: Number of valid rows of its memory.
        :rtype: int
        """
        return min(self.executions.get(policy, 0), self.experience_size)

    def configure_policies(self, ltm_cache):
        """
        Creates the list of eligible policies (see :class:`PolicyNovelty`) and reads the world models of the LTM.

        :param ltm_cache: Data of the LTM.
        :type ltm_cache: dict
        """
        self.world_models = {name: (data or {}).get("activation", 0.0) for name, data in (ltm_cache.get("WorldModel") or {}).items()}
        super().configure_policies(ltm_cache)

    def current_world_model(self):
        """
        World model that is asked for the predictions: the one of the ``world_model`` parameter or, by default, the one
        with the highest activation in the LTM (the first one if several have it). The first time a world model is used,
        the node subscribes to its predictability and to the error of its predictions.

        :return: Name of the world model, or None if the LTM has none.
        :rtype: str | None
        """
        world_model = self.world_model
        if world_model is None and self.world_models:
            world_model = max(self.world_models, key=self.world_models.get)
        if world_model is not None and world_model not in self.predictability_subscriptions:
            self.predict_clients[world_model] = ServiceClientAsync(self, Predict, f"world_model/{world_model}/predict", callback_group=self.cbgroup_client)
            self.predictability_subscriptions[world_model] = self.create_subscription(
                ContainerMsg, f"world_model/{world_model}/predictability", lambda msg, name=world_model: self.predictability_callback(msg, name), 1, callback_group=self.cbgroup_novelty
            )
            self.error_subscriptions[world_model] = self.create_subscription(
                ContainerMsg, f"world_model/{world_model}/prediction_error_values", lambda msg, name=world_model: self.prediction_error_callback(msg, name), 1, callback_group=self.cbgroup_novelty
            )
        return world_model

    def predictability_callback(self, msg, world_model):
        """
        Reads the predictability of each value of the perception that a world model publishes.

        :param msg: Message with one row and a column per value of the perception.
        :type msg: core_interfaces.msg.Container
        :param world_model: Name of the world model that published it.
        :type world_model: str
        """
        container = Container.from_msg(msg)
        if container is None or len(container) == 0 or world_model != self.current_world_model():
            return
        values, _ = container.read_numpy()
        with self.model_lock:
            self.predictability = dict(zip(container.feature_labels, (float(value) for value in np.asarray(values, dtype=float).reshape(len(container), -1)[-1])))
            self.update_weights()

    def prediction_error_callback(self, msg, world_model):
        """
        Reads the error of the predictions of each value of the perception that a world model publishes.

        :param msg: Message with one row and a column per value of the perception.
        :type msg: core_interfaces.msg.Container
        :param world_model: Name of the world model that published it.
        :type world_model: str
        """
        container = Container.from_msg(msg)
        if container is None or len(container) == 0 or world_model != self.current_world_model():
            return
        values, _ = container.read_numpy()
        with self.model_lock:
            self.prediction_error = dict(zip(container.feature_labels, (float(value) for value in np.asarray(values, dtype=float).reshape(len(container), -1)[-1])))
            self.update_weights()

    def beyond_error(self, difference):
        """
        What is left of the differences between predicted perceptions and real ones once the error of the predictions of
        each value is taken away: a difference within the error becomes 0.

        :param difference: Differences, one per row (or a single one).
        :type difference: numpy.ndarray
        :return: The differences beyond the error of the world model.
        :rtype: numpy.ndarray
        """
        return np.sign(difference) * np.maximum(np.abs(difference) - self.errors, 0.0)

    def control_callback(self, msg):
        """
        Forgets the remembered perceptions when the cognitive process notifies that the world has been reset.

        :param msg: Message of the control topic.
        :type msg: cognitive_processes_interfaces.msg.ControlMsg
        """
        if self.clear_on_reset and msg.command == "reset_world":
            with self.model_lock:
                self.recent.clear()

    def episode_callback(self, msg):
        """
        Remembers, from an episode, the perception in which the policy was executed and the perception reached.

        :param msg: Message of the episodes topic, with a flattened episode.
        :type msg: core_interfaces.msg.Container
        """
        episode = container_msg_to_episode(msg)
        with self.model_lock:
            before = self.perception_values(episode.old_perception)
            after = self.perception_values(episode.perception)
            if after is None:
                return
            policy = episode.parent_policy
            if before is not None and len(before) == len(after) and policy and policy not in self.exclude_list:
                if policy not in self.tried:
                    self.tried[policy] = np.zeros((self.experience_size, len(after)))
                self.tried[policy][self.executions.get(policy, 0) % self.experience_size] = before
                self.executions[policy] = self.executions.get(policy, 0) + 1
            self.recent.append(after)

    async def predict_perceptions(self, perception):
        """
        Asks the world model for the perception that each eligible policy is predicted to lead to from a perception.
        This is a coroutine: the requests are sent together and their answers are awaited.

        :param perception: The current perception.
        :type perception: core.container.Container
        :return: The predicted perception of each policy. Empty if there is no perception or no world model.
        :rtype: dict
        """
        world_model = self.current_world_model()
        if perception is None or len(perception) == 0 or world_model is None:
            return {}
        client = self.predict_clients[world_model]
        if not client.cli.service_is_ready():
            await client.wait_for_service_async()
        futures = {}
        for policy in list(self.policies.queue):
            episode = Episode(old_perception=perception, parent_policy=policy)
            futures[policy] = client.cli.call_async(Predict.Request(input_episodes=episode_obj_to_msg(episode)))
        predicted = {}
        for policy, future in futures.items():
            response = await future
            predicted[policy] = container_msg_to_episode(response.output_episodes).perception
        return predicted

    def select_policy(self, perception=None, predicted=None):
        """
        Selects the policy with the highest novelty score for the current perception (see the description of the class).
        Without a perception, the policy is selected as in :class:`PolicyNovelty`.

        :param perception: The current perception.
        :type perception: core.container.Container
        :param predicted: Perception that each policy is predicted to lead to (see :meth:`predict_perceptions`). A policy
            without a prediction is expected to leave the perception as it is.
        :type predicted: dict
        :return: Selected policy.
        :rtype: str
        """
        predicted = predicted or {}
        with self.model_lock:
            current = self.perception_values(perception)
            policies = list(self.policies.queue)
            if current is None or not policies:
                return super().select_policy()
            if not self.recent or not np.array_equal(self.recent[-1], current):
                self.recent.append(current)   # e.g. the first perception after a reset
            recent = np.array(self.recent)
            scores = np.full(len(policies), np.inf)   # A policy that was never executed goes first
            for i, policy in enumerate(policies):
                stored = self.stored(policy)
                if stored:
                    expected = self.perception_values(predicted.get(policy), learn_labels=False)
                    if expected is None:
                        expected = current
                    difference = self.tried[policy][:stored] - current
                    closest = np.linalg.norm(difference, axis=1).argmin()
                    scores[i] = self.distance(self.beyond_error(recent - expected)).min() + self.familiarity * self.distance(difference[closest])
            best = scores.max()
            candidates = np.flatnonzero(np.isinf(scores) if np.isinf(best) else np.isclose(scores, best))
            selected = policies[int(self.rng.choice(candidates))]
            self.counter += 1
            if self.counter % 500 == 1:
                self.get_logger().info(f"Novelty weights of the perception: { {label: round(float(weight), 2) for label, weight in zip(self.labels, self.weights)} }")
                self.get_logger().info(f"Errors of the predicted perception: { {label: round(float(error), 3) for label, error in zip(self.labels, self.errors)} }")
            self.get_logger().info(f"Novelty scores: { {policy: round(float(score), 3) for policy, score in zip(policies, scores)} }")
            return selected

    async def execute_callback(self, request, response):
        """
        Callback that selects a policy for the perception of the request and then executes it. This is a coroutine and must be
        awaited if called directly: it waits for the predictions of the world model and for the execution of the selected
        policy (``policy/<name>/execute``) before answering.

        :param request: Execution request, whose perception is used to select the policy and is passed to it.
        :type request: cognitive_node_interfaces.srv.Execute.Request
        :param response: Response of the execution. Includes the name of the selected policy.
        :type response: cognitive_node_interfaces.srv.Execute.Response
        :return: Response of the execution.
        :rtype: cognitive_node_interfaces.srv.Execute.Response
        """
        if not self.policies_configured:
            self.configure_policies(await self.request_ltm())
            self.get_logger().info("Configured Novelty Policy.")
        perception = Container.from_msg(request.perception)
        policy = self.select_policy(perception, await self.predict_perceptions(perception))
        if policy not in self.node_clients:
            self.node_clients[policy] = ServiceClientAsync(self, Execute, f"policy/{policy}/execute", callback_group=self.cbgroup_client)
        self.get_logger().info('Executing policy: ' + policy + '...')
        await self.node_clients[policy].send_request_async(perception=request.perception)
        response.policy = policy
        return response


class PolicyQueue:
    """
    PolicyQueue Class, wrapper over the builtin deque object to create a policy queue.
    """    
    def __init__(self):
        """
        Constructor of the PolicyQueue class.
        """
        self.queue = deque()

    def select_policy(self):
        """
        Selects a policy from the queue. It begins by selecting the front policy and rotates the queue.

        :return: Selected policy.
        :rtype: str
        """
        policy = self.front()
        self.queue.rotate(1)
        return policy
    
    def shuffle(self, rng: np.random.Generator):
        """
        Shuffles the queue using the provided random number generator.

        :param rng: Random number generator to use for shuffling.
        :type rng: np.random.Generator
        """
        rng.shuffle(self.queue)

    def find_differences(self, items):
        """
        Finds the differences between the current queue and the provided items.

        :param items: List of items to compare with the queue.
        :type items: list
        :return: Tuple containing the new items and the missing items.
        :rtype: tuple (new_items, missing_items)
        """
        new = [x for x in items if x not in self.queue]
        missing = [x for x in self.queue if x not in items]
        return new, missing
    
    def merge(self, items):
        """
        Merges the current queue with the provided items. It adds new items and removes missing items.

        :param items: List of items to merge with the queue.
        :type items: list
        :return: True if there are changes, False otherwise.
        :rtype:  bool
        """
        new, missing = self.find_differences(items)
        for item in new:
            self.enqueue(item)
        for item in missing:
            self.remove(item)
        if not new and not missing:
            return False
        return True

    #Default access and change methods

    def enqueue(self, item):
        """
        Adds an item to the front of the queue.

        :param item: Item to add to the queue.
        :type item: str
        :return: None
        :rtype: NoneType
        """
        return self.queue.appendleft(item)
    
    def dequeue(self):
        """
        Removes the last item from the queue.

        :return: The last item in the queue.
        :rtype: str
        """
        return self.queue.pop()
    
    def remove(self, item):
        """
        Removes an item from the queue.

        :param item: Item to remove from the queue.
        :type item: str
        :return: True if the item was removed, False otherwise.
        :rtype: bool
        """
        if item in self.queue:
            self.queue.remove(item)
            return True
        return False
    
    def isEmpty(self):
        """
        Checks if the queue is empty.

        :return: True if the queue is empty, False otherwise
        :rtype: bool
        """
        return len(self.queue) == 0
    
    def front(self):
        """
        Returns the first item in the queue.

        :return: The first item in the queue.
        :rtype: str
        """
        return self.queue[-1]
    
    def rear(self):
        """
        Returns the last item in the queue.

        :return: The last item in the queue.
        :rtype: str
        """
        return self.queue[0]
    
    def exists(self, item):
        """
        Checks if an item exists in the queue.

        :param item: Item to check for existence in the queue.
        :type item: str
        :return: True if the item exists in the queue, False otherwise.
        :rtype: bool
        """
        return item in self.queue
    
    def __len__(self):
        """
        Returns the length of the queue.

        :return: The length of the queue.
        :rtype: int
        """
        return len(self.queue)
