import time
import rclpy
import numpy as np
from copy import deepcopy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.impl.rcutils_logger import RcutilsLogger

from cognitive_nodes.episode import Episode, container_msg_to_episode
from cognitive_nodes.deliberative_model import DeliberativeModel, Learner, ANNLearner, Evaluator
from cognitive_nodes.episodic_buffer import EpisodicBuffer
from simulators.scenarios_2D import SimpleScenario, EntityType
from core.utils import class_from_classname
from core.container import Container


from cognitive_node_interfaces.msg import SuccessRate, Perception
from core_interfaces.msg import Container as ContainerMsg




class WorldModel(DeliberativeModel):
    """
    World Model class: A static world model that is always active (activation 1.0, confidence 1.0).

    This base class does not predict anything: :meth:`predict` returns the old perception of the episodes as the prediction.
    Services are published with the prefix ``world_model/<name>/`` (see :class:`cognitive_nodes.deliberative_model.DeliberativeModel`).
    """
    def __init__(self, name='world_model', class_name = 'cognitive_nodes.world_model.WorldModel', node_type="WorldModel", service_prefix="world_model", prediction_srv_type="cognitive_node_interfaces.srv.Predict", **params):
        """
        Constructor of the World Model class.

        Initializes a World Model instance with the given name and registers it in the LTM.

        :param name: The name of the World Model instance.
        :type name: str
        :param class_name: The name of the World Model class.
        :type class_name: str
        :param node_type: The type of the node, defaults to "WorldModel".
        :type node_type: str
        :param service_prefix: Prefix of the services of the node, defaults to "world_model".
        :type service_prefix: str
        :param prediction_srv_type: Class name of the type of the prediction service, defaults to "cognitive_node_interfaces.srv.Predict".
        :type prediction_srv_type: str
        :param params: Additional parameters passed to :class:`cognitive_nodes.deliberative_model.DeliberativeModel`.
        :type params: dict
        """
        super().__init__(name, class_name, node_type=node_type, service_prefix=service_prefix, prediction_srv_type=prediction_srv_type, **params)
        self.episodic_buffer=None
        self.learner=None
        self.confidence_evaluator=None
        self.activation.activation = 1.0
        self.metacognitive_params["confidence"] = 1.0

    def predict(self, input_episodes: Episode) -> Episode:
        """Predict output episodes from input episodes using the world model.
        The base class does not implement any prediction: it logs a warning and returns the old perceptions as the predicted perceptions.

        :param input_episodes: Episode with the old perceptions and actions. It can have several rows (one per sample).
        :type input_episodes: Episode
        :return: Episode whose ``perception`` is the ``old_perception`` of the input.
        :rtype: Episode
        """        
        self.get_logger().warning("The base WorldModel class does not implement any prediction. Returning the old perceptions.")
        return Episode(perception=input_episodes.old_perception)
    


class WorldModelLearned(WorldModel):
    """
    WorldModelLearned class: A world model that uses episodes to learn the dynamics of the world.

    The node subscribes to a topic of episodes (flattened episodes in a :class:`core_interfaces.msg.Container`) and stores them in an
    episodic buffer with two parts: a main buffer to train the learner and a secondary one to evaluate it. The inputs of the
    model are ``old_perception`` and ``action`` and the output is ``perception``. The learner (an
    :class:`cognitive_nodes.deliberative_model.ANNLearner`) is trained when the main buffer is full and at least ``train_sample``
    new samples have arrived, and evaluated when the secondary buffer is filled with new samples. The evaluation updates
    the confidence of the node (see :class:`EvaluatorWorldModel`) and publishes the prediction error.
    Episodes with ``parent_policy`` equal to ``reset_world`` are not stored.
    """
    def __init__(self, name='world_model', class_name='cognitive_nodes.world_model.WorldModel', episodes_msg='core_interfaces.msg.Container', episodes_topic=None,  main_size=2000, secondary_size=50, train_sample=200, train_split=0.80, validation_split=0.1, retrain=True, learner_params={}, **params):
        """
        Constructor of the WorldModelLearned class.

        :param name: The name of the World Model instance.
        :type name: str
        :param class_name: The name of the World Model class.
        :type class_name: str
        :param episodes_msg: Class name of the message type of the episodes topic, defaults to 'core_interfaces.msg.Container'.
        :type episodes_msg: str
        :param episodes_topic: The topic to subscribe to for episodes. It is required.
        :type episodes_topic: str
        :param main_size: Maximum size of the main buffer (training samples), defaults to 2000.
        :type main_size: int
        :param secondary_size: Maximum size of the secondary buffer (test samples), defaults to 50.
        :type secondary_size: int
        :param train_sample: Number of new samples in the main buffer needed to train the learner, defaults to 200.
        :type train_sample: int
        :param train_split: Fraction of the new episodes that go to the main buffer; the rest go to the secondary one, defaults to 0.80.
        :type train_split: float
        :param validation_split: Fraction of the training samples used for validation in each training, defaults to 0.1.
        :type validation_split: float
        :param retrain: If True, the learner is trained again every time there are enough new samples; if False it is trained only once, defaults to True.
        :type retrain: bool
        :param learner_params: Parameters passed to the :class:`cognitive_nodes.deliberative_model.ANNLearner`.
        :type learner_params: dict
        :param params: Additional parameters passed to :class:`WorldModel`.
        :type params: dict
        :raises ValueError: If ``episodes_topic`` is not provided.
        """
        super().__init__(name, class_name, **params)
        self.cbgroup_episodes = MutuallyExclusiveCallbackGroup()
        
        self.episodes_topic = episodes_topic
        if self.episodes_topic is None:
            raise ValueError("episodes_topic must be provided for WorldModelLearned")

        self.episode_subscription = self.create_subscription(
            class_from_classname(episodes_msg),
            self.episodes_topic,
            self.episode_callback,
            10,
            callback_group=self.cbgroup_server
        )

        self.episodic_buffer = EpisodicBuffer(
            node = self,
            main_size= main_size,
            secondary_size= secondary_size,
            train_split= train_split,
            inputs = ["old_perception", "action"],
            outputs = ["perception"],
        )

        self.learner = ANNLearner(self, self.episodic_buffer, **learner_params)

        self.confidence_evaluator = EvaluatorWorldModel(self, self.learner, self.episodic_buffer)

        self.retrain = retrain
        self.train_sample = train_sample
        self.validation_split = validation_split

    def predict(self, input_episodes: Episode) -> Episode:
        """Predict output episodes from input episodes using the learner.

        The inputs of the learner are built from the ``old_perception`` and ``action`` of the episode. If the labels of the
        buffer are not defined yet, or the learner is not configured (it has not been trained), the
        old perceptions are returned as the predicted perceptions.

        :param input_episodes: Episode with the old perceptions and actions. It can have several rows (one per sample).
        :type input_episodes: Episode
        :return: Episode with the predicted perceptions (one row per input row).
        :rtype: Episode
        """  
        if not self.episodic_buffer.input_labels or not self.episodic_buffer.output_labels:
            self.get_logger().warning("Episodic buffer input or output labels are not defined. Returning the old perceptions.")
            return Episode(perception=input_episodes.old_perception)  # If the model is not configured, the perception is not expected to change
        input_data = self.episodic_buffer.input_episodes_to_matrix(input_episodes)
        self.get_logger().info(f"Data for prediction: {input_data.shape} samples. Ex: {input_data[:2]}")
        predictions = self.learner.call(input_data)
        if predictions is None:
            self.get_logger().warning("No predictions were made by the learner. Returning the old perceptions.")
            predicted_episodes = Episode(perception=input_episodes.old_perception)  # If the model is not configured, return the input episodes with updated perceptions
        else:
            self.get_logger().debug(f"Predictions: {predictions}")
            self.get_logger().debug(f"Output labels: {self.episodic_buffer.output_labels}")
            predicted_episodes = self.episodic_buffer.matrix_to_output_episodes(predictions)
        self.get_logger().info(f"Prediction made: {len(predicted_episodes)} episodes")
        return predicted_episodes
    

    def episode_callback(self, msg):
            """
            Callback for the episode subscription. It receives an episode message and adds it to the episodic buffer
            (episodes with ``parent_policy`` equal to ``reset_world`` are ignored). Then it trains the learner and/or evaluates it if
            there are enough new samples (see the class documentation).

            :param msg: The episode message received.
            :type msg: core_interfaces.msg.Container
            """
            episode = container_msg_to_episode(msg)
            if episode.old_perception is None or episode.action is None or episode.perception is None:
                # Not a transition (e.g. ModelCreationPolicy's episode when the last episode had no
                # action): add_episode would raise "Missing source labels" in this subscription
                # callback, which stops the executor and destroys every node of this execution node.
                self.get_logger().debug(f"Incomplete episode from [{episode.parent_policy}] not added to buffer.")
            elif episode.parent_policy != "reset_world":
                self.episodic_buffer.add_episode(episode)
                self.get_logger().info(f"Episode added to buffer \n New train samples: {self.episodic_buffer.new_sample_count_main}, New test samples: {self.episodic_buffer.new_sample_count_secondary}")

                
                # Train the buffer every train samples, but only if the main buffer is full
                if self.episodic_buffer.main_size == self.episodic_buffer.main_max_size and self.episodic_buffer.new_sample_count_main >= self.train_sample:
                    if not self.learner.configured or self.retrain:   
                        sample_size = max(self.train_sample, self.episodic_buffer.new_sample_count_main)
                        self.get_logger().info(f"Training the learner with {sample_size} new episodes")
                        x_train, y_train = self.episodic_buffer.get_train_samples(shuffle=True, n_samples=sample_size)
                        self.learner.train(x_train, y_train, validation_split=self.validation_split)
                        self.episodic_buffer.reset_new_sample_count(main=True, secondary=False)
                        self.get_logger().info("Learner trained with new episodes")

                if self.episodic_buffer.new_sample_count_secondary >= self.episodic_buffer.secondary_max_size and self.learner.configured:
                    self.get_logger().info("Evaluating the learner with the new episodes")
                    self.confidence_evaluator.evaluate()
                    self.confidence_evaluator.publish_prediction_error()
                    self.episodic_buffer.reset_new_sample_count(main=False, secondary=True)
                    self.get_logger().info("Learner evaluated with new episodes")
            else:
                self.get_logger().info("Reset world episode received. Episode not added to buffer.")

    
    
class WorldModelLearnedPolicies(WorldModelLearned):
    """
    WorldModelLearnedPolicies class: the learned world model (:class:`WorldModelLearned`) for a robot that acts by executing
    policies of the LTM as a whole (e.g. fruit_serve), where the action of an episode is the policy that was executed.

    It works as :class:`WorldModelLearned`: the episodes that the cognitive process publishes go to the episodic buffer (the
    main part trains the learner, the secondary part tests it), an :class:`cognitive_nodes.deliberative_model.ANNLearner`
    learns from them, and the evaluator measures its error on the test episodes, which sets the confidence of the node.
    The node starts knowing nothing, and nothing has to be configured for a particular experiment. The differences are:

    - **The action is the policy.** These episodes have no ``action``: the policy that was executed is their
      ``parent_policy``. The node writes it as the action of the episode, with one value per policy seen so far (1 for the
      executed one, 0 for the others), so the inputs of the learner are the perception and the policy.
    - **A policy that is executed for the first time** gets a new input. The episodes already stored have 0 in it and the
      network, if it has been trained, keeps its weights (those of the new input start at 0).
    - **It learns from the start.** The learner is trained for the first time when the main buffer has ``min_samples``
      episodes, and again every ``train_sample`` new ones, always with all the episodes of the main buffer.
      (:class:`WorldModelLearned` waits until the main buffer is full.) Until the first training, and for a policy that has
      never been executed, the prediction is the old perception.
    - **The learner predicts the change** of the perception (``perception`` minus ``old_perception``), and the prediction
      of the node is the old perception plus that change. The values that a policy does not change are then right from
      the beginning, and the network only has to learn the effect of each policy.
    - **The error of each value of the perception.** After every training the evaluator
      (:class:`EvaluatorWorldModelPolicies`) measures on the test episodes, for each value of the perception, the error of
      the predictions and how much of its changes they explain. It publishes both for the nodes that use the predictions
      (see :class:`cognitive_nodes.novelty.PolicyNoveltyPerception`).
    """
    def __init__(self, name='world_model', class_name='cognitive_nodes.world_model.WorldModelLearnedPolicies', episodes_msg='core_interfaces.msg.Container', secondary_size=500, min_samples=200, episodes_queue=1000, learner_params=None, **params):
        """
        Constructor of the WorldModelLearnedPolicies class.

        :param name: The name of the World Model instance.
        :type name: str
        :param class_name: The name of the World Model class.
        :type class_name: str
        :param episodes_msg: Class name of the message type of the episodes topic, defaults to 'core_interfaces.msg.Container'.
        :type episodes_msg: str
        :param secondary_size: Maximum size of the secondary buffer (test samples), defaults to 500: the errors of each
            value of the perception are measured with them.
        :type secondary_size: int
        :param min_samples: Episodes in the main buffer needed for the first training, defaults to 200.
        :type min_samples: int
        :param episodes_queue: Episodes that can wait while the learner is trained, defaults to 1000
            (:class:`WorldModelLearned` keeps 10, and the rest are lost).
        :type episodes_queue: int
        :param learner_params: Parameters passed to the :class:`cognitive_nodes.deliberative_model.ANNLearner`. Its output is
            linear unless they say otherwise (a change can be negative).
        :type learner_params: dict
        :param params: Additional parameters passed to :class:`WorldModelLearned` (``episodes_topic`` is required).
        :type params: dict
        """
        learner_params = {"output_activation": "linear", **(learner_params or {})}
        super().__init__(name, class_name, episodes_msg=episodes_msg, secondary_size=secondary_size, learner_params=learner_params, **params)
        # The same subscription with a longer queue: the episodes that arrive during a training wait for it to finish
        self.destroy_subscription(self.episode_subscription)
        self.episode_subscription = self.create_subscription(class_from_classname(episodes_msg), self.episodes_topic, self.episode_callback, int(episodes_queue), callback_group=self.cbgroup_server)
        self.min_samples = int(min_samples)
        self.policies = []    # Policies seen in the episodes, in the order of their inputs
        self.trainings = 0
        # The evaluator of WorldModelLearned is replaced by the one that also measures the error of each value
        self.destroy_publisher(self.confidence_evaluator.prediction_error_publisher)
        self.confidence_evaluator = EvaluatorWorldModelPolicies(self, self.learner, self.episodic_buffer)
        if self.learner.configured:
            # A network loaded from a file (``model_file``) is of no use: the policies of its inputs are not known
            self.get_logger().warning("World model: the network of model_file is ignored, because the policies of its inputs are not known.")
            self.learner.configured = False

    def policy_action(self, policy, perception):
        """
        The action of an episode in which a policy is executed: one value per known policy, 1 for the executed one.

        :param policy: Name of the policy. It must be a known one (see :meth:`add_policy`).
        :type policy: str
        :param perception: Perception in which it is executed, which gives the number of rows and the timestamps.
        :type perception: core.container.Container
        :return: The action.
        :rtype: core.container.Container
        """
        _, timestamps = perception.read_numpy()
        values = np.zeros((len(perception), len(self.policies)))
        values[:, self.policies.index(policy)] = 1.0
        action = Container("action", max_size=len(perception), container_type="action", labels=list(self.policies))
        action.push(values, src_labels=list(self.policies), timestamps=np.asarray(timestamps))
        return action

    def add_policy(self, policy):
        """
        Adds an input for a policy that has been executed for the first time. The episodes already stored get 0 in it
        (they executed another policy) and the network, if it exists, keeps its weights: those of the new input are 0.

        :param policy: Name of the policy.
        :type policy: str
        """
        self.policies.append(policy)
        buffer = self.episodic_buffer
        if buffer.main_buffer is not None:
            label = f"action:{policy}"
            for container in (buffer.main_buffer, buffer.secondary_buffer):
                # A push without samples: it only adds the label to the container
                container.push(np.zeros((0, 1)), src_labels=[label], timestamps=np.zeros(0), extend_labels=True, allow_missing=True, fill_value=0.0)
            buffer.input_labels.append(label)
        if self.learner.configured:
            old_weights = {key: value.clone() for key, value in self.learner.get_weights().items()}
            self.learner.configure_model(self.learner.input_length + 1, self.learner.output_length)
            weights = {}
            for key, value in self.learner.get_weights().items():
                if value.shape == old_weights[key].shape:
                    weights[key] = old_weights[key]
                else:   # The weights of the inputs: one more column
                    weights[key] = value.clone().zero_()
                    weights[key][:, :old_weights[key].shape[1]] = old_weights[key]
            self.learner.set_weights(weights)
            self.get_logger().info(f"World model: new input for the policy {policy} ({len(self.policies)} policies)")

    def old_values(self, inputs):
        """
        The old value of each output (``perception:<x>`` -> ``old_perception:<x>``) in some inputs of the learner.

        :param inputs: Inputs, one row per sample.
        :type inputs: numpy.ndarray
        :return: The old perceptions, with the columns in the order of the outputs.
        :rtype: numpy.ndarray
        """
        labels = self.episodic_buffer.input_labels
        return inputs[:, [labels.index(label.replace("perception:", "old_perception:", 1)) for label in self.episodic_buffer.output_labels]]

    def train(self):
        """
        Trains the learner with all the episodes of the main buffer, and then measures its error on the test episodes.
        """
        buffer = self.episodic_buffer
        x_train, y_train = buffer.get_train_samples(shuffle=True)
        start = time.monotonic()
        self.learner.train(x_train, y_train - self.old_values(x_train), validation_split=self.validation_split, verbose=0)
        buffer.reset_new_sample_count(main=True, secondary=False)
        self.trainings += 1
        if buffer.secondary_size > 0:
            self.confidence_evaluator.evaluate()
            self.confidence_evaluator.publish_prediction_error()
            buffer.reset_new_sample_count(main=False, secondary=True)
        self.get_logger().info(
            f"World model: training {self.trainings} with {len(x_train)} episodes of {len(self.policies)} policies in {time.monotonic() - start:.1f} s, "
            f"error on {buffer.secondary_size} test episodes: {self.confidence_evaluator.prediction_error:.4f}"
        )

    def predict(self, input_episodes: Episode) -> Episode:
        """
        Predicts the perception after executing the policy of the episode (``parent_policy``) in each of its old perceptions.

        :param input_episodes: Episode with the old perceptions (one per row) and the policy in ``parent_policy``.
        :type input_episodes: Episode
        :return: Episode with the predicted perceptions (one row per input row). They are the old perceptions if the
            learner has not been trained yet or the policy has never been executed.
        :rtype: Episode
        """
        old_perception = input_episodes.old_perception
        policy = input_episodes.parent_policy
        if not old_perception or policy not in self.policies or not self.learner.configured:
            return Episode(perception=old_perception)   # Nothing is known: the perception is not expected to change
        input_episodes.action = self.policy_action(policy, old_perception)
        inputs = self.episodic_buffer.input_episodes_to_matrix(input_episodes)
        predicted = self.old_values(inputs) + self.learner.call(inputs)
        return self.episodic_buffer.matrix_to_output_episodes(predicted)

    def episode_callback(self, msg):
        """
        Callback for the episode subscription: the episode, with its policy as the action, goes to the episodic buffer, and
        the learner is trained if there are enough new episodes (see the class documentation). Episodes without a policy or
        without both perceptions, and those of the resets of the world (``reset_world``), are ignored.

        :param msg: The episode message received.
        :type msg: core_interfaces.msg.Container
        """
        episode = container_msg_to_episode(msg)
        policy = episode.parent_policy
        if not policy or policy == "reset_world" or not episode.old_perception or not episode.perception:
            return
        if policy not in self.policies:
            self.add_policy(policy)
        episode.action = self.policy_action(policy, episode.old_perception)
        buffer = self.episodic_buffer
        buffer.add_episode(episode)
        if buffer.main_size >= self.min_samples:
            if not self.learner.configured or (self.retrain and buffer.new_sample_count_main >= self.train_sample):
                self.train()
        # With every episode, so that a node that starts to listen later has them
        self.confidence_evaluator.publish_values()


class EvaluatorWorldModel(Evaluator):
    """
    EvaluatorWorldModel class: Evaluates the world model based on its predictions on the test samples of the episodic buffer.

    The prediction error is the one returned by ``learner.evaluate``, i.e. the mean absolute error (MAE), and the confidence of the
    node is calculated from it. The error is published on ``world_model/<name>/prediction_error``
    (:class:`cognitive_node_interfaces.msg.SuccessRate`). The confidence starts at 0.0.
    """
    def __init__(self, node:WorldModelLearned, learner:ANNLearner,  buffer:EpisodicBuffer, **params) -> None:
        """
        Constructor of the EvaluatorWorldModel class.

        :param node: The World Model that uses this evaluator.
        :type node: WorldModelLearned
        :param learner: The learner to evaluate.
        :type learner: cognitive_nodes.deliberative_model.ANNLearner
        :param buffer: Episodic buffer to use.
        :type buffer: EpisodicBuffer
        :param params: Additional keyword parameters passed to :class:`cognitive_nodes.deliberative_model.Evaluator`.
        :type params: dict
        """        
        super().__init__(node, learner, buffer, **params)
        self.prediction_error = 0.0
        self.node.metacognitive_params["confidence"] = 0.0
        self.prediction_error_publisher = self.node.create_publisher(SuccessRate, f"world_model/{self.node.name}/prediction_error", 0)

    def evaluate(self):
        """
        Obtain the prediction error of the World Model according to the test samples in the episodic buffer.
        The error is the mean absolute error (MAE) returned by the learner, and it is used to update the confidence of the node.
        """        
        x_test, y_test = self.buffer.get_test_samples()
        self.prediction_error = self.learner.evaluate(x_test, y_test)
        self.calculate_metacognitive_parameters()
        self.node.get_logger().info(f"World Model Prediction Error: {self.prediction_error}")

    def publish_prediction_error(self):
        """
        Publishes the prediction error of the world model (as the ``success_rate`` field of a ``SuccessRate`` message).
        """
        prediction_error_msg = SuccessRate()
        prediction_error_msg.node_name = self.node.name
        prediction_error_msg.node_type = self.node.node_type
        prediction_error_msg.success_rate = self.prediction_error
        self.prediction_error_publisher.publish(prediction_error_msg)

    def calculate_metacognitive_parameters(self):
        """
        Calculate the confidence of the world model based on its prediction error: ``1 / (1 + prediction_error)``, stored in the metacognitive parameters of the node.
        """
        self.node.get_logger().info(f"Calculating confidence for World Model {self.node.name} with prediction error {self.prediction_error}")
        # The prediction error (MSE) is 0 or more: the lower it is, the higher the confidence, between 0 and 1
        self.node.metacognitive_params["confidence"] = 1.0 / (1.0 + self.prediction_error)



    


class EvaluatorWorldModelPolicies(EvaluatorWorldModel):
    """
    EvaluatorWorldModelPolicies class: the evaluator of :class:`WorldModelLearnedPolicies`. As
    :class:`EvaluatorWorldModel`, it measures the error of the predictions on the test episodes of the buffer (the mean
    absolute error, which sets the confidence of the node). It also measures, for each value of the perception:

    - **Its error**: the absolute error that ``error_quantile`` of the predictions of that value do not exceed. A
      difference smaller than this in a prediction cannot be told from an error of the model.
    - **Its predictability**: the fraction of its changes that the model explains, ``1 - error / change``, where both are
      summed over the test episodes (the error of the prediction, and the change of the value in the episode, which is
      the error of predicting that nothing changes). It is 1 if the changes are predicted exactly, 0 if predicting them
      is no better than predicting no change, and NaN for a value that never changes.

    They are published in ``world_model/<name>/prediction_error_values`` and ``world_model/<name>/predictability``
    (:class:`core_interfaces.msg.Container`: one row, with a column per value of the perception).
    """
    def __init__(self, node, learner, buffer, error_quantile=0.95, **params):
        """
        Constructor of the EvaluatorWorldModelPolicies class.

        :param node: The World Model that uses this evaluator.
        :type node: WorldModelLearnedPolicies
        :param learner: The learner to evaluate.
        :type learner: cognitive_nodes.deliberative_model.ANNLearner
        :param buffer: Episodic buffer to use.
        :type buffer: EpisodicBuffer
        :param error_quantile: Fraction of the predictions of a value whose error is within the error published for it, defaults to 0.95.
        :type error_quantile: float
        :param params: Additional keyword parameters passed to :class:`EvaluatorWorldModel`.
        :type params: dict
        """
        super().__init__(node, learner, buffer, **params)
        self.error_quantile = float(error_quantile)
        self.labels = []
        self.values_error = None
        self.predictability = None
        self.values_error_publisher = self.node.create_publisher(ContainerMsg, f"world_model/{self.node.name}/prediction_error_values", 1)
        self.predictability_publisher = self.node.create_publisher(ContainerMsg, f"world_model/{self.node.name}/predictability", 1)

    def evaluate(self):
        """
        Measures the error of the world model on the test samples of the episodic buffer: the mean absolute error, which
        updates the confidence of the node, and the error and the predictability of each value of the perception.
        """
        x_test, y_test = self.buffer.get_test_samples()
        if len(x_test) == 0 or not self.learner.configured:
            return
        old = self.node.old_values(x_test)
        error = np.abs(old + self.learner.call(x_test) - y_test)
        change = np.abs(y_test - old).sum(axis=0)
        self.labels = [label.split(":", 1)[1] for label in self.buffer.output_labels]
        self.prediction_error = float(error.mean())
        self.values_error = np.quantile(error, self.error_quantile, axis=0)
        self.predictability = np.where(change > 0, np.clip(1.0 - error.sum(axis=0) / np.maximum(change, 1e-12), 0.0, 1.0), np.nan)
        self.calculate_metacognitive_parameters()

    def publish_prediction_error(self):
        """
        Publishes the prediction error of the world model, and the error and the predictability of each value of the perception.
        """
        super().publish_prediction_error()
        self.publish_values()

    def publish_values(self):
        """
        Publishes the error and the predictability of each value of the perception, as last measured (nothing, if they
        have not been measured yet).
        """
        if self.values_error is None:
            return
        timestamp = self.node.get_clock().now().nanoseconds / 1e9
        for name, values, publisher in (("prediction_error_values", self.values_error, self.values_error_publisher), ("predictability", self.predictability, self.predictability_publisher)):
            container = Container(name, max_size=1, container_type=name, labels=self.labels)
            container.push(values[None, :], src_labels=self.labels, timestamps=timestamp)
            publisher.publish(container.to_msg())


class Sim2DWorldModel(WorldModel):
    """
    Sim2DWorldModel class: A fixed world model of a 2D simulator. Its learner (:class:`Sim2D`) uses the SimpleScenario simulator to predict the next perception.
    """    
    def __init__(self, name='world_model', wm_actuation_config=None, wm_perception_config=None, class_name='cognitive_nodes.world_model.WorldModel', **params):
        """
        Constructor of the Sim2DWorldModel class.

        :param name: The name of the World Model instance.
        :type name: str
        :param wm_actuation_config: Dictionary with the parameters of the actuation.
        :type wm_actuation_config: dict
        :param wm_perception_config: Dictionary with the parameters of the perception.
        :type wm_perception_config: dict
        :param class_name: Name of the base WorldModel class, defaults to 'cognitive_nodes.world_model.WorldModel'.
        :type class_name: str
        :param params: Additional parameters passed to :class:`WorldModel`.
        :type params: dict
        """        
        super().__init__(name, class_name, **params)
        self.learner=Sim2D(self, wm_actuation_config, wm_perception_config, self.get_logger())

    
class Sim2D(Learner):
    """
    Sim2D class: A class that mimics a model that learned the dynamics of a 2D simulator.
    Actually it uses the same simulator as the environment to predict the next perception.
    It uses perceptions and actions in dictionary format (``{sensor: [{attribute: value}]}``).
    """    
    def __init__(self, node, actuation_config, perception_config, logger:RcutilsLogger, **params):
        """
        Constructor of the Sim2D class.

        :param node: The node that uses this learner.
        :type node: Sim2DWorldModel
        :param actuation_config: Dictionary with the parameters of the actuation.
        :type actuation_config: dict
        :param perception_config: Dictionary with the parameters of the perception.
        :type perception_config: dict
        :param logger: Logger object from the parent node.
        :type logger: RcutilsLogger
        :param params: Additional keyword parameters passed to :class:`cognitive_nodes.deliberative_model.Learner`.
        :type params: dict
        """        
        super().__init__(node, None, **params)
        self.model=SimpleScenario(visualize=False)
        self.changed_grippers = False
        self.actuation_config=actuation_config
        self.perception_config=perception_config
        self.logger=logger

    

    def call(self, perception, action) -> Perception:  
        """
        Predicts the next perception according to a perception and an action.
        Unlike the :meth:`cognitive_nodes.deliberative_model.Learner.call` of the base class, it takes two arguments.

        :param perception: The start perception, normalized, as a dictionary ``{sensor: [{attribute: value}]}``.
        :type perception: dict
        :param action: The action performed, normalized, as a dictionary of the same form.
        :type action: dict
        :return: The predicted perception, normalized, in the same dictionary format.
        :rtype: dict
        """        
        """"""
        self.logger.debug(f"DEBUG SIM2D: Perception: {perception} --- Action: {action}")
        perc_dict=self.denormalize(perception, self.perception_config)
        act_dict=self.denormalize(action, self.actuation_config)
        
        self.logger.debug(f"DEBUG: Perception {perc_dict}")
        self.logger.debug(f"DEBUG: Action: {act_dict}")

        angle_l = act_dict["left_arm"][0]["angle"]
        angle_r = act_dict["right_arm"][0]["angle"]
        vel_l = act_dict["left_arm"][0]["dist"]
        vel_r = act_dict["right_arm"][0]["dist"]        
        gripper_l=perc_dict["ball_in_left_hand"][0]["data"]
        gripper_r=perc_dict["ball_in_right_hand"][0]["data"]
        #Set simulator to initial state:
        self.model.baxter_left.set_pos(perc_dict["left_arm"][0]["x"],perc_dict["left_arm"][0]["y"])
        self.model.baxter_left.set_angle(perc_dict["left_arm"][0]["angle"])
        self.model.baxter_left.set_gripper(gripper_l)
        self.model.baxter_right.set_pos(perc_dict["right_arm"][0]["x"],perc_dict["right_arm"][0]["y"])
        self.model.baxter_right.set_angle(perc_dict["right_arm"][0]["angle"])
        self.model.baxter_right.set_gripper(gripper_r)
        self.model.box1.set_pos(perc_dict["box"][0]["x"], perc_dict["box"][0]["y"])
        self.model.objects[0].set_pos(perc_dict["ball"][0]["x"], perc_dict["ball"][0]["y"])
        self.model.world_rules()

        #Apply action
        self.model.apply_action(angle_l, angle_r, vel_l, vel_r, gripper_l, gripper_r)

        #GRASP OBJECT IF GRIPPER IS CLOSE
        grippers_close = self.model.filter_entities(self.model.get_close_entities(self.model.robots[0], threshold=250), EntityType.ROBOT)
        self.logger.debug(f"DEBUG - {[ent.name for ent in grippers_close]}")
        # released = False
        if grippers_close and not self.changed_grippers and (self.model.robots[0].catched_object or self.model.robots[1].catched_object): #If grippers are close, change hands
            self.logger.debug(f"DEBUG - Checking if changing grippers is possible")
            #Ball in left gripper
            if self.model.robots[0].catched_object and not self.model.robots[1].catched_object:
                gripper_l=False
                self.model.apply_action(gripper_left=gripper_l, gripper_right=gripper_r)
                self.model.objects[0].set_pos(*self.model.robots[1].get_pos()) #Move the ball to the right gripper
                gripper_r=True
                self.model.apply_action(gripper_left=gripper_l, gripper_right=gripper_r)
                self.changed_grippers=True
                self.logger.debug(f"DEBUG - Change from left to right gripper")

            #Ball in right gripper
            if self.model.robots[1].catched_object and not self.model.robots[0].catched_object:
                gripper_r=False
                self.model.apply_action(gripper_left=gripper_l, gripper_right=gripper_r)
                self.model.objects[0].set_pos(*self.model.robots[0].get_pos()) #Move the ball to the left gripper
                gripper_l=True
                self.model.apply_action(gripper_left=gripper_l, gripper_right=gripper_r)
                self.changed_grippers=True
                self.logger.debug(f"DEBUG - Change from right to left gripper")
            
        if not grippers_close: #Check if objects are close to the grippers
            self.logger.debug(f"DEBUG - Checking if objects are close to gripper")
            self.changed_grippers=False
            close_l_obj = self.model.filter_entities(self.model.get_close_entities(self.model.robots[0], threshold=50), EntityType.BALL)
            close_r_obj = self.model.filter_entities(self.model.get_close_entities(self.model.robots[1], threshold=50), EntityType.BALL)
            if close_l_obj:
                self.logger.debug(f"DEBUG - Objects {[obj.name for obj in close_l_obj]} detected close to left gripper")
                gripper_l = True
            if close_r_obj:
                self.logger.debug(f"DEBUG - Objects {[obj.name for obj in close_r_obj]} detected close to right gripper")
                gripper_r = True
        
            #RELEASE OBJECT IF OVER BOX
            left_over_box = self.model.filter_entities(self.model.get_close_entities(self.model.robots[0], threshold=50), EntityType.BOX)
            right_over_box = self.model.filter_entities(self.model.get_close_entities(self.model.robots[1], threshold=50), EntityType.BOX)
            if left_over_box:
                self.logger.info(f"DEBUG - Boxes {[box.name for box in left_over_box]} detected close to left gripper")
                # released = True
                gripper_l = False
            if right_over_box:
                self.logger.info(f"DEBUG - Boxes {[box.name for box in right_over_box]} detected close to right gripper")
                # released = True
                gripper_r = False
            
            self.model.apply_action(gripper_left=gripper_l, gripper_right=gripper_r)


        #Read predicted perceptions
        left_arm=self.model.baxter_left.get_pos()
        left_angle=self.model.baxter_left.get_angle()
        right_arm=self.model.baxter_right.get_pos()
        right_angle=self.model.baxter_right.get_angle()
        ball=self.model.objects[0].get_pos()
        box=self.model.box1.get_pos()
        left_gripper= bool(self.model.baxter_left.catched_object)
        right_gripper= bool(self.model.baxter_right.catched_object)

        perc_dict["left_arm"][0]["x"] = float(left_arm[0])
        perc_dict["left_arm"][0]["y"] = float(left_arm[1])
        perc_dict["left_arm"][0]["angle"] = float(left_angle)
        perc_dict["ball_in_left_hand"][0]["data"] = left_gripper

        perc_dict["right_arm"][0]["x"] = float(right_arm[0])
        perc_dict["right_arm"][0]["y"] = float(right_arm[1])
        perc_dict["right_arm"][0]["angle"] = float(right_angle)
        perc_dict["ball_in_right_hand"][0]["data"] = right_gripper

        perc_dict["box"][0]["x"] = float(box[0])
        perc_dict["box"][0]["y"] = float(box[1])

        perc_dict["ball"][0]["x"] = float(ball[0])
        perc_dict["ball"][0]["y"] = float(ball[1])

        # if released:
        #     self.logger.info(f"DEBUG - PERCEPTION DICT: {perc_dict}")
        #     self.logger.info(f"DEBUG - PERCEPTION DICT: {self.normalize(perc_dict, self.perception_config)}")

        return self.normalize(perc_dict, self.perception_config)

    def denormalize(self, input_dict, config):
        """
        Denormalize the input dictionary according to the configuration

        :param input_dict: Perception or actuation dictionary.
        :type input_dict: dict
        :param config: Configuration of the perception or actuation bounds.
        :type config: dict
        :return: Denormalized dictionary.
        :rtype: dict
        """        
        out=deepcopy(input_dict)
        for dim in input_dict:
            for param in input_dict[dim][0]:
                config_item = config[dim].get(param, {"type": None})
                if config_item["type"]=="float":
                    bounds=config[dim][param]["bounds"]
                    value=out[dim][0][param]
                    out[dim][0][param]=bounds[0]+(value*(bounds[1]-bounds[0]))
                if config_item["type"] is None:
                    if param == "angle_cos":
                        continue
                    if param == "angle_sin":
                        bounds=config[dim]["angle"]["bounds"]
                        angle_sin = out[dim][0]["angle_sin"]*2 - 1.0  # Denormalize from [0, 1] to [-1, 1]
                        angle_cos = out[dim][0]["angle_cos"]*2 - 1.0  # Denormalize from [0, 1] to [-1, 1]
                        angle_rad = np.arctan2(angle_sin, angle_cos)
                        if bounds == [-180, 180]:
                            angle_deg = angle_rad * (180.0 / np.pi)
                            out[dim][0]["angle"] = angle_deg
                        else:
                            out[dim][0]["angle"] = angle_rad
        return out

    def normalize(self, input_dict, config):
        """
        Normalize the input dictionary according to the configuration.

        :param input_dict: Perception or actuation dictionary.
        :type input_dict: dict
        :param config: Configuration of the perception or actuation bounds.
        :type config: dict
        :return: Normalized dictionary.
        :rtype: dict
        """        
        out=deepcopy(input_dict)
        for dim in input_dict:
            for param in input_dict[dim][0]:
                config_item = config[dim].get(param, {"type": None})
                if config_item["type"]=="float":
                    bounds=config_item["bounds"]
                    value=out[dim][0][param]
                    out[dim][0][param] = (value - bounds[0]) / (bounds[1] - bounds[0])
                if config_item["type"] == "angle":
                    # Check if angle is in degrees (common ranges: 0-360, -180 to 180)
                    angle_range = config[dim]["angle"]["bounds"][1] - config[dim]["angle"]["bounds"][0]
                    if angle_range > 2 * np.pi:  # Likely in degrees
                        angle_rad = out[dim][0]["angle"] * np.pi / 180.0
                    else:  # Already in radians
                        angle_rad = out[dim][0]["angle"]

                    angle_cos_raw = np.cos(angle_rad)
                    angle_sin_raw = np.sin(angle_rad)
                    # normalize from [-1, 1] to [0, 1] and clip to avoid tiny numerical drift
                    angle_cos = min(max((angle_cos_raw + 1.0) / 2.0, 0.0), 1.0)
                    angle_sin = min(max((angle_sin_raw + 1.0) / 2.0, 0.0), 1.0)
                    out[dim][0].pop("angle")  # Remove the original angle
                    out[dim][0]["angle_cos"] = angle_cos
                    out[dim][0]["angle_sin"] = angle_sin
        return out
    

def main(args=None):
    rclpy.init(args=args)

    world_model = WorldModel()

    rclpy.spin(world_model)

    world_model.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()