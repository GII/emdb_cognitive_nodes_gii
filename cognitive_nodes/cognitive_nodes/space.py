from __future__ import annotations

from math import isclose
import os
import numpy as np
import threading
import copy
from collections import OrderedDict
from numpy.lib.recfunctions import structured_to_unstructured, require_fields
import pandas as pd
from sklearn import svm
from rclpy.node import Node
from rclpy.logging import get_logger

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from core.utils import resolve_seed
from core.container import Container
from cognitive_nodes.random_utils import set_global_seeds

from core_interfaces.msg import Container as ContainerMsg

class Space(object):
    """A n-dimensional state space.

    Base class of the spaces used by the cognitive nodes. It stores the identifier, an optional parent space, a logger
    and a random number generator. Subclasses implement the ``configured`` property.
    """

    def __init__(self, ident=None, random_seed=0, logger=None, **kwargs):
        """Init attributes when a new object is created.

        :param ident: The name of the space.
        :type ident: str
        :param random_seed: Seed for the space's random number generator. Set it
            to make stochastic space operations reproducible. Defaults to 0; 0 and ``None`` both mean that a seed is derived
            from the current time (see :func:`core.utils.resolve_seed`). The resolved seed is stored in ``self.random_seed``.
        :type random_seed: int or None
        :param logger: Logger to use. If None, one named ``space_<ident>`` is obtained with ``rclpy.logging.get_logger``.
        :type logger: rclpy.impl.rcutils_logger.RcutilsLogger or None
        :param kwargs: Additional keyword arguments, ignored.
        :type kwargs: dict
        """
        self.ident = ident
        self.parent_space = None
        # random_seed 0/None -> fresh time-based seed (genuinely random run).
        self.random_seed = resolve_seed(random_seed)
        if logger is not None:
            self.logger = logger
        else:
            self.logger = get_logger("space_" + str(ident))
        self.logger.info(f"CREATING SPACE: {ident}")
        self.rng = np.random.default_rng(self.random_seed)

    @property
    def configured(self):
        """Flag to indicate if the space has been configured and is ready for use.

        :raises NotImplementedError: The method has to be implemented in a child class. This is a placeholder to ensure that subclasses provide their own implementation of the 'configured' property.
        """
        raise NotImplementedError("Subclasses must implement the 'configured' property.")


class PointBasedSpace(Space):
    """A state space based on points.

    The points are stored in a :class:`core.container.Container` named ``<ident>_data`` (type ``"space"``) with one row per
    point. Its columns are the features of the perceptions the space was built from, followed by a last column
    ``confidence``. A point with a positive confidence is a point of the space; a point with a confidence of 0 or less
    is an antipoint (the code uses -1.0 for them). When the container is full, new points overwrite the oldest ones.

    The container is created when the first point is added (see :meth:`add_point`), so ``members`` and ``memberships`` are
    empty until then. Subclasses implement :meth:`get_probability`, which gives the activation of the perceptions.
    If the space has a ``parent_space``, the subclasses in this module combine the activations by taking the minimum
    of both, and :meth:`add_point` also adds the points to the parent.
    """

    def __init__(
        self,
        size=30000,
        active_feature_labels=None,
        feature_model_cache_size=4,
        **kwargs,
    ):
        """
        Init attributes when a new object is created.

        :param size: Maximum number of points that the space can contain, defaults to 30000.
        :type size: int
        :param kwargs: Arguments for :class:`Space` (``ident``, ``random_seed``, ``logger``).
        :type kwargs: dict
        """
        self._data = None
        self.real_size = size
        self._active_feature_labels = (
            list(active_feature_labels) if active_feature_labels is not None else None
        )
        self.feature_model_cache_size = max(0, int(feature_model_cache_size))
        self._feature_model_cache = OrderedDict()
        super().__init__(**kwargs)

    @property
    def size(self):
        """
        Get the size of the space.

        :return: The size of the space.
        :rtype: int
        """
        return self._data.size if self._data is not None else 0

    @property
    def members(self):
        """
        Get the members of the space.

        The values are read with ``Container.read_numpy`` in sample order and
        restricted to the active feature labels. The stored Container retains
        every feature.

        :return: The points and antipoints, with one row per point and one column per feature of the space. An empty 1D array if the space has no data yet.
        :rtype: numpy.ndarray
        """
        if self._data is not None:
            values, _ = self._data.read_numpy()
            indexes = [
                self.data_feature_labels.index(label)
                for label in self.feature_labels
            ]
            return values[:, indexes]
        else:
            return np.array([])

    @property
    def feature_labels(self):
        """
        Get the active feature labels of the space.

        :return: The active feature labels, without the target column.
        :rtype: list[str]
        """
        if self._data is not None:
            if self._active_feature_labels is None:
                return self.data_feature_labels
            return list(self._active_feature_labels)
        else:
            return list(self._active_feature_labels or [])

    @property
    def data_feature_labels(self):
        """Return all feature labels stored in the space, including inactive features."""
        if self._data is not None:
            return [
                label for label in self._data.feature_labels
                if label != "confidence"
            ]
        return list(getattr(self, "input_labels", []))

    @property
    def data_container(self):
        """Return the full-feature Container, or None before learning."""
        return self._data
    
    @property
    def memberships(self):
        """
        Get the memberships of the space.

        These are the values of the ``confidence`` column, in the same order as the rows of ``members``.

        :return: The confidences of the points, as an array of one column (shape (n, 1)). An empty 1D array if the space has no data yet.
        :rtype: numpy.ndarray
        """
        if self._data is not None:
            # A new array of one column, as before (see members)
            values, _ = self._data.read_numpy()
            return values[:, [self._data.feature_labels.index("confidence")]]
        else:
            return np.array([])

    @classmethod
    def populate_space(cls, data_container: Container, **kwargs) -> PointBasedSpace:
        """
        Populates the space from the data container. 

        NOTE: This method is intended to be used when loading a space from a saved state, where the data container already contains the necessary information to populate the space. (e.g. it has the confidences stored as a column, so we don't need to pass them separately as in add_point)

        :param data_container: Container with the points of the space (features plus the confidence column). Its name is set to end with "_data" if it does not.
        :type data_container: core.container.Container
        :param kwargs: Additional keyword arguments for the constructor of the space.
        :type kwargs: dict
        :return: The space populated with the data of the container.
        :rtype: PointBasedSpace
        """
        data_name = data_container.name
        if data_name.endswith("_data"):
            ident = data_name[:-5]  # Remove the "_data" suffix to get the space identifier
        else:
            ident = data_name
            data_container.name = ident + "_data"  # Ensure the container name follows the expected format
        size = len(data_container)
        space = cls(ident=ident, size=size, **kwargs)
        space._data = data_container
        return space

    def initialize_data_structure(self, point: Container, size): 
        """
        Initialize the data container of the space based on the given point and size.

        Creates the empty Container ``<ident>_data`` (type ``"space"``) with the features of the point plus ``confidence``,
        and stores the features in ``input_labels``.

        :param point: A perception that will provide the structure for the space.
        :type point: Container
        :param size: The maximum number of points of the container.
        :type size: int
        """
        labels = point.feature_labels + ["confidence"]
        self.input_labels = list(point.feature_labels)
        if self._active_feature_labels is not None:
            unknown = set(self._active_feature_labels).difference(self.input_labels)
            if unknown:
                raise ValueError(
                    f"Active features are not present in the space data: {sorted(unknown)}"
                )
        else:
            self._active_feature_labels = list(self.input_labels)
        self._data = Container(name=self.ident + "_data", max_size=size, container_type="space", labels=labels)

    def set_feature_labels(self, feature_labels, validation_split=0.2):
        """
        Set the active feature projection without changing the stored samples.

        :param feature_labels: Active feature labels. Their order follows the original Container.
        :type feature_labels: list[str]
        :param validation_split: Validation fraction used when a model-based space is refitted.
        :type validation_split: float
        :raises ValueError: If the list is empty, contains duplicates or unknown labels.
        """
        requested = list(feature_labels)
        if not requested:
            raise ValueError("At least one active feature is required")
        if len(set(requested)) != len(requested):
            raise ValueError("Active feature labels must be unique")

        available = self.data_feature_labels
        unknown = set(requested).difference(available)
        if unknown:
            raise ValueError(
                f"Active features are not present in the space data: {sorted(unknown)}"
            )

        requested_set = set(requested)
        ordered = [label for label in available if label in requested_set]
        old_labels = self.feature_labels
        if ordered == old_labels:
            return

        self._active_feature_labels = ordered
        self._on_feature_labels_changed(old_labels, validation_split)

    def _on_feature_labels_changed(self, old_labels, validation_split):
        """Refit a model after its input feature projection changes."""

    def learnable(self):
        """
        Only antipoints are considered learnables.

        The space is learnable if at least one of its stored points has a confidence of -1.0.

        :return: True if the space contains an antipoint with confidence -1.0, False otherwise.
        :rtype: bool
        """
        for i in self.memberships[0 : self.size]:
            if np.isclose(i, -1.0):
                return True
        return False
    
    def reload_members(self, members, memberships, timestamps):
        """Reload the members and memberships of the space with new values.

        The container is cleared and the given points are pushed in order.

        :param members: Features of the points, one row per point.
        :type members: numpy.ndarray
        :param memberships: Confidence of each point.
        :type memberships: numpy.ndarray
        :param timestamps: Timestamp of each point.
        :type timestamps: numpy.ndarray
        """
        self._data.clear()
        data = np.concatenate([members, memberships.reshape(-1, 1)], axis=1)
        labels = self._data.feature_labels
        self._data.push(data, labels, timestamps=timestamps)

    def reload_data_rows(self, indexes):
        """Keep selected sample rows while retaining every stored feature."""
        values, timestamps = self._data.read_numpy()
        selected_values = values[indexes].copy()
        selected_timestamps = timestamps[indexes].copy()
        self._data.clear()
        if selected_values.size:
            self._data.push(
                selected_values,
                src_labels=self._data.feature_labels,
                timestamps=selected_timestamps,
            )

    def data_from_perception(self, perception: Container):
        """
        Select the features of the space from the given perception.

        The columns are taken by label, in the order of the features of the space (read with ``Container.read_numpy``).

        :param perception: The given perception to select the features from.
        :type perception: Container
        :return: Array with one row per perception row and one column per feature of the space.
        :rtype: numpy.ndarray
        :raises KeyError: If the perception lacks any feature of the space.
        """
        # Select the active features in their stored order.
        perception_labels = perception.feature_labels
        try:
            columns = [perception_labels.index(label) for label in self.feature_labels]
        except ValueError as error:
            raise KeyError(f"The perception does not have every feature of the space: {error}") from error
        values, _ = perception.read_numpy()
        return values[:, columns]

    def to_msg(self):
        """
        Convert the space to a message format.
        
        :return: The message format of the space.
        :rtype: ContainerMsg
        """
        if self._data is not None:
            return self._data.to_msg()
        else:
            self.logger.warning(f"Trying to convert space {self.ident} to message, but it has no data.")
            msg = ContainerMsg()
            msg.name = self.ident + "_data" 
            return msg

    @staticmethod
    def get_closest_point_and_antipoint_info(members, memberships, foreigner):
        """
        Obtain info about the closest point and antipoint for a given foreigner.

        Euclidean distances are used. A member is a point if its membership is greater than 0 and an antipoint otherwise.

        :param members: Set of the points and antipoints, one per row.
        :type members: np.ndarray
        :param memberships: The confidence of the points contained in members, one value per row of members.
        :type memberships: numpy.ndarray
        :param foreigner: The given foreigner point in order to obtain the info.
        :type foreigner: numpy.ndarray
        :return: Tuple (closest point position, closest point distance, closest antipoint position, closest antipoint distance).
            The positions are indexes of the rows of members. If there is no point (or no antipoint), its position is None and its distance
            is the largest float (``numpy.finfo(float).max``).
        :rtype: tuple[int | None, float, int | None, float]
        """
        distances = np.linalg.norm(members - foreigner, axis=1)
        closest_point_pos = None
        closest_point_dist = np.finfo(float).max
        closest_antipoint_pos = None
        closest_antipoint_dist = np.finfo(float).max
        for pos, _ in enumerate(members):
            if memberships[pos] > 0.0:
                if distances[pos] < closest_point_dist:
                    closest_point_pos = pos
                    closest_point_dist = distances[pos]
            else:
                if distances[pos] < closest_antipoint_dist:
                    closest_antipoint_pos = pos
                    closest_antipoint_dist = distances[pos]
        return closest_point_pos, closest_point_dist, closest_antipoint_pos, closest_antipoint_dist

    def specialize(self, space=None):
        """
        Return a new, more specific space whose parent is this one.

        The new space is of the same class, created with the default arguments of its constructor, and its ``parent_space`` is
        this space. Points added to the new space are also added to the parent (see :meth:`add_point`), and its activations
        are limited by the parent's. If ``space`` is given, the code calls ``new_space.add_point(space, 1.0)``, that is, it passes
        it as the perceptions and 1.0 as the confidence.

        :param space: Perception passed to ``add_point`` of the new space, defaults to None (nothing is added).
        :type space: core.container.Container
        :return: The new space.
        :rtype: PointBasedSpace
        """
        new_space = type(self)()
        new_space.parent_space = self
        if space:
            new_space.add_point(space, 1.0)
        return new_space

    def add_point(self, perceptions: Container, confidences: np.ndarray):
        """
        Add new points to the space.

        Rule for antipoints: a row is added if its confidence is greater than 0.0 (a point), or if the space already gives it a
        probability greater than 0.0 (``get_probability``). An antipoint (confidence 0 or less) for which the space does not activate
        is therefore discarded. The probabilities are those of the space before adding anything, so when the space is still empty
        its subclasses return 0 and only points are added.

        If at least one row is added: the whole ``perceptions`` and ``confidences`` are first passed to ``add_point`` of the
        parent space, if there is one; the data container is created if the space is empty (with ``real_size`` as the maximum
        size); and the selected rows are pushed with their timestamps and the confidence as the last column.

        :param perceptions: A given perception to add, with one row per point.
        :type perceptions: core.container.Container
        :param confidences: The confidences of the added points that specify if they are points or
            antipoints, one per row of perceptions.
        :type confidences: numpy.ndarray
        :return: The result of ``Container.push`` for the added rows (the slot of a single row, or an array of slots), or -1 if no row was added.
        :rtype: int | numpy.ndarray
        """
        added_point_pos = -1
        # Currently, we don't add the point if it is an anti-point and the space does not activate for it.
        probabilities = self.get_probability(perceptions)
        ## Create an index list for the points that either have a confidence greater than 0.0 or a probability greater than 0.0
        indexes = (confidences > 0.0) | (probabilities > 0.0)
        data_array = perceptions.read(ordered=True)
        data = data_array.values[indexes]
        timestamps = data_array.coords["timestamp"].values[indexes]
        # Add the confidence as a new column to the data array, so it can be stored in the structured array of the space
        points = np.concatenate([data, confidences[indexes].reshape(-1, 1)], axis=1)
        labels = perceptions.feature_labels + ["confidence"]

        if points.shape[0] > 0:
            if self.parent_space:
                self.parent_space.add_point(perceptions, confidences)
            # Check if we need to initialize the container for storing points
            if self.size == 0:
                self.initialize_data_structure(perceptions, self.real_size)
            # Add the new points to the container
            added_point_pos = self._data.push(points, labels, timestamps=timestamps)
        return added_point_pos

    def get_probability(self, perceptions):
        """
        Calculate the new activation value.

        Implemented by the subclasses, which return one value per row of the perceptions.

        :param perceptions: The given perceptions to calculate the activation.
        :type perceptions: core.container.Container
        :raises NotImplementedError: The method has to be implemented in a child class.
        """
        raise NotImplementedError

    def contains(self, space_data: Container, threshold=0.9):
        """
        Check if other space is contained inside this one.
        That happens if this space has a given value of probability for every point belonging to the other space.

        Only the points of the other space (confidence greater than 0) are checked, using ``get_probability`` of this space.
        The points that are below the threshold are written to the log.

        :param space_data: Data container of the other space, with a ``confidence`` column.
        :type space_data: core.container.Container
        :param threshold: Minimum probability that every point must have, defaults to 0.9.
        :type threshold: float
        :return: True if every point of the other space has a probability of at least the threshold, or if the other space only has antipoints (nothing to check). False if the other space is empty or some point is below the threshold.
        :rtype: bool
        """
        data_name = space_data.name[:-5] if space_data.name.endswith("_data") else space_data.name
        self.logger.info(f"Checking if space {space_data.name} is contained with threshold {threshold}")

        if space_data.size <= 0:
            self.logger.info(f"Space {data_name} is empty.")
            return False

        data_array = space_data.read(ordered=True)
        point_confidences = data_array.sel(features=["confidence"]).values.reshape(-1)
        positive_idx = np.flatnonzero(point_confidences > 0.0)

        if positive_idx.size == 0:
            self.logger.info(f"Space {data_name} contains only antipoints; skipping containment checks.")
            return True

        positive_data = Container.from_dataarray(
            data_array.isel(sample=positive_idx),
            container_type=space_data.container_type,
            name=space_data.name,
        )

        probabilities = self.get_probability(positive_data)

        if np.all(probabilities >= threshold):
            self.logger.info(
                f"Space {data_name} is contained with mean probability {np.mean(probabilities)}"
            )
            return True

        self.logger.info(f"Space {data_name} has points that are not contained.")
        for pos, prob in zip(positive_idx, probabilities):
            if prob < threshold:
                self.logger.info(
                    f"Point at position {pos} with confidence {point_confidences[pos]} "
                    f"and probability {prob} is not contained."
                )
        return False

    def same_sensors(self, space):
        """
        Check if other space has exactly the same sensors that this one.

        :param space: The space to check.
        :type space: cognitive_nodes.Space
        :return: Indicates whether the space has the same sensors or not.
        :rtype: bool
        """
        answer = False
        if self.size and space.size:
            self_labels = set(self._data.feature_labels)
            compared_labels = set(space._data.feature_labels)
            if self_labels == compared_labels:
                answer = True
        return answer

    def prune(self, space):
        """
        Prune sensors that are present only in this space or in the space given for comparison.

        The data container of this space is replaced by one with only the features that both spaces have.

        :param space: The given space.
        :type space: cognitive_nodes.Space
        """
        common_sensors = [
            name for name in self._data.feature_labels if name in space._data.feature_labels
        ]
        data_array = self._data.read(ordered=True)
        data = data_array.sel(features=common_sensors).values
        timestamps = data_array.coords["timestamps"].values
        self._data = Container(name=self.ident + "_data", max_size=self.real_size, container_type="space", labels=common_sensors)
        self._data.push(data, common_sensors, timestamps=timestamps)

class RulesBasedSpace(PointBasedSpace):
    """
    Parent class for rule-based spaces. This class is intended to be subclassed by specific rule-based space implementations.
    """
    @property
    def configured(self):
        """
        Check if the space has been configured and is ready for use.

        :return: True if the space is configured, False otherwise.
        :rtype: bool
        """
        return self._data is not None and self._data.size > 0

class ExactClosestPointBasedSpace(RulesBasedSpace):
    """
    Space whose activation is 1 for the points it already contains and -1 for the rest.

    The activation of each row of a perception is calculated as follows:

    - Find the closest stored member (Euclidean distance).
    - If it has a positive membership and the distance is practically zero (``numpy.isclose`` with ``atol=1e-6``), the activation is 1.0. Otherwise it is -1.0.
    - If the space has no points yet, the activation is 0.0.
    - If there is a parent space, the result is the elementwise minimum of both activations.
    """
    
    def get_probability(self, perceptions):
        """
        Calculate the new activation value for multiple perception rows.

        :param perceptions: The given perceptions to calculate the activation.
        :type perceptions: core.container.Container
        :return: The activation values, one per perception row.
        :rtype: np.ndarray
        """
        # Obtain the datapoint from the given perception (selects the appropriate features)
        if self._data is not None:
            points = self.data_from_perception(perceptions)
        else:
            return np.zeros(perceptions.size, dtype=float)
        # Obtain the members and memberships of the space
        members = self.members
        memberships = self.memberships.reshape(-1)  # One value per member (self.memberships has one column)
        # Calculate the activation value
        n_rows = points.shape[0]
        # No stored points yet -> no activation
        if members.size == 0 or memberships.size == 0:
            activation = np.zeros(n_rows, dtype=float)
        else:
            # Compute pairwise distances: shape (n_rows, n_members)
            distances = np.linalg.norm(members[None, :, :] - points[:, None, :], axis=2)

            pos_closest = np.argmin(distances, axis=1)  # one closest member per row
            closest_dist = distances[np.arange(n_rows), pos_closest]
            closest_membership = memberships[pos_closest]
            matches = np.isclose(closest_dist, 0.0, atol=1e-6)  # Check if the distance is close to zero

            activation = np.where(
                (closest_membership > 0.0) & (matches),
                1.0,
                -1.0,
            )
        if self.parent_space:
            parent_act = self.parent_space.get_probability(perceptions)
            activation = np.minimum(activation, parent_act)
        return activation.reshape(-1)

class ClosestPointBasedSpace(RulesBasedSpace):
    """
    Space whose activation depends on the closest stored member.

    The activation of each row of a perception is calculated as follows:

    - Find the closest stored member (Euclidean distance).
    - If it has a positive membership, the activation is that membership divided by (distance + 1). Otherwise it is -1.0.
    - If the space has no points yet, the activation is 0.0.
    - If there is a parent space, the result is the elementwise minimum of both activations.
    """
    def get_probability(self, perceptions):
        """
        Calculate the new activation value for multiple perception rows.

        :param perceptions: The given perceptions to calculate the activation.
        :type perceptions: core.container.Container
        :return: The activation values, one per perception row.
        :rtype: np.ndarray
        """
        # Obtain the datapoint from the given perception (selects the appropriate features)
        if self._data is not None:
            points = self.data_from_perception(perceptions)
        else:
            return np.zeros(perceptions.size, dtype=float)
        # Obtain the members and memberships of the space
        members = self.members
        memberships = self.memberships.reshape(-1)  # One value per member (self.memberships has one column)
        # Calculate the activation value
        n_rows = points.shape[0]
        # No stored points yet -> no activation
        if members.size == 0 or memberships.size == 0:
            activation = np.zeros(n_rows, dtype=float)
        else:
            # members: shape (None, n_members, n_features)
            # points: shape (n_rows, None, n_features)
            # distances: shape (n_rows, n_members)
            distances = np.linalg.norm(members[None, :, :] - points[:, None, :], axis=2)

            pos_closest = np.argmin(distances, axis=1)  # one closest member per row
            closest_dist = distances[np.arange(n_rows), pos_closest]
            closest_membership = memberships[pos_closest]

            activation = np.where(
                closest_membership > 0.0,
                closest_membership / (closest_dist + 1.0),
                -1.0,
            )
        if self.parent_space:
            parent_act = self.parent_space.get_probability(perceptions)
            activation = np.minimum(activation, parent_act)
        return activation.reshape(-1)

class CentroidPointBasedSpace(RulesBasedSpace):
    """
    Space whose activation depends on the closest member and on the centroid of the points.

    The activation of each row of a perception is calculated as follows:

    - Find the closest stored member (Euclidean distance).
    - If it has a positive membership, the activation is that membership divided by (distance + 1).
    - Otherwise (the closest member is an antipoint), the centroid of the members with a positive membership is computed. If the new point is closer to the centroid than the antipoint is (with a margin of 1e-6), the activation is calculated as above but with the closest member of positive membership. If not, it is -1.0.
    - If the space has no points yet, the activation is 0.0.
    - If there is a parent space, the result is the elementwise minimum of both activations.
    """

    def get_probability(self, perceptions):
        """
        Calculate the new activation value for multiple perception rows.

        :param perceptions: The given perceptions to calculate the activation.
        :type perceptions: core.container.Container
        :return: The activation values, one per perception row.
        :rtype: np.ndarray
        """
        # Obtain the datapoint from the given perception (selects the appropriate features)
        if self._data is not None:
            points = self.data_from_perception(perceptions)
        else:
            return np.zeros(perceptions.size, dtype=float)
        # Obtain the members and memberships of the space
        members = self.members
        memberships = self.memberships.reshape(-1)  # One value per member (self.memberships has one column)
        # Calculate the activation value
        n_rows = points.shape[0]
        # No stored points yet -> no activation
        if members.size == 0 or memberships.size == 0:
            activation = np.zeros(n_rows, dtype=float)
        else:
            # Compute pairwise distances: shape (n_rows, n_members)
            distances = np.linalg.norm(members[None, :, :] - points[:, None, :], axis=2)
            
            pos_closest = np.argmin(distances, axis=1)
            closest_dist = distances[np.arange(n_rows), pos_closest]
            closest_membership = memberships[pos_closest]
            
            # Vectorized case 1: closest member is positive
            activation = np.where(
                closest_membership > 0.0,
                closest_membership / (closest_dist + 1.0),
                -1.0,
            )
            
            # Handle case 2: closest member is negative (antipoint)
            neg_mask = closest_membership <= 0.0
            
            if np.any(neg_mask) and np.any(memberships > 0.0):
                # Centroid of points with positive membership
                positive_indexes = (memberships > 0.0).reshape(-1)
                centroid = np.mean(members[positive_indexes], axis=0)
                
                # Distance from each point to centroid
                dist_points_centroid = np.linalg.norm(points - centroid[None, :], axis=1)
                
                # Distance from each closest antipoint to centroid
                dist_antipoints_centroid = np.linalg.norm(members[pos_closest] - centroid[None, :], axis=1)
                
                # Points closer to centroid than antipoint
                closer_mask = (dist_points_centroid + 0.000001) < dist_antipoints_centroid
                update_mask = neg_mask & closer_mask
                
                if np.any(update_mask):
                    pos_members = members[positive_indexes]
                    pos_memberships = memberships[positive_indexes]
                    
                    for row_idx in np.where(update_mask)[0]:
                        dists = np.linalg.norm(pos_members - points[row_idx], axis=1)
                        closest_pos_idx = np.argmin(dists)
                        activation[row_idx] = pos_memberships[closest_pos_idx] / (dists[closest_pos_idx] + 1.0)
        
        if self.parent_space:
            parent_act = self.parent_space.get_probability(perceptions)
            activation = np.minimum(activation, parent_act)
        
        return activation.reshape(-1)


class NormalCentroidPointBasedSpace(RulesBasedSpace):
    """
    Variant of :class:`CentroidPointBasedSpace` with a stochastic condition for the antipoints.

    The activation of each row of a perception is calculated as follows:

    - Find the closest stored member (Euclidean distance).
    - If it has a positive membership, the activation is that membership divided by (distance + 1).
    - Otherwise (the closest member is an antipoint), the centroid of the members with a positive membership is computed. The activation is calculated as above but with the closest member of positive membership if the new point is closer to the centroid than the antipoint, or if a random number drawn from [0, 1) (with the random number generator of the space, so it depends on ``random_seed``) is less than ``distance(antipoint, centroid) * separation / distance(new point, centroid)``, where ``separation`` is the distance from the antipoint to the line that goes from the centroid to the new point. Otherwise it is -1.0.
    - If the space has no points yet, the activation is 0.0.
    - If there is a parent space, the result is the elementwise minimum of both activations.
    """

    def get_probability(self, perceptions):
        """
        Calculate the new activation value for multiple perception rows.

        :param perceptions: The given perceptions to calculate the activation.
        :type perceptions: core.container.Container
        :return: The activation values, one per perception row.
        :rtype: np.ndarray
        """
        # Obtain the datapoint from the given perception (selects the appropriate features)
        if self._data is not None:
            points = self.data_from_perception(perceptions)
        else:
            return np.zeros(perceptions.size, dtype=float)
        # Obtain the members and memberships of the space
        members = self.members
        memberships = self.memberships.reshape(-1)  # One value per member (self.memberships has one column)
        # Calculate the activation value
        n_rows = points.shape[0]
        # No stored points yet -> no activation
        if members.size == 0 or memberships.size == 0:
            activation = np.zeros(n_rows, dtype=float)
        else:
            # Compute pairwise distances: shape (n_rows, n_members)
            distances = np.linalg.norm(members[None, :, :] - points[:, None, :], axis=2)
            
            pos_closest = np.argmin(distances, axis=1)
            closest_dist = distances[np.arange(n_rows), pos_closest]
            closest_membership = memberships[pos_closest]
            
            # Vectorized case 1: closest member is positive
            activation = np.where(
                closest_membership > 0.0,
                closest_membership / (closest_dist + 1.0),
                -1.0,
            )
            
            # Handle case 2: closest member is negative (antipoint)
            neg_mask = closest_membership <= 0.0
            if np.any(neg_mask) and np.any(memberships > 0.0):
                # Centroid of points with positive membership
                positive_indexes = (memberships > 0.0).reshape(-1)
                centroid = np.mean(members[positive_indexes], axis=0)

                # Distance from each point to centroid
                dist_newpoint_centroid = np.linalg.norm(points - centroid[None, :], axis=1)
                # Distance from each closest antipoint to centroid
                v_antipoint_centroid = members[pos_closest] - centroid[None, :]
                dist_antipoint_centroid = np.linalg.norm(v_antipoint_centroid, axis=1)

                # Vector from new points to centroid
                v_newpoint_centroid = points - centroid[None, :]

                # Check if new point is closer to centroid than antipoint, or if antipoint is far from the line between new point and centroid
                # https://en.wikipedia.org/wiki/Vector_projection
                dot_num = np.sum(v_antipoint_centroid * v_newpoint_centroid, axis=1)
                dot_den = np.sum(v_newpoint_centroid * v_newpoint_centroid, axis=1)
                projection = v_newpoint_centroid * (dot_num / dot_den)[:, None]
                separation = np.linalg.norm(v_antipoint_centroid - projection, axis=1)

                update_mask = neg_mask & (
                    (dist_newpoint_centroid < dist_antipoint_centroid)
                    | (
                        self.rng.uniform(size=n_rows)
                        < (dist_antipoint_centroid * separation / dist_newpoint_centroid)
                    )
                )

                if np.any(update_mask):
                    positive_members = members[positive_indexes]
                    positive_memberships = memberships[positive_indexes]

                    for row_idx in np.where(update_mask)[0]:
                        row_distances = np.linalg.norm(positive_members - points[row_idx], axis=1)
                        pos_closest_positive = np.argmin(row_distances)
                        activation[row_idx] = (
                            positive_memberships[pos_closest_positive]
                            / (row_distances[pos_closest_positive] + 1.0)
                        )
        if self.parent_space:
            parent_act = self.parent_space.get_probability(perceptions)
            activation = np.minimum(activation, parent_act)
        
        return activation.reshape(-1)
    
class ActivatedDummySpace(PointBasedSpace):
    """
    A dummy space that always returns an activation of 1.0 for any perception.
    """
    @property
    def configured(self):
        """
        Check if the space has been configured and is ready for use.
        Dummy space is always considered configured.

        :return: True if the space is configured, False otherwise.
        :rtype: bool
        """
        return True

    def add_point(self, perceptions, confidences):
        """
        Dummy method to add a point to the space.
        This method does not actually add any points.

        :param perceptions: A given perception to add. It is not used.
        :type perceptions: core.container.Container
        :param confidences: The confidences of the added points. Irrelevant in this case.
        :type confidences: numpy.ndarray
        :return: -1
        :rtype: int
        """
        return -1

    def get_probability(self, perceptions):
        """
        Calculate the new activation value for multiple perception rows.

        :param perceptions: The given perceptions to calculate the activation.
        :type perceptions: core.container.Container
        :return: The activation values, one per perception row.
        :rtype: np.ndarray
        """
        return np.ones(perceptions.size, dtype=float)

class SVMSpace(PointBasedSpace):
    """
    Use a SVM to calculate activations.

    The space is configured (``configured`` is True) once it contains an antipoint with confidence -1.0 and the SVM has been
    fitted. Before that, the activation of every perception is 1.0. After that, the activation is the decision function of
    the SVM, limited to 2 and divided by 2 (so at most 1). With a parent space, the minimum of both is returned.
    """

    def __init__(self, kernel="poly", degree=32, max_iter=200000, **kwargs):
        """
        Init attributes when a new object is created.

        Creates a ``sklearn.svm.SVC`` and then initializes the space.

        :param kernel: Kernel of the SVM, defaults to "poly".
        :type kernel: str
        :param degree: Degree of the polynomial kernel, defaults to 32.
        :type degree: int
        :param max_iter: Maximum number of iterations of the SVM solver, defaults to 200000.
        :type max_iter: int
        :param kwargs: Arguments for :class:`PointBasedSpace` (``size``) and :class:`Space` (``ident``, ``random_seed``, ``logger``). ``random_seed`` is also resolved (see :func:`core.utils.resolve_seed`) to give the ``random_state`` of the SVM; when it is 0 or None, the SVM gets its own time-based seed, which is not the same as ``self.random_seed``.
        :type kwargs: dict
        """
        # random_seed is read from kwargs because super().__init__ (which stores
        # self.random_seed) has not run yet at this point.
        self.model = svm.SVC(kernel=kernel, degree=degree, max_iter=max_iter, random_state=resolve_seed(kwargs.get('random_seed')))
        self._configured = False
        super().__init__(**kwargs)

    @property
    def configured(self):
        """
        Check if the space has been configured and is ready for use.

        :return: True if the space is configured, False otherwise.
        :rtype: bool
        """
        return self._configured

    def fit_and_score(self):
        """
        Fit and score the SVM Model.

        The SVM is fitted with all the stored points, using as classes 1 for the points (confidence greater than 0) and 0 for
        the antipoints. The score is measured on the same data.

        :return: The score of the model (mean accuracy over the stored points).
        :rtype: float
        """
        members = self.members
        memberships = self.memberships.copy().reshape(-1)
        memberships[memberships > 0] = 1
        memberships[memberships <= 0] = 0
        self.model.fit(members, memberships)
        score = self.model.score(members, memberships)
        self.logger.debug(
            "SVM: iterations "
            + str(self.model.n_iter_)
            + " support vectors "
            + str(len(self.model.support_vectors_))
            + " score "
            + str(score)
            + " points "
            + str(len(members))
        )
        return score

    def _on_feature_labels_changed(self, old_labels, validation_split):
        if self.feature_model_cache_size:
            old_key = tuple(old_labels)
            self._feature_model_cache[old_key] = self.model
            self._feature_model_cache.move_to_end(old_key)
            while len(self._feature_model_cache) > self.feature_model_cache_size:
                self._feature_model_cache.popitem(last=False)

            new_key = tuple(self.feature_labels)
            self.model = self._feature_model_cache.pop(new_key, self.model)

        if self._configured and self.learnable():
            self.fit_and_score()

    def remove_close_points(self):
        """
        Remove points that are too close in space.

        Repeats, until the fitted SVM scores 1.0 on the remaining points: increase a distance threshold by 0.1 and drop the
        stored points that are at that distance or less from the newest point (which is kept), if that removes other points
        besides the newest one; then reload the space and refit the SVM. If the space is not learnable after dropping them, the loop ends
        without fitting.
        """
        threshold = 0
        previous_size = self.size
        members = self.members.copy()
        score = 0.3
        while score < 1.0:
            # Adjusted threshold to be more aggressive in removing close points in each iteration
            threshold += 0.1
            # Calculate distances from the last member to all other members
            distances = np.linalg.norm(members - members[-1], axis=1)
            # Keep only those members that are farther than the threshold distance from the last member
            indexes = distances > threshold
            # Update size of the space
            size = int(np.count_nonzero(indexes))
            # If any points were removed, add the last member back to the space and fit the model again to check the score
            if size < previous_size - 1:
                # Preserve the full-feature samples while pruning rows by their active projection.
                retained_indexes = np.concatenate(
                    [np.flatnonzero(indexes), np.array([len(members) - 1])]
                )
                self.reload_data_rows(retained_indexes)
                members = self.members.copy()
                previous_size = len(members)
                # Fit the model and calculate the score with the filtered members
                if self.learnable():
                    score = self.fit_and_score()
                else:
                    score = 1.0 # Prevent training with insufficient data, which can lead to errors in the SVM.

    def add_point(self, perceptions, confidences):
        """
        Add a new point and update the SVM.

        The point is added as in :meth:`PointBasedSpace.add_point`. If the space is learnable (it has an antipoint with
        confidence -1.0), it is marked as configured and the SVM is fitted. Then the prediction for the perception is
        checked against its confidence: if the sign differs, the SVM is fitted again and, if its score is below 1.0,
        :meth:`remove_close_points` is called.

        :param perceptions: A given perception to add.
        :type perceptions: core.container.Container
        :param confidences: The confidences of the added points that specify if they are points or
            antipoints.
        :type confidences: numpy.ndarray
        :return: The position of the added point, as in :meth:`PointBasedSpace.add_point`.
        :rtype: int | numpy.ndarray
        """
        pos = super().add_point(perceptions, confidences)
        if self.learnable():
            if not self._configured:
                self._configured = True
            self.fit_and_score()
        prediction = self.get_probability(perceptions)
        if ((confidences > 0.0) and (prediction <= 0.0)) or (
            (confidences <= 0.0) and (prediction > 0.0)
        ):
            if self.fit_and_score() < 1.0:
                self.remove_close_points()
        return pos

    def get_probability(self, perceptions):
        """
        Calculate the new activation value for multiple perception rows.

        :param perceptions: The given perceptions to calculate the activation.
        :type perceptions: core.container.Container
        :return: The activation values, one per perception row.
        :rtype: np.ndarray
        """
        # Obtain the datapoint from the given perception (selects the appropriate features)
        if self._data is not None:
            points = self.data_from_perception(perceptions)
        else:
            return np.zeros(perceptions.size, dtype=float)
        # Calculate the activation value
        if self._configured:
            output = self.model.decision_function(points)
            activation = np.minimum(np.full_like(output, 2.0), output) / 2.0
        else:
            activation = np.ones_like(points[:, 0])  # Default activation when not learnable (e.g., no points or only antipoints)
        if self.parent_space:
            parent_act = self.parent_space.get_probability(perceptions)
            activation = np.minimum(activation, parent_act)
        return activation


class ANNSpace(PointBasedSpace):
    """
    Use and train a Neural Network to calculate the activations.

    The network (:class:`ANNModel_classification`) is a binary classifier: points (confidence greater than 0) have the
    label 1 and antipoints (0 or less) the label 0. It is trained online as points are added:

    - Warm-up: while there is not enough data (see ``min_warmup_samples`` and ``min_samples_per_class``) the model does not exist, and the activation is given by the ``backup_space`` or, if there is none, by the constant ``warmup_activation``.
    - Configuration: when there is enough data, the model is created and trained for ``bootstrap_updates`` updates.
    - Online training: after that, every ``train_every`` new points the model is trained ``updates_per_train`` updates on a class-balanced sample of the stored points.

    One update is one epoch over the sampled points (see :meth:`train_step`). The activation is the output of the network
    passed through a sigmoid (or the raw output, if ``output_activation`` is "linear"); with a parent space, it is limited by
    the parent's activation.
    """

    def __init__(
        self,
        max_data=2000,
        sampled_points=256,
        train_every=32,
        updates_per_train=4,
        batch_size=25,
        epochs=1,
        bootstrap_updates=20,
        min_warmup_samples=32,
        warmup_activation = 0.1,
        min_samples_per_class=8,
        backup_space = CentroidPointBasedSpace,
        output_activation="sigmoid",
        hidden_activation="relu",
        hidden_layers=[32, 32],
        learning_rate=0.001,
        weight_decay=0.0001,
        dropout=0.0,
        validation_split=0.0,
        loss_function=nn.BCEWithLogitsLoss,
        val_function=nn.BCEWithLogitsLoss,
        model_file=None,
        device="auto",
        **kwargs,
    ):
        """
        Initialize the space and, if model_file is given, load the model from it.

        :param max_data: Only the most recent max_data stored points are used to sample the training data, defaults to 2000.
        :type max_data: int
        :param sampled_points: Maximum number of points in each training sample (half points and half antipoints, fewer if a class has less), defaults to 256.
        :type sampled_points: int
        :param train_every: Number of points added since the last training that triggers a new training once the model is configured, defaults to 32.
        :type train_every: int
        :param updates_per_train: Number of updates (epochs over the sample) of each training after the first one, defaults to 4.
        :type updates_per_train: int
        :param batch_size: Mini-batch size used when training, defaults to 25.
        :type batch_size: int
        :param epochs: Default number of epochs of ``_train``. ``train_step`` always passes its own number of updates, so it is not used by the training of the space, defaults to 1.
        :type epochs: int
        :param bootstrap_updates: Number of updates of the first training, right after the model is configured, defaults to 20.
        :type bootstrap_updates: int
        :param min_warmup_samples: Minimum number of stored points and antipoints in total before the model is configured and trained, defaults to 32.
        :type min_warmup_samples: int
        :param warmup_activation: Activation returned for every perception while the model is not configured and there is no backup space, defaults to 0.1. It is set to 0.0 when there are too many antipoints (more than ten times the number of points) and is not restored afterwards.
        :type warmup_activation: float
        :param min_samples_per_class: Minimum number of points, and of antipoints, needed to train, both among all the stored data and among the most recent max_data points, defaults to 8.
        :type min_samples_per_class: int
        :param backup_space: Class (not an instance) of a rule-based space, or None. While the model is not configured, ``get_probability`` returns the ``get_probability`` of this class evaluated on this space, that is, with the points stored in this ANNSpace. If None, ``warmup_activation`` is used. Defaults to :class:`CentroidPointBasedSpace`.
        :type backup_space: type[RulesBasedSpace] or None
        :param output_activation: Activation applied to the output of the network to obtain the activation of the space: "sigmoid" or "linear". Defaults to "sigmoid".
        :type output_activation: str
        :param hidden_activation: Activation of the hidden layers: "relu", "tanh" or "sigmoid" (anything else gives ReLU), defaults to "relu".
        :type hidden_activation: str
        :param hidden_layers: Size of each hidden layer, defaults to [32, 32].
        :type hidden_layers: list[int]
        :param learning_rate: Learning rate of the AdamW optimizer, defaults to 0.001.
        :type learning_rate: float
        :param weight_decay: Weight decay of the AdamW optimizer, defaults to 0.0001.
        :type weight_decay: float
        :param dropout: If greater than 0, a dropout layer is added after each hidden layer (see :class:`ANNModel_classification`), defaults to 0.0.
        :type dropout: float
        :param validation_split: Stored in the attribute of the same name, but it is not used by the training of the space, defaults to 0.0.
        :type validation_split: float
        :param loss_function: Class of the loss for the training. It is instantiated with ``reduction="none"`` and is applied to the raw outputs of the network, so it should accept logits, like the default. The per-sample losses are multiplied by class weights. Defaults to ``torch.nn.BCEWithLogitsLoss``.
        :type loss_function: type[torch.nn.Module]
        :param val_function: Class of the loss for the validation, instantiated without arguments. It is only used if validation data is given to ``_train``, which ``train_step`` does not do. Defaults to ``torch.nn.BCEWithLogitsLoss``.
        :type val_function: type[torch.nn.Module]
        :param model_file: Path of a checkpoint (see :meth:`save_model`) to load at the end of the constructor with :meth:`load_model`. The path is used as is. Defaults to None (no model is loaded).
        :type model_file: str or None
        :param device: "auto" (default) uses "cuda" if available and "cpu" otherwise; "cpu" and "cuda" can also be requested.
        :type device: str
        :param kwargs: Arguments for :class:`PointBasedSpace` (``size``) and :class:`Space` (``ident``, ``random_seed``, ``logger``).
        :type kwargs: dict
        :raises ValueError: If device is not "auto", "cpu" or "cuda", if "cuda" is requested but not available, or if backup_space is not a subclass of :class:`RulesBasedSpace`.
        """
        # Device configuration: "auto" uses CUDA when available and the CPU otherwise.
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ["cpu", "cuda"]:
            raise ValueError("Invalid device specified. Use 'auto', 'cpu' or 'cuda'.")
        elif device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available. Use 'cpu' or ensure CUDA is properly installed.")
        self.device = device
        
        self.batch_size = batch_size
        self.epochs = epochs
        self.output_activation = output_activation
        self.hidden_activation = hidden_activation
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.validation_split = validation_split
        self.max_data = max_data
        self.sampled_points = sampled_points
        self.train_every = train_every
        self.new_points = 0

        self.updates_per_train = updates_per_train
        self.bootstrap_updates = bootstrap_updates
        self.min_warmup_samples = min_warmup_samples
        self.warmup_activation = warmup_activation
        self.min_samples_per_class = min_samples_per_class
        if backup_space is None:
            self.backup_function = None
        else:
            if not issubclass(backup_space, RulesBasedSpace):
                raise ValueError("backup_space must be a subclass of RulesBasedSpace.")
            self.backup_function = backup_space.get_probability
        self.weight_decay = weight_decay
        self.dropout = dropout

        # Model and optimizer will be initialized later
        self._configured = False
        self.model_file = model_file
        self.model = None
        self.optimizer = None
        self.criterion = loss_function(reduction="none")
        self.val_criterion = val_function()

        super().__init__(**kwargs)

        if self.model_file is not None:
            self.load_model()

    @property
    def configured(self):
        """
        Check if the space has been configured and is ready for use.

        :return: True if the space is configured, False otherwise.
        :rtype: bool
        """
        return self._configured

    def configure_model(self, input_length):
        """Configure the ANN model architecture and initialize the optimizer.

        Seeds the global random generators with ``random_seed``, creates the network on the device and an AdamW
        optimizer, and marks the space as configured.

        :param input_length: Number of input features for the neural network.
        :type input_length: int
        """
        # Seed torch (and python/numpy globals) so weight initialisation and
        # DataLoader shuffling are reproducible when a seed is configured.
        set_global_seeds(self.random_seed)
        self.model = ANNModel_classification(
            input_size=input_length,
            hidden_layers=self.hidden_layers,
            hidden_activation=self.hidden_activation,
            dropout=self.dropout,
        ).to(self.device)
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.input_length = input_length
        self._configured = True
        
        self.logger.info(f"Model configured with input: {input_length}")

    def load_model(self):
        """Loads model from file.

        If ``model_file`` exists, reads the checkpoint, restores the architecture and optimizer hyperparameters stored in it,
        configures the model, and loads the weights and the optimizer state. If the checkpoint has input labels, the data
        container of the space is also initialized with them. If the file does not exist, only a warning is logged.
        """
        if os.path.exists(self.model_file):
            checkpoint = torch.load(self.model_file, map_location=self.device)
            
            # Extract model configuration from checkpoint
            self.input_length = checkpoint['input_length']
            self.hidden_layers = checkpoint['hidden_layers']
            self.hidden_activation = checkpoint['hidden_activation']
            self.output_activation = checkpoint['output_activation']
            self.dropout = checkpoint['dropout']
            self.learning_rate = checkpoint['learning_rate']
            self.weight_decay = checkpoint['weight_decay']
            model_input_labels = checkpoint.get("input_labels")
            self.input_labels = checkpoint.get(
                "full_input_labels", model_input_labels
            )
            active_labels = checkpoint.get(
                "active_feature_labels", model_input_labels
            )
            if active_labels is not None:
                self._active_feature_labels = list(active_labels)
            
            # Configure model architecture
            self.configure_model(self.input_length)
            
            # Load weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if self.input_labels:
                point = Container(
                    name=f"{self.ident}_perception",
                    max_size=1,
                    container_type="perception",
                    labels=self.input_labels,
                )
                self.initialize_data_structure(point, self.real_size)
            
            self.logger.info(f"Model loaded from {self.model_file}")
        else:
            self.logger.warning(f"Model file {self.model_file} not found")

    def save_model(self, filepath):
        """Save the trained model to a PyTorch checkpoint file.

        The checkpoint contains the weights, the optimizer state, the architecture and optimizer hyperparameters and the input labels.
        Nothing is saved (and a warning is logged) if the model is not configured or filepath is None.

        :param filepath: Path where the model checkpoint will be saved. Automatically adds '.pth' extension if not present.
        :type filepath: str
        :return: Tuple containing success status and the path where the model was saved.
        :rtype: tuple(bool, str)
        """        
        if not self._configured:
            self.logger.warning("Model not configured. Cannot save.")
            return False, ""
            
        if filepath is None:
            self.logger.warning("No save path provided")
            return False, ""

        filepath = filepath if filepath.endswith(".pth") else filepath + ".pth"
            
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "input_length": self.input_length,
            "hidden_layers": self.hidden_layers,
            "hidden_activation": self.hidden_activation,
            "output_activation": self.output_activation,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
            "input_labels": self.feature_labels,
            "full_input_labels": self.data_feature_labels,
            "active_feature_labels": self.feature_labels,
        }
        
        torch.save(checkpoint, filepath)
        self.logger.info(f"Model saved to {filepath}")
        return True, filepath

    def reset_model_state(self):
        """Reset optimizer state while keeping model weights.

        A new AdamW optimizer is created. Nothing happens if the model is not configured.
        """
        if self._configured:
            # Save current weights
            weights = self.model.state_dict().copy()
            
            # Reinitialize optimizer
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            
            # Restore weights
            self.model.load_state_dict(weights)

    def _train(self, x_train, y_train, epochs=None, batch_size=None, validation_split=0.0, 
              x_val=None, y_val=None, sample_weights=None, verbose=1, reset_optimizer=True):
        """Train the neural network model using PyTorch with optional validation and early stopping.

        :param x_train: Training input data (features).
        :type x_train: np.ndarray or torch.Tensor
        :param y_train: Training target data (labels).
        :type y_train: np.ndarray or torch.Tensor
        :param epochs: Number of training epochs. If None, uses the learner's default epochs, defaults to None
        :type epochs: int, optional
        :param batch_size: Batch size for training. If None, uses the learner's default batch size, defaults to None
        :type batch_size: int, optional
        :param validation_split: Fraction of training data to use for validation (0.0 to 1.0), defaults to 0.0
        :type validation_split: float, optional
        :param x_val: Validation input data. If provided with y_val, overrides validation_split, defaults to None
        :type x_val: np.ndarray or torch.Tensor, optional
        :param y_val: Validation target data. If provided with x_val, overrides validation_split, defaults to None
        :type y_val: np.ndarray or torch.Tensor, optional
        :param sample_weights: Optional weights for the training samples, defaults to None
        :type sample_weights: np.ndarray or torch.Tensor, optional
        :param verbose: Verbosity level. 0 = silent, 1 = progress logs, defaults to 1
        :type verbose: int, optional
        :param reset_optimizer: Whether to reset the optimizer state before training, defaults to True
        :type reset_optimizer: bool, optional

        Notes:

        - The loss of each sample is multiplied by its weight and the batch loss is the weighted mean.
        - Validation, learning rate scheduling and early stopping only happen if validation data is given or ``validation_split`` (the argument) is greater than 0.
        """
        
        # Convert numpy arrays to torch tensors
        if isinstance(x_train, np.ndarray):
            x_train = torch.FloatTensor(x_train)
        if isinstance(y_train, np.ndarray):
            y_train = torch.FloatTensor(y_train)
            
        # Ensure proper dimensions
        if len(x_train.shape) == 1:
            x_train = x_train.unsqueeze(1)
        if len(y_train.shape) == 1:
            y_train = y_train.unsqueeze(1)
            
        epochs = epochs if epochs is not None else self.epochs
        batch_size = batch_size or self.batch_size
        if reset_optimizer:
            self.reset_model_state()
            
        # Prepare validation data
        val_loader = None
        if x_val is not None and y_val is not None:
            if isinstance(x_val, np.ndarray):
                x_val = torch.FloatTensor(x_val)
            if isinstance(y_val, np.ndarray):
                y_val = torch.FloatTensor(y_val)
                
            if len(x_val.shape) == 1:
                x_val = x_val.unsqueeze(1)
            if len(y_val.shape) == 1:
                y_val = y_val.unsqueeze(1)
                
            val_dataset = TensorDataset(x_val, y_val)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        elif validation_split > 0:
            # Split training data for validation
            split_idx = int(len(x_train) * (1 - validation_split))
            x_val = x_train[split_idx:]
            y_val = y_train[split_idx:]
            x_train = x_train[:split_idx]
            y_train = y_train[:split_idx]
            sample_weights = sample_weights[:split_idx] if sample_weights is not None else None
            
            val_dataset = TensorDataset(x_val, y_val)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            
        # Create data loader for training
        train_dataset = WeightedTensorDataset(x_train, y_train, weights=sample_weights)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, 
            patience=epochs//10, min_lr=1e-7,
        )
        
        # Early stopping variables
        best_val_loss = float('inf')
        patience_counter = 0
        early_stopping_patience = epochs // 5
        best_epoch = 0
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            train_loss = 0.0
            num_batches = 0
            
            for batch_x, batch_y, batch_weights in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_weights = batch_weights.to(self.device).float()
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(batch_x)
                per_sample_loss = self.criterion(outputs, batch_y)
                weighted_loss = per_sample_loss * batch_weights.unsqueeze(-1)
                loss = weighted_loss.sum() / batch_weights.sum().clamp_min(1e-8)
                
                # Backward pass and optimization with gradient clipping
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                train_loss += loss.item()
                num_batches += 1
                
            avg_train_loss = train_loss / num_batches
            
            # Validation
            val_loss = None
            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                val_batches = 0
                
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        batch_x = batch_x.to(self.device)
                        batch_y = batch_y.to(self.device)
                        outputs = self.model(batch_x)
                        loss = self.val_criterion(outputs, batch_y)
                        val_loss += loss.item()
                        val_batches += 1
                        
                val_loss = val_loss / val_batches
                self.model.train()
                
                # Learning rate scheduling
                scheduler.step(val_loss)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best weights
                    self.best_weights = copy.deepcopy(self.model.state_dict().copy())
                    best_epoch = epoch
                else:
                    patience_counter += 1
                    
                if patience_counter >= early_stopping_patience:
                    if verbose > 0:
                        self.logger.info(f"Early stopping at epoch {epoch+1}. Restoring weights from epoch {best_epoch+1} with val loss {best_val_loss:.4f}.")
                    # Restore best weights
                    self.model.load_state_dict(self.best_weights)
                    break
                    
            if verbose > 0:
                if val_loss is not None:
                    self.logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {avg_train_loss:.4f} - Val Loss: {val_loss:.4f}")
                else:
                    self.logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {avg_train_loss:.4f}")

    def _call(self, x):
        """Make predictions with the trained model.

        :param x: Input data for prediction. Can be numpy array or torch tensor.
        :type x: np.ndarray or torch.Tensor
        :return: Model predictions as a numpy array after the output activation, or None if model is not configured. The array is squeezed, so a single row gives a 0-dimensional array.
        :rtype: np.ndarray or None
        :raises ValueError: If ``output_activation`` is neither "sigmoid" nor "linear".
        """        
        if not self._configured:
            return None
            
        # Convert to tensor if needed
        if isinstance(x, np.ndarray):
            x = torch.FloatTensor(x)
            
        if len(x.shape) == 1:
            x = x.unsqueeze(1)
            
        x = x.to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(x)

            if self.output_activation == "sigmoid":
                predictions = torch.sigmoid(outputs)
            elif self.output_activation == "linear":
                predictions = outputs
            else:
                raise ValueError(
                    f"Unsupported output activation: {self.output_activation}"
                )
        
        predictions=predictions.squeeze().cpu().numpy()
        return predictions
    
    def get_weights(self):
        """Get the weights of the model.

        :return: The state dictionary of the model, or None (with a warning) if the model is not configured.
        :rtype: dict or None
        """
        if not self._configured:
            self.logger.warning("Model not configured. Cannot get weights.")
            return None
        return self.model.state_dict()

    def set_weights(self, weights):
        """Set the model weights from a state dictionary.

        :param weights: PyTorch state dictionary containing model weights and biases.
        :type weights: dict
        :return: True if weights were successfully loaded, False otherwise.
        :rtype: bool
        """        
        if not self._configured:
            self.logger.warning("Model not configured. Cannot set weights.")
            return False
            
        try:
            self.model.load_state_dict(weights)
            self.logger.info("Weights set successfully.")
            return True
        except Exception as e:
            self.logger.error(f"Failed to set weights: {e}")
            return False
        
    def _class_counts(self):
        """Return the number of positive and non-positive stored samples.

        :return: Tuple (number of points with confidence greater than 0, number of points with confidence 0 or less).
        :rtype: tuple[int, int]
        """
        if self.size == 0:
            return 0, 0

        memberships = self.memberships.reshape(-1)
        positive_count = int(np.count_nonzero(memberships > 0.0))
        negative_count = int(np.count_nonzero(memberships <= 0.0))
        return positive_count, negative_count

    def _has_training_data(self):
        """Return whether the space contains enough data to train a classifier.

        That requires at least ``min_warmup_samples`` stored points in total and at least ``min_samples_per_class`` of each class.

        :rtype: bool
        """
        positive_count, negative_count = self._class_counts()

        return (
            self.size >= self.min_warmup_samples
            and positive_count >= self.min_samples_per_class
            and negative_count >= self.min_samples_per_class
        )

    def _excess_antipoints(self):
        """ 
        Return if there are too many antipoints in the space, which can mean that the space is not learnable.

        True if the number of antipoints is more than ten times the number of points.

        :rtype: bool
        """
        positive_count, negative_count = self._class_counts()
        return negative_count > positive_count * 10

    def _sample_training_data(self):
        """Sample a balanced batch from recent and replay data.

        Considers only the most recent ``max_data`` stored points. Of them, up to ``sampled_points // 2`` points and the same
        number of antipoints are chosen at random without replacement (all of a class if it has fewer), and shuffled.
        The labels are the memberships clipped to [0, 1].

        :return: The features and labels of the sample, or (None, None) if either class has fewer than ``min_samples_per_class`` among those data.
        :rtype: tuple[numpy.ndarray, numpy.ndarray] or tuple[None, None]
        """
        ## WARNING: This method assumes that recent data will have both classes represented. 
        # Altough the more realistic case is that recent data will be largely unbalanced, 
        # this is a tradeoff to avoid the model being trained on only one class. 
        first_data = max(0, self.size - self.max_data)
        members = self.members[first_data:self.size]
        memberships = self.memberships[first_data:self.size].reshape(-1)

        labels = np.clip(memberships, 0.0, 1.0)

        positive_indexes = np.flatnonzero(labels > 0.0)
        negative_indexes = np.flatnonzero(labels <= 0.0)

        if (
            positive_indexes.size < self.min_samples_per_class
            or negative_indexes.size < self.min_samples_per_class
        ):
            return None, None

        sample_size = min(self.sampled_points, len(labels))
        class_sample_size = max(1, sample_size // 2)

        positive_sample_size = min(class_sample_size, positive_indexes.size)
        negative_sample_size = min(class_sample_size, negative_indexes.size)

        selected_positive = self.rng.choice(
            positive_indexes,
            size=positive_sample_size,
            replace=False,
        )
        selected_negative = self.rng.choice(
            negative_indexes,
            size=negative_sample_size,
            replace=False,
        )

        selected_indexes = np.concatenate(
            [selected_positive, selected_negative]
        )
        self.rng.shuffle(selected_indexes)

        return members[selected_indexes], labels[selected_indexes]
    
    def add_point(self, perceptions, confidences):
        """
        Add new points and train the network when it is time.

        The points are added as in :meth:`PointBasedSpace.add_point`, and the counter of new points is increased by the number
        of rows added. If there are more than ten times as many antipoints as points, ``warmup_activation`` is set to 0.0.
        Then:

        - If there is not enough data for training (see ``min_warmup_samples`` and ``min_samples_per_class``), nothing else happens.
        - If the model is not configured, it is configured and trained for ``bootstrap_updates`` updates.
        - Otherwise, if at least ``train_every`` points have been added since the last training, the model is trained for ``updates_per_train`` updates.

        :param perceptions: A given perception to add.
        :type perceptions: core.container.Container
        :param confidences: The confidences of the added points that specify if they are points or antipoints.
        :type confidences: numpy.ndarray
        :return: The position of the added point, as in :meth:`PointBasedSpace.add_point`.
        :rtype: int | numpy.ndarray
        """
        #self.semaphore.acquire()
        pos = super().add_point(perceptions, confidences)

        if isinstance(pos, np.ndarray):
            self.new_points += len(pos)
        elif isinstance(pos, (list, tuple)):
            self.new_points += len(pos)
        elif pos >= 0:
            self.new_points += 1

        points, antipoints = self._class_counts()
        self.logger.info(f"Adding point(s): {self.new_points} new points, total points: {points}, total antipoints: {antipoints}")

        if self._excess_antipoints():
            self.logger.warning("Excess antipoints detected. Consider adjusting the training data.")
            self.warmup_activation = 0.0  # Set to zero to disable activation while there are too many antipoints.

        if not self._has_training_data():
            return pos
        

        if not self._configured:
            input_shape = self.members.shape[1]
            self.configure_model(input_shape)

            self.train_step(updates=self.bootstrap_updates)
            self.new_points = 0
        elif self.new_points >= self.train_every:
            self.train_step()
            self.new_points = 0
        return pos

    def train_step(self, updates=None):
        """Perform a controlled number of online training updates.

        Takes a class-balanced sample of the stored points (see :meth:`_sample_training_data`) and trains the network on it
        with ``updates`` epochs, weighting each class with ``len(sample) / (2 * count of the class)``. The optimizer state is
        kept. Nothing is done (and a message is logged) if there is not enough data.

        :param updates: Number of updates (epochs over the sample). If None, ``updates_per_train`` is used.
        :type updates: int or None
        """
        if not self._has_training_data():
            self.logger.info("Skipping training during warm-up.")
            return

        members, memberships = self._sample_training_data()
        if members is None:
            self.logger.info("Skipping training because both classes are not available.")
            return

        memberships = memberships.reshape(-1)

        n_0 = int(np.count_nonzero(memberships <= 0.0))
        n_1 = int(np.count_nonzero(memberships > 0.0))

        weight_for_0 = (
            len(memberships) / (2.0 * n_0)
            if n_0 > 0
            else 1.0
        )
        weight_for_1 = (
            len(memberships) / (2.0 * n_1)
            if n_1 > 0
            else 1.0
        )

        weights = np.ones_like(memberships, dtype=np.float32)
        weights[memberships <= 0.0] = weight_for_0
        weights[memberships > 0.0] = weight_for_1

        if updates is None:
            updates = self.updates_per_train

        self.logger.info(
            f"Training data distribution: Total: {len(memberships)}, 0s={n_0}, 1s={n_1}, weights: 0={weight_for_0}, 1={weight_for_1}"
            )

        self._train(
            members,
            memberships,
            epochs=updates,
            sample_weights=weights,
            reset_optimizer=False,
        )

    def _on_feature_labels_changed(self, old_labels, validation_split):
        if self._configured and self.feature_model_cache_size:
            old_key = tuple(old_labels)
            self._feature_model_cache[old_key] = (
                self.model,
                self.optimizer,
                self.input_length,
            )
            self._feature_model_cache.move_to_end(old_key)
            while len(self._feature_model_cache) > self.feature_model_cache_size:
                self._feature_model_cache.popitem(last=False)

        if not self._has_training_data():
            self._configured = False
            self.model = None
            self.optimizer = None
            self.new_points = 0
            return

        new_key = tuple(self.feature_labels)
        cached = self._feature_model_cache.pop(new_key, None)
        if cached is None:
            self.configure_model(len(self.feature_labels))
            reset_optimizer = True
        else:
            self.model, self.optimizer, self.input_length = cached
            self._configured = True
            reset_optimizer = False

        memberships = np.clip(self.memberships.reshape(-1), 0.0, 1.0)
        n_negative = int(np.count_nonzero(memberships <= 0.0))
        n_positive = int(np.count_nonzero(memberships > 0.0))
        weights = np.ones_like(memberships, dtype=np.float32)
        if n_negative:
            weights[memberships <= 0.0] = len(memberships) / (2.0 * n_negative)
        if n_positive:
            weights[memberships > 0.0] = len(memberships) / (2.0 * n_positive)

        self._train(
            self.members,
            memberships,
            epochs=max(self.bootstrap_updates*2, 20), # Train for more epochs to adapt to new features, the risk of overfitting is mitigated with early stopping and validation.
            validation_split=validation_split,
            sample_weights=weights,
            verbose=1,
            reset_optimizer=reset_optimizer,
        )
        self.new_points = 0

    def get_probability(self, perceptions):
        """
        Calculate the new activation value for multiple perception rows.

        Zeros if the space has no data. If the model is configured, the output of the network. Otherwise, the activation of
        ``backup_space`` evaluated on this space (returned as is, since it already takes the parent into account), or
        ``warmup_activation`` for every row if there is no backup space. With a parent space, the minimum with the parent's
        activation is returned (except in the backup case).

        :param perceptions: The given perceptions to calculate the activation.
        :type perceptions: core.container.Container
        :return: The activation values, one per perception row.
        :rtype: np.ndarray
        """
        # Obtain the datapoint from the given perception (selects the appropriate features)
        if self._data is not None:
            points = self.data_from_perception(perceptions)
        else:
            return np.zeros(perceptions.size, dtype=float)
        # Calculate the activation value
        if self._configured:
            activation = self._call(points)
        else:
            if self.backup_function is not None:
                return self.backup_function(self, perceptions)
            activation = np.full(points.shape[0], self.warmup_activation, dtype=float)
        if self.parent_space:
            parent_act = self.parent_space.get_probability(perceptions)
            activation = np.minimum(activation, parent_act)
        return activation

        
    
        
class ANNModel_classification(nn.Module):
    """PyTorch neural network model.

    A multilayer perceptron for binary classification. Each hidden layer is a linear layer, a layer normalization and an
    activation, followed by a dropout layer (with probability 0.1, whatever the value of ``dropout``) if ``dropout`` is greater
    than 0. The last layer is a linear layer with one output, without activation: the output is a logit.
    """
    
    def __init__(
            self, 
            input_size, 
            hidden_layers=[128], 
            hidden_activation='relu',
            dropout=0.0,
        ):
        """Initialize the PyTorch neural network model with configurable architecture.

        :param input_size: Number of input features to the network.
        :type input_size: int
        :param hidden_layers: List of integers specifying the size of each hidden layer, defaults to [128]
        :type hidden_layers: list, optional
        :param hidden_activation: Activation function for hidden layers ('relu', 'tanh', 'sigmoid'), defaults to 'relu'
        :type hidden_activation: str, optional
        :param dropout: If greater than 0, a dropout layer is added after each hidden layer, defaults to 0.0
        :type dropout: float, optional
        """        
        super(ANNModel_classification, self).__init__()
        
        self.layers = nn.ModuleList()
        
        # Input layer
        prev_size = input_size
        
        # Hidden layers
        for hidden_size in hidden_layers:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            self.layers.append(nn.LayerNorm(hidden_size))
            self.layers.append(self._get_activation(hidden_activation))
            if dropout > 0.0:
                self.layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
            
        # Output layer
        self.layers.append(nn.Linear(prev_size, 1))
        
    def _get_activation(self, activation_name):
        """Get activation function by name.

        :param activation_name: String name of the activation function.
        :type activation_name: str
        :return: Activation function module.
        :rtype: nn.Module
        """
        if activation_name == 'relu':
            return nn.ReLU()
        elif activation_name == 'tanh':
            return nn.Tanh()
        elif activation_name == 'sigmoid':
            return nn.Sigmoid()
        else:
            return nn.ReLU()  # Default
            
    def forward(self, x):
        """Forward pass through the network.

        :param x: Input tensor.
        :type x: torch.Tensor
        :return: Output tensor after passing through the network.
        :rtype: torch.Tensor
        """        """"""
        for layer in self.layers:
            x = layer(x)
        return x


class WeightedTensorDataset(TensorDataset):
    """TensorDataset that includes sample weights, defaults to ones if not provided."""
    def __init__(self, x, y, weights=None):
        """
        :param x: Inputs.
        :type x: torch.Tensor
        :param y: Targets.
        :type y: torch.Tensor
        :param weights: Weight of each sample, as a 1D (or one-column) array or tensor. Defaults to ones.
        :type weights: numpy.ndarray or torch.Tensor or None
        :raises ValueError: If the number of weights differs from the number of samples.
        """
        super().__init__(x, y)
        n = len(x)
        if weights is None:
            weights = torch.ones(n)
        # convert and normalize shape to 1D
        if not isinstance(weights, torch.Tensor):
            weights = torch.FloatTensor(weights)
        else:
            weights = weights.float()
        if weights.dim() == 2 and weights.shape[1] == 1:
            weights = weights.squeeze(1)
        if weights.shape[0] != n:
            raise ValueError(f"weights length ({weights.shape[0]}) must match number of samples ({n})")
        self.weights = weights
        
    def __getitem__(self, idx):
        """
        :param idx: Index of the sample.
        :return: Tuple (input, target, weight).
        :rtype: tuple
        """
        x, y = super().__getitem__(idx)
        w = self.weights[idx]
        return x, y, w
