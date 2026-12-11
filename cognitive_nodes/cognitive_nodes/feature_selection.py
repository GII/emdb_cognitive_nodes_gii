"""Pluggable feature selectors for cognitive-node space data."""

from abc import ABC, abstractmethod
import logging
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import SplineTransformer

from core.container import Container
from core.utils import class_from_classname

FAILED_FEATURE_SET_BUFFER_SIZE = 2


def remember_failed_feature_set(failed_feature_sets, feature_labels):
    """Keep the two most recent unique failed feature sets."""
    feature_set = list(feature_labels)
    feature_set_key = frozenset(feature_set)
    recent_sets = [
        list(previous_set)
        for previous_set in failed_feature_sets
        if frozenset(previous_set) != feature_set_key
    ]
    recent_sets.append(feature_set)
    return recent_sets[-FAILED_FEATURE_SET_BUFFER_SIZE:]


class FeatureSelectionNotReady(Exception):
    """Raised when a Container does not yet have enough distinct samples to select features."""


def _class_balanced_mse(predictions, targets):
    """Return macro-averaged MSE for positive and non-positive targets."""
    predictions = np.asarray(predictions, dtype=float).reshape(-1)
    targets = np.asarray(targets, dtype=float).reshape(-1)
    if predictions.shape != targets.shape:
        raise ValueError("Predictions and targets must have matching shapes")
    class_labels = targets > 0.0
    squared_errors = (predictions - targets) ** 2
    class_errors = [
        np.mean(squared_errors[class_labels == class_label])
        for class_label in np.unique(class_labels)
    ]
    return float(np.mean(class_errors))


def _grouped_validation_split(x, y, groups, validation_split, random_seed):
    """Split duplicate feature groups while stratifying confidence signs."""
    class_labels = y > 0.0
    classes = np.unique(class_labels)
    group_count = int(np.unique(groups).size)
    if classes.size == 1:
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_split,
            random_state=random_seed,
        )
        return next(splitter.split(x, y, groups))

    class_group_counts = [
        np.unique(groups[class_labels == class_label]).size
        for class_label in classes
    ]
    max_splits = min(group_count, *class_group_counts)
    if max_splits < 2:
        raise FeatureSelectionNotReady(
            "Need at least two distinct feature groups for each confidence "
            "class to create a stratified validation split"
        )

    smaller_split = min(validation_split, 1.0 - validation_split)
    reciprocal = 1.0 / smaller_split
    possible_splits = {
        min(max_splits, max(2, int(np.floor(reciprocal)))),
        min(max_splits, max(2, int(np.ceil(reciprocal)))),
    }

    def split_size_error(n_splits):
        fold_fraction = 1.0 / n_splits
        actual_validation_split = (
            fold_fraction
            if validation_split <= 0.5
            else 1.0 - fold_fraction
        )
        return abs(actual_validation_split - validation_split)

    n_splits = min(possible_splits, key=split_size_error)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )
    all_indexes = np.arange(len(y))
    global_class_proportions = np.asarray(
        [np.mean(class_labels == class_label) for class_label in classes]
    )
    valid_splits = []
    for fold_train, fold_validation in splitter.split(x, class_labels, groups):
        if validation_split <= 0.5:
            train_indexes, validation_indexes = fold_train, fold_validation
        else:
            train_indexes = fold_validation
            validation_indexes = np.setdiff1d(all_indexes, train_indexes)

        if (
            np.unique(class_labels[train_indexes]).size != classes.size
            or np.unique(class_labels[validation_indexes]).size != classes.size
        ):
            continue
        validation_proportions = np.asarray(
            [
                np.mean(class_labels[validation_indexes] == class_label)
                for class_label in classes
            ]
        )
        class_balance_error = float(
            np.sum(np.abs(validation_proportions - global_class_proportions))
        )
        size_error = abs(
            len(validation_indexes) / len(y) - validation_split
        )
        valid_splits.append(
            (
                class_balance_error,
                size_error,
                train_indexes,
                validation_indexes,
            )
        )

    if not valid_splits:
        raise FeatureSelectionNotReady(
            "Could not place both confidence classes in training and "
            "validation while keeping duplicate feature rows together"
        )
    _, _, train_indexes, validation_indexes = min(
        valid_splits,
        key=lambda split: (split[0], split[1]),
    )
    return train_indexes, validation_indexes


def _run_feature_selection(
    selector,
    data: Container,
    target_column="confidence",
    validation_split=0.2,
    error_tolerance=0.2,
    min_samples=20,
    random_seed=0,
    logger=None,
    excluded_feature_sets=None,
    preferred_feature_labels=None,
    preferred_improvement_margin=0.0,
):
    """
    Apply the shared fit, evaluate, and eliminate workflow.

    The target and candidate features are read by label from ``data``. Rows
    with non-finite target or feature values are ignored, and identical feature
    rows are kept in the same validation split. When both confidence classes
    are present, the split is stratified by positive versus non-positive
    confidence. Validation MSE is averaged equally across the classes so the
    majority class cannot dominate subset selection. Models are still fit
    using each selector's normal fitting behavior. At each elimination step,
    the selector's model is refitted and the feature with the lowest
    selector-provided weight is removed. The error tolerance stops elimination
    when validation error grows too much. The subset with the lowest
    class-balanced validation MSE among evaluated subsets is returned;
    subsets with numerically close errors prefer fewer features. After the
    initial fit, features with near-zero weights are pruned together.
    Recent failed sets can be excluded from selection. An incumbent feature
    set can also be retained unless the selected alternative improves its
    validation MSE by ``preferred_improvement_margin``.

    :param data: Full-feature space data, including the target column.
    :type data: core.container.Container
    :param target_column: Label of the target column, defaults to ``"confidence"``.
    :type target_column: str
    :param validation_split: Approximate fraction of distinct feature rows
        held out for validation, defaults to ``0.2``.
    :type validation_split: float
    :param error_tolerance: Relative increase over the best class-balanced
        validation MSE allowed during elimination, defaults to ``0.1``.
    :type error_tolerance: float
    :param min_samples: Minimum number of finite rows required, defaults to ``20``.
    :type min_samples: int
    :param random_seed: Seed for the grouped validation split, defaults to ``0``.
    :type random_seed: int
    :param logger: Optional logger for INFO-level selection diagnostics.
    :type logger: object or None
    :param excluded_feature_sets: Feature sets to avoid selecting.
    :type excluded_feature_sets: iterable of iterables of str or None
    :param preferred_feature_labels: Current feature set to prefer unless a
        sufficiently better alternative is found.
    :type preferred_feature_labels: iterable of str or None
    :param preferred_improvement_margin: Relative MSE improvement required to
        switch away from the preferred feature set.
    :type preferred_improvement_margin: float
    :return: Selected labels in original order and selector-provided weights
        for every candidate feature.
    :rtype: tuple[list[str], dict[str, float]]
    :raises TypeError: If ``data`` is not a :class:`core.container.Container`.
    :raises ValueError: If the target, parameters, or sample values are invalid.
    :raises FeatureSelectionNotReady: If there are too few samples or distinct feature rows.
    """
    if not isinstance(data, Container):
        raise TypeError("data must be a core.container.Container")
    if not 0.0 < validation_split < 1.0:
        raise ValueError("validation_split must be between 0 and 1")
    if error_tolerance < 0.0:
        raise ValueError("error_tolerance cannot be negative")
    if preferred_improvement_margin < 0.0:
        raise ValueError("preferred_improvement_margin cannot be negative")
    if min_samples < 2:
        raise ValueError("min_samples must be at least 2")

    labels = data.feature_labels
    if target_column not in labels:
        raise ValueError(
            f"Target column {target_column!r} is not present in the Container"
        )

    feature_labels = [
        label
        for label in labels
        if label not in {target_column, "confidence"}
    ]
    if not feature_labels:
        raise ValueError("The Container has no candidate feature columns")
    excluded_feature_label_sets = [
        frozenset(feature_set) for feature_set in (excluded_feature_sets or [])
    ]
    excluded_feature_sets = [
        frozenset(
            feature_labels.index(label)
            for label in feature_set
            if label in feature_labels
        )
        for feature_set in excluded_feature_label_sets
    ]
    preferred_feature_indexes = None
    if preferred_feature_labels is not None:
        preferred_feature_labels = list(preferred_feature_labels)
        if not preferred_feature_labels:
            raise ValueError("preferred_feature_labels cannot be empty")
        unknown_labels = set(preferred_feature_labels) - set(feature_labels)
        if unknown_labels:
            raise ValueError(
                "Preferred feature labels are not candidate features: "
                f"{sorted(unknown_labels)}"
            )
        preferred_feature_indexes = tuple(
            feature_labels.index(label) for label in preferred_feature_labels
        )

    values, _ = data.read_numpy()
    feature_indexes = [labels.index(label) for label in feature_labels]
    target_index = labels.index(target_column)
    x = values[:, feature_indexes]
    y = values[:, target_index]

    finite_rows = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x = x[finite_rows]
    y = y[finite_rows]
    if len(y) < min_samples:
        raise FeatureSelectionNotReady(
            f"Need at least {min_samples} finite samples; found {len(y)}"
        )

    _, groups = np.unique(x, axis=0, return_inverse=True)
    group_count = int(np.unique(groups).size)
    if group_count < 2:
        raise FeatureSelectionNotReady(
            "Need at least two distinct feature rows for grouped validation"
        )
    train_indexes, validation_indexes = _grouped_validation_split(
        x,
        y,
        groups,
        validation_split,
        random_seed,
    )
    if train_indexes.size == 0 or validation_indexes.size == 0:
        raise FeatureSelectionNotReady(
            "Grouped validation did not produce both training and validation samples"
        )

    def get_weights(model, model_features, model_labels):
        weights = np.asarray(
            selector.calculate_feature_weights(
                model,
                model_features,
                model_labels,
            ),
            dtype=float,
        )
        if weights.shape != (len(model_labels),):
            raise ValueError(
                "Feature weight count does not match the candidate features"
            )
        if not np.isfinite(weights).all():
            raise ValueError("Feature selector produced non-finite feature weights")
        if np.any(weights < 0.0):
            raise ValueError("Feature weights must be non-negative importance scores")
        return weights

    active_indexes = list(range(len(feature_labels)))
    best_error = None
    selected_indexes = active_indexes.copy()
    selected_error = None
    stop_reason = "only one feature remains"
    evaluation_rows = []
    evaluated_candidates = []
    non_converged_fits = []
    pending_removal = "(initial full set)"
    feature_weights = None

    while True:
        active_labels = [feature_labels[index] for index in active_indexes]
        model = selector.create_model()
        selector.fit_model(
            model,
            x[train_indexes][:, active_indexes],
            y[train_indexes],
        )
        if hasattr(model, "converged_") and not model.converged_:
            non_converged_fits.append(
                (
                    active_labels,
                    getattr(model, "n_iter_", None),
                    getattr(model, "max_iter", None),
                )
            )
        predictions = selector.predict(
            model,
            x[validation_indexes][:, active_indexes],
        )
        error = _class_balanced_mse(
            predictions,
            y[validation_indexes],
        )
        if not np.isfinite(error):
            raise ValueError("Feature selector produced a non-finite validation error")
        evaluated_candidates.append((tuple(active_indexes), error))

        is_initial_fit = best_error is None
        if is_initial_fit:
            initial_importance = get_weights(
                model,
                x[train_indexes],
                feature_labels,
            )
            feature_weights = {
                label: float(weight)
                for label, weight in zip(feature_labels, initial_importance)
            }
        decision = ""
        stop_after_evaluation = False
        if is_initial_fit:
            best_error = error
            selected_indexes = active_indexes.copy()
            selected_error = error
            decision = "best (initial)"
        elif np.isclose(error, best_error):
            selected_indexes = active_indexes.copy()
            selected_error = error
            best_error = min(best_error, error)
            decision = "close error; prefer smaller subset"
        elif error < best_error:
            best_error = error
            selected_indexes = active_indexes.copy()
            selected_error = error
            decision = "new best"
        else:
            allowed_error = best_error + max(abs(best_error), 1e-12) * error_tolerance
            if error > allowed_error:
                stop_reason = (
                    f"error {error:.6g} exceeded allowed error "
                    f"{allowed_error:.6g}; retained the previous subset"
                )
                decision = "stop: beyond tolerance"
                stop_after_evaluation = True
            else:
                decision = "within tolerance; keep best"

        evaluation_rows.append(
            (len(active_labels), pending_removal, error, decision)
        )
        if stop_after_evaluation:
            break

        if is_initial_fit and len(active_indexes) > 1:
            active_x = x[train_indexes][:, active_indexes]
            importance = get_weights(
                model,
                active_x,
                active_labels,
            )
            near_zero_positions = np.flatnonzero(np.isclose(importance, 0.0))
            if near_zero_positions.size:
                all_weights_close = (
                    near_zero_positions.size == len(active_indexes)
                )
                if all_weights_close:
                    retained_position = int(np.argmax(importance))
                    near_zero_positions = near_zero_positions[
                        near_zero_positions != retained_position
                    ]
                    retained_note = (
                        f"; retained {active_labels[retained_position]!r} "
                        "because all weights are close to zero"
                    )
                else:
                    retained_note = ""

                removed_indexes = {
                    active_indexes[position]
                    for position in near_zero_positions
                }
                removed_description = ", ".join(
                    f"{active_labels[position]} "
                    f"(weight={importance[position]:.4g})"
                    for position in near_zero_positions
                )
                pending_removal = (
                    f"near-zero weights: {removed_description}"
                    f"{retained_note}"
                )
                active_indexes = [
                    index
                    for index in active_indexes
                    if index not in removed_indexes
                ]
                continue

        if len(active_indexes) == 1:
            break

        active_x = x[train_indexes][:, active_indexes]
        importance = get_weights(
            model,
            active_x,
            active_labels,
        )
        least_important = int(np.argmin(importance))
        removed_label = active_labels[least_important]
        removed_description = (
            f"{removed_label} "
            f"(weight={importance[least_important]:.4g})"
        )
        pending_removal = removed_description
        active_indexes.pop(least_important)

    allowed_error = best_error + max(abs(best_error), 1e-12) * error_tolerance
    eligible_candidates = [
        candidate
        for candidate in evaluated_candidates
        if candidate[1] <= allowed_error
        or np.isclose(candidate[1], best_error)
    ]
    unexcluded_candidates = [
        candidate
        for candidate in eligible_candidates
        if frozenset(candidate[0]) not in excluded_feature_sets
    ]
    if unexcluded_candidates:
        selection_candidates = unexcluded_candidates
        selection_reason = "best eligible validation MSE"
        if len(unexcluded_candidates) < len(eligible_candidates):
            selection_reason = (
                "best eligible subset after excluding recent failures"
            )
    else:
        selection_candidates = eligible_candidates
        selection_reason = (
            "all eligible subsets were recent failures; "
            "selected the best available"
        )

    selected_indexes, selected_error = selection_candidates[0]
    for candidate_indexes, candidate_error in selection_candidates[1:]:
        if np.isclose(candidate_error, selected_error):
            if len(candidate_indexes) < len(selected_indexes):
                selected_indexes, selected_error = (
                    candidate_indexes,
                    candidate_error,
                )
        elif candidate_error < selected_error:
            selected_indexes = candidate_indexes
            selected_error = candidate_error

    incumbent_error = None
    if preferred_feature_indexes is not None:
        preferred_key = frozenset(preferred_feature_indexes)
        if preferred_key not in excluded_feature_sets:
            if preferred_key == frozenset(selected_indexes):
                incumbent_error = selected_error
                selection_reason = "current subset is the best eligible subset"
            else:
                incumbent_result = next(
                    (
                        candidate[1]
                        for candidate in evaluated_candidates
                        if frozenset(candidate[0]) == preferred_key
                    ),
                    None,
                )
                if incumbent_result is None:
                    incumbent_model = selector.create_model()
                    selector.fit_model(
                        incumbent_model,
                        x[train_indexes][:, preferred_feature_indexes],
                        y[train_indexes],
                    )
                    incumbent_predictions = selector.predict(
                        incumbent_model,
                        x[validation_indexes][:, preferred_feature_indexes]
                    )
                    incumbent_result = _class_balanced_mse(
                        incumbent_predictions,
                        y[validation_indexes],
                    )
                    if not np.isfinite(incumbent_result):
                        raise ValueError(
                            "Feature selector produced a non-finite incumbent "
                            "validation error"
                        )
                incumbent_error = incumbent_result
                required_improvement = (
                    max(abs(incumbent_error), 1e-12)
                    * preferred_improvement_margin
                )
                if selected_error >= incumbent_error - required_improvement:
                    selected_indexes = preferred_feature_indexes
                    selected_error = incumbent_error
                    selection_reason = (
                        "kept current subset; alternative did not exceed "
                        "the required improvement"
                    )
                else:
                    selection_reason = (
                        "selected alternative; it exceeded the required "
                        "improvement over the current subset"
                    )
        else:
            selection_reason = (
                "current subset is in the recent-failure buffer; "
                "did not apply incumbent preference"
            )

    selected = set(selected_indexes)
    selected_labels = [
        label
        for index, label in enumerate(feature_labels)
        if index in selected
    ]
    if non_converged_fits:
        warning_lines = [
            "Feature-selection model did not converge; using its current "
            "coefficients:"
        ]
        for fit_labels, iterations, max_iter in non_converged_fits:
            warning_lines.append(
                f"  subset {{{','.join(fit_labels)}}}: "
                f"iterations={iterations}, max_iter={max_iter}"
            )
        warning_message = "\n".join(warning_lines)
        if logger is None:
            logging.getLogger(__name__).warning(warning_message)
        else:
            logger.warning(warning_message)

    if logger is not None:
        diagnostic_lines = [
            f"DEBUG - {type(selector).__name__} feature-selection evaluation: "
            f"target={target_column!r}, candidates={len(feature_labels)}, "
            f"finite_rows={len(y)}, distinct_rows={group_count}, "
            f"train_rows={len(train_indexes)}, "
            f"validation_rows={len(validation_indexes)}, "
            f"validation_positive="
            f"{int(np.count_nonzero(y[validation_indexes] > 0.0))}, "
            f"validation_non_positive="
            f"{int(np.count_nonzero(y[validation_indexes] <= 0.0))}, "
            f"validation_split={validation_split}, "
            f"error_tolerance={error_tolerance}, random_seed={random_seed}.",
            "DEBUG - Feature selection table: "
            "step | subset n | lowest-weight feature(s) removed "
            "| class-balanced validation MSE | decision",
        ]
        for step, (subset_size, removed, error, decision) in enumerate(
            evaluation_rows, start=1
        ):
            diagnostic_lines.append(
                f"DEBUG - {step:>2} | {subset_size:>8} | "
                f"{removed} | {error:.8g} | {decision}"
            )
        if excluded_feature_sets:
            diagnostic_lines.append(
                "DEBUG - Recent failed feature sets: "
                + ", ".join(
                    "{" + ",".join(sorted(feature_set)) + "}"
                    for feature_set in excluded_feature_label_sets
                )
            )
        if incumbent_error is not None:
            diagnostic_lines.append(
                f"DEBUG - Current subset validation MSE="
                f"{incumbent_error:.8g}; required relative improvement="
                f"{preferred_improvement_margin:.4g}."
            )
        diagnostic_lines.append(
            f"DEBUG - Selected labels: "
            f"{{{','.join(selected_labels)}}}; "
            f"selected MSE={selected_error:.8g}; lowest MSE={best_error:.8g}; "
            f"selection reason={selection_reason}; "
            f"stop reason: {stop_reason}."
        )
        logger.info("\n".join(diagnostic_lines))
    return selected_labels, feature_weights


class FeatureSelector(ABC):
    """Shared feature-selection workflow with pluggable model and weight hooks.

    Subclasses configure a model and implement ``calculate_feature_weights``.
    The inherited ``select_features`` method handles validation, fitting,
    evaluation, iterative elimination, and safeguards for every selector.
    """

    def __init__(self, model_class=None, model_parameters=None):
        if isinstance(model_class, str):
            model_class = class_from_classname(model_class)
        self.model_class = model_class
        self.model_parameters = dict(model_parameters or {})

    def create_model(self):
        """Create a fresh model for one fit/evaluation iteration."""
        if self.model_class is None:
            raise NotImplementedError(
                "A FeatureSelector subclass must configure or create a model"
            )
        return self.model_class(**self.model_parameters)

    def fit_model(self, model, features, target):
        """Fit a model; subclasses may override for non-estimator APIs."""
        return model.fit(features, target)

    def predict(self, model, features):
        """Predict validation targets; subclasses may override if needed."""
        return model.predict(features)

    @abstractmethod
    def calculate_feature_weights(self, model, features, feature_labels):
        """Return one comparable importance weight for each feature label."""

    def select_features(
        self,
        data: Container,
        target_column="confidence",
        validation_split=0.2,
        error_tolerance=0.2,
        min_samples=20,
        random_seed=0,
        logger=None,
        excluded_feature_sets=None,
        preferred_feature_labels=None,
        preferred_improvement_margin=0.0,
    ) -> tuple[list[str], dict[str, float]]:
        """Run shared iterative elimination; return labels and initial weights."""
        return _run_feature_selection(
            selector=self,
            data=data,
            target_column=target_column,
            validation_split=validation_split,
            error_tolerance=error_tolerance,
            min_samples=min_samples,
            random_seed=random_seed,
            logger=logger,
            excluded_feature_sets=excluded_feature_sets,
            preferred_feature_labels=preferred_feature_labels,
            preferred_improvement_margin=preferred_improvement_margin,
        )


class LassoFeatureSelector(FeatureSelector):
    """Use LASSO and coefficient-times-range as the feature weight.

    :param alpha: LASSO regularization strength.
    :type alpha: float
    :param max_iter: Maximum coordinate-descent iterations for each model fit.
    :type max_iter: int
    """

    def __init__(self, alpha=0.01, max_iter=10000):
        if alpha <= 0.0:
            raise ValueError("alpha must be greater than 0")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.alpha = alpha
        self.max_iter = max_iter
        super().__init__(
            model_class=Lasso,
            model_parameters={"alpha": alpha, "max_iter": max_iter},
        )

    def calculate_feature_weights(self, model, features, feature_labels):
        """Weight features by absolute coefficient times training range."""
        ranges = np.ptp(features, axis=0)
        weights = np.abs(model.coef_) * ranges
        if weights.shape != (len(feature_labels),):
            raise ValueError(
                "LASSO coefficient count does not match the candidate features"
            )
        return weights


class _SplineGroupLassoRegressor:
    """Spline-expanded additive regressor with a group-LASSO penalty."""

    def __init__(
        self,
        alpha=0.01,
        n_knots=5,
        degree=3,
        max_iter=10000,
        tol=1e-6,
    ):
        if alpha <= 0.0:
            raise ValueError("alpha must be greater than 0")
        if n_knots < 2:
            raise ValueError("n_knots must be at least 2")
        if degree < 1:
            raise ValueError("degree must be at least 1")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if tol <= 0.0:
            raise ValueError("tol must be greater than 0")
        self.alpha = alpha
        self.n_knots = n_knots
        self.degree = degree
        self.max_iter = max_iter
        self.tol = tol

    def _transform(self, features, fit=False):
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] == 0:
            raise ValueError("features must be a non-empty 2D array")
        if not np.isfinite(features).all():
            raise ValueError("features must contain only finite values")

        if fit:
            self.input_feature_count_ = features.shape[1]
            self.transformers_ = []
            self.group_indexes_ = []
            transformed_features = []
            next_index = 0
            for column_index in range(features.shape[1]):
                column = features[:, column_index:column_index + 1]
                distinct_values = np.unique(column)
                if distinct_values.size <= 2:
                    transformer = None
                    transformed = column
                else:
                    transformer = SplineTransformer(
                        n_knots=min(self.n_knots, distinct_values.size),
                        degree=self.degree,
                        knots="quantile",
                        include_bias=False,
                    )
                    transformed = transformer.fit_transform(column)
                self.transformers_.append(transformer)
                transformed_features.append(transformed)
                group_indexes = np.arange(
                    next_index, next_index + transformed.shape[1]
                )
                self.group_indexes_.append(group_indexes)
                next_index += transformed.shape[1]
            expanded = np.hstack(transformed_features)
            self.feature_means_ = np.mean(expanded, axis=0)
            self.feature_scales_ = np.std(expanded, axis=0)
            self.feature_scales_[self.feature_scales_ == 0.0] = 1.0
            return (expanded - self.feature_means_) / self.feature_scales_

        if features.shape[1] != self.input_feature_count_:
            raise ValueError(
                "Feature count does not match the fitted spline model"
            )
        transformed_features = []
        for column_index, transformer in enumerate(self.transformers_):
            column = features[:, column_index:column_index + 1]
            if transformer is None:
                transformed = column
            else:
                transformed = transformer.transform(column)
            transformed_features.append(transformed)
        expanded = np.hstack(transformed_features)
        return (expanded - self.feature_means_) / self.feature_scales_

    def fit(self, features, target):
        target = np.asarray(target, dtype=float).reshape(-1)
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or len(target) != len(features):
            raise ValueError("features and target have incompatible shapes")
        if len(target) == 0 or not np.isfinite(target).all():
            raise ValueError("target must contain finite values")

        transformed = self._transform(features, fit=True)
        self.target_mean_ = float(np.mean(target))
        centered_target = target - self.target_mean_
        sample_count, parameter_count = transformed.shape
        lipschitz = (
            float(np.linalg.norm(transformed, ord=2) ** 2 / sample_count)
            if parameter_count
            else 0.0
        )
        self.coef_ = np.zeros(parameter_count, dtype=float)
        self.n_iter_ = 0
        self.converged_ = True
        if lipschitz == 0.0:
            return self

        coefficients = self.coef_.copy()
        accelerated = coefficients.copy()
        acceleration = 1.0
        self.converged_ = False
        for iteration in range(1, self.max_iter + 1):
            gradient = transformed.T @ (
                transformed @ accelerated - centered_target
            ) / sample_count
            candidate = accelerated - gradient / lipschitz
            for group_indexes in self.group_indexes_:
                group = candidate[group_indexes]
                group_norm = float(np.linalg.norm(group))
                threshold = (
                    self.alpha * np.sqrt(len(group_indexes)) / lipschitz
                )
                if group_norm <= threshold:
                    candidate[group_indexes] = 0.0
                else:
                    candidate[group_indexes] *= 1.0 - threshold / group_norm

            next_acceleration = (
                1.0 + np.sqrt(1.0 + 4.0 * acceleration**2)
            ) / 2.0
            accelerated = candidate + (
                (acceleration - 1.0) / next_acceleration
            ) * (candidate - coefficients)
            difference = np.linalg.norm(candidate - coefficients)
            coefficients = candidate
            acceleration = next_acceleration
            self.n_iter_ = iteration
            if difference <= self.tol * max(1.0, np.linalg.norm(coefficients)):
                self.converged_ = True
                break

        self.coef_ = coefficients
        return self

    def predict(self, features):
        return self.target_mean_ + self._transform(features) @ self.coef_

    def feature_effects(self, features):
        transformed = self._transform(features)
        return [
            transformed[:, group_indexes] @ self.coef_[group_indexes]
            for group_indexes in self.group_indexes_
        ]


class SplineGroupLassoFeatureSelector(FeatureSelector):
    """Select features with spline expansion and group-level L1 regularization.

    Numeric features with more than two distinct training values are expanded
    with a spline basis. Binary and constant features remain unexpanded. The
    group penalty operates over all basis columns belonging to one original
    feature, while the shared selector workflow evaluates and eliminates
    original features.

    :param alpha: Group-LASSO regularization strength.
    :type alpha: float
    :param n_knots: Maximum number of knots per spline feature.
    :type n_knots: int
    :param degree: Polynomial degree of each spline basis.
    :type degree: int
    :param max_iter: Maximum iterations for the proximal solver.
    :type max_iter: int
    :param tol: Relative coefficient-change tolerance for solver convergence.
    :type tol: float
    """

    def __init__(
        self,
        alpha=0.01,
        n_knots=5,
        degree=3,
        max_iter=10000,
        tol=1e-6,
    ):
        parameters = {
            "alpha": alpha,
            "n_knots": n_knots,
            "degree": degree,
            "max_iter": max_iter,
            "tol": tol,
        }
        self.alpha = alpha
        self.n_knots = n_knots
        self.degree = degree
        self.max_iter = max_iter
        self.tol = tol
        super().__init__(
            model_class=_SplineGroupLassoRegressor,
            model_parameters=parameters,
        )

    def calculate_feature_weights(self, model, features, feature_labels):
        """Use each fitted feature's contribution variability as its weight."""
        effects = model.feature_effects(features)
        if len(effects) != len(feature_labels):
            raise ValueError(
                "Spline group count does not match the candidate features"
            )
        return np.asarray(
            [np.std(effect) for effect in effects],
            dtype=float,
        )


def select_features(
    data: Container,
    target_column="confidence",
    alpha=0.01,
    validation_split=0.2,
    error_tolerance=0.2,
    min_samples=20,
    random_seed=0,
    logger=None,
    excluded_feature_sets=None,
    preferred_feature_labels=None,
    preferred_improvement_margin=0.0,
):
    """Compatibility helper returning only labels from the LASSO selector."""
    selector = LassoFeatureSelector(alpha=alpha)
    selected, _ = selector.select_features(
        data=data,
        target_column=target_column,
        validation_split=validation_split,
        error_tolerance=error_tolerance,
        min_samples=min_samples,
        random_seed=random_seed,
        logger=logger,
        excluded_feature_sets=excluded_feature_sets,
        preferred_feature_labels=preferred_feature_labels,
        preferred_improvement_margin=preferred_improvement_margin,
    )
    return selected
