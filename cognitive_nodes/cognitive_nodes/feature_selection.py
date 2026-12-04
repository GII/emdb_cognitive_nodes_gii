"""LASSO-based feature selection for cognitive-node space data."""

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupShuffleSplit

from core.container import Container


class FeatureSelectionNotReady(Exception):
    """Raised when a Container does not yet have enough distinct samples to select features."""


def select_features(
    data: Container,
    target_column="confidence",
    alpha=0.01,
    validation_split=0.2,
    error_tolerance=0.2,
    min_samples=20,
    random_seed=0,
    logger=None,
):
    """
    Select a compact feature subset using grouped holdout error.

    The target and candidate features are read by label from ``data``. Rows
    with non-finite target or feature values are ignored, and identical feature
    rows are kept in the same validation split. At each elimination step a
    LASSO model is refitted, the feature with the smallest absolute
    coefficient-times-IQR is removed, and validation MSE is measured. The
    smallest subset whose error remains within ``error_tolerance`` of the
    best observed error is returned.

    :param data: Full-feature space data, including the target column.
    :type data: core.container.Container
    :param target_column: Label of the target column, defaults to ``"confidence"``.
    :type target_column: str
    :param alpha: Fixed LASSO regularization strength, defaults to ``0.01``.
    :type alpha: float
    :param validation_split: Fraction of distinct feature rows held out for
        validation, defaults to ``0.2``.
    :type validation_split: float
    :param error_tolerance: Relative increase over the best validation MSE
        allowed during elimination, defaults to ``0.1``.
    :type error_tolerance: float
    :param min_samples: Minimum number of finite rows required, defaults to ``20``.
    :type min_samples: int
    :param random_seed: Seed for the grouped validation split, defaults to ``0``.
    :type random_seed: int
    :param logger: Optional logger for INFO-level selection diagnostics.
    :type logger: object or None
    :return: Selected feature labels, in their original order.
    :rtype: list[str]
    :raises TypeError: If ``data`` is not a :class:`core.container.Container`.
    :raises ValueError: If the target, parameters, or sample values are invalid.
    :raises FeatureSelectionNotReady: If there are too few samples or distinct feature rows.
    """
    if not isinstance(data, Container):
        raise TypeError("data must be a core.container.Container")
    if not 0.0 < validation_split < 1.0:
        raise ValueError("validation_split must be between 0 and 1")
    if alpha <= 0.0:
        raise ValueError("alpha must be greater than 0")
    if error_tolerance < 0.0:
        raise ValueError("error_tolerance cannot be negative")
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
    if logger is not None:
        logger.info(
            "DEBUG - Starting feature selection: "
            f"target={target_column!r}, candidates={feature_labels}, "
            f"finite_rows={len(y)}, distinct_rows={group_count}, alpha={alpha}, "
            f"validation_split={validation_split}, error_tolerance={error_tolerance}."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_split,
        random_state=random_seed,
    )
    train_indexes, validation_indexes = next(splitter.split(x, y, groups))
    if train_indexes.size == 0 or validation_indexes.size == 0:
        raise FeatureSelectionNotReady(
            "Grouped validation did not produce both training and validation samples"
        )

    active_indexes = list(range(len(feature_labels)))
    best_error = None
    selected_indexes = active_indexes.copy()
    stop_reason = "only one feature remains"

    while True:
        active_labels = [feature_labels[index] for index in active_indexes]
        model = Lasso(alpha=alpha, max_iter=10000)
        model.fit(x[train_indexes][:, active_indexes], y[train_indexes])
        predictions = model.predict(x[validation_indexes][:, active_indexes])
        error = float(np.mean((predictions - y[validation_indexes]) ** 2))
        if not np.isfinite(error):
            raise ValueError("LASSO produced a non-finite validation error")
        if logger is not None:
            logger.info(
                f"DEBUG - Validation MSE for {active_labels}: {error:.6g}."
            )

        if best_error is None:
            best_error = error
            selected_indexes = active_indexes.copy()
        else:
            allowed_error = best_error + max(abs(best_error), 1e-12) * error_tolerance
            if error > allowed_error:
                stop_reason = (
                    f"error {error:.6g} exceeded allowed error "
                    f"{allowed_error:.6g}; retained the previous subset"
                )
                if logger is not None:
                    logger.info(f"DEBUG - Stopping elimination: {stop_reason}.")
                break
            selected_indexes = active_indexes.copy()
            best_error = min(best_error, error)

        if len(active_indexes) == 1:
            break

        active_x = x[train_indexes][:, active_indexes]
        feature_iqrs = np.percentile(active_x, 75, axis=0) - np.percentile(
            active_x, 25, axis=0
        )
        importance = np.abs(model.coef_) * feature_iqrs
        least_important = int(np.argmin(importance))
        if logger is not None:
            logger.info(
                f"DEBUG - Eliminating feature {active_labels[least_important]!r}: "
                f"abs(coefficient) * IQR = {importance[least_important]:.6g} "
                f"(coefficient={model.coef_[least_important]:.6g}, "
                f"IQR={feature_iqrs[least_important]:.6g})."
            )
        active_indexes.pop(least_important)

    selected = set(selected_indexes)
    selected_labels = [
        label
        for index, label in enumerate(feature_labels)
        if index in selected
    ]
    if logger is not None:
        logger.info(
            f"DEBUG - Selected labels: {selected_labels}; "
            f"best validation MSE={best_error:.6g}; stop reason: {stop_reason}."
        )
    return selected_labels
