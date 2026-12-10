"""LASSO-based feature selection for cognitive-node space data."""

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupShuffleSplit

from core.container import Container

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
    """
    Select a compact feature subset using grouped holdout error.

    The target and candidate features are read by label from ``data``. Rows
    with non-finite target or feature values are ignored, and identical feature
    rows are kept in the same validation split. At each elimination step a
    LASSO model is refitted, the feature with the smallest absolute
    coefficient-times-range is removed, and validation MSE is measured. The
    error tolerance stops elimination when validation error grows too much.
    The subset with the lowest validation MSE among the evaluated subsets is
    returned; subsets with numerically close errors prefer fewer features.
    After the initial fit, features with coefficients close to zero are pruned
    together before regular one-at-a-time elimination.
    Recent failed sets can be excluded from selection. An incumbent feature
    set can also be retained unless the selected alternative improves its
    validation MSE by ``preferred_improvement_margin``.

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
    :param excluded_feature_sets: Feature sets to avoid selecting.
    :type excluded_feature_sets: iterable of iterables of str or None
    :param preferred_feature_labels: Current feature set to prefer unless a
        sufficiently better alternative is found.
    :type preferred_feature_labels: iterable of str or None
    :param preferred_improvement_margin: Relative MSE improvement required to
        switch away from the preferred feature set.
    :type preferred_improvement_margin: float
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
    selected_error = None
    stop_reason = "only one feature remains"
    evaluation_rows = []
    evaluated_candidates = []
    pending_removal = "(initial full set)"

    while True:
        active_labels = [feature_labels[index] for index in active_indexes]
        model = Lasso(alpha=alpha, max_iter=10000)
        model.fit(x[train_indexes][:, active_indexes], y[train_indexes])
        predictions = model.predict(x[validation_indexes][:, active_indexes])
        error = float(np.mean((predictions - y[validation_indexes]) ** 2))
        if not np.isfinite(error):
            raise ValueError("LASSO produced a non-finite validation error")
        evaluated_candidates.append((tuple(active_indexes), error))

        is_initial_fit = best_error is None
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
            near_zero_positions = np.flatnonzero(np.isclose(model.coef_, 0.0))
            if near_zero_positions.size:
                active_x = x[train_indexes][:, active_indexes]
                feature_ranges = np.ptp(active_x, axis=0)
                all_coefficients_close = (
                    near_zero_positions.size == len(active_indexes)
                )
                if all_coefficients_close:
                    importance = np.abs(model.coef_) * feature_ranges
                    retained_position = int(np.argmax(importance))
                    near_zero_positions = near_zero_positions[
                        near_zero_positions != retained_position
                    ]
                    retained_note = (
                        f"; retained {active_labels[retained_position]!r} "
                        "because all coefficients are close to zero"
                    )
                else:
                    retained_note = ""

                removed_indexes = {
                    active_indexes[position]
                    for position in near_zero_positions
                }
                removed_description = ", ".join(
                    f"{active_labels[position]} "
                    f"(coefficient={model.coef_[position]:.4g})"
                    for position in near_zero_positions
                )
                pending_removal = (
                    f"near-zero coefficients: {removed_description}"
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
        feature_ranges = np.ptp(active_x, axis=0)
        importance = np.abs(model.coef_) * feature_ranges
        least_important = int(np.argmin(importance))
        removed_label = active_labels[least_important]
        removed_description = (
            f"{removed_label} "
            f"(importance={importance[least_important]:.4g}, "
            f"range={feature_ranges[least_important]:.4g})"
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
                    incumbent_model = Lasso(alpha=alpha, max_iter=10000)
                    incumbent_model.fit(
                        x[train_indexes][:, preferred_feature_indexes],
                        y[train_indexes],
                    )
                    incumbent_predictions = incumbent_model.predict(
                        x[validation_indexes][:, preferred_feature_indexes]
                    )
                    incumbent_result = float(
                        np.mean(
                            (
                                incumbent_predictions
                                - y[validation_indexes]
                            ) ** 2
                        )
                    )
                    if not np.isfinite(incumbent_result):
                        raise ValueError(
                            "LASSO produced a non-finite incumbent "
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
    if logger is not None:
        diagnostic_lines = [
            "DEBUG - LASSO feature-selection evaluation: "
            f"target={target_column!r}, candidates={len(feature_labels)}, "
            f"finite_rows={len(y)}, distinct_rows={group_count}, "
            f"train_rows={len(train_indexes)}, "
            f"validation_rows={len(validation_indexes)}, alpha={alpha}, "
            f"validation_split={validation_split}, "
            f"error_tolerance={error_tolerance}, random_seed={random_seed}.",
            "DEBUG - Feature selection table: "
            "step | subset n | removed to obtain subset "
            "| validation MSE | decision",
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
    return selected_labels
