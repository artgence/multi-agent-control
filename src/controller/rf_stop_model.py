from dataclasses import dataclass

from observability.features import RUNTIME_FEATURE_COLUMNS, RoundFeatureRecord


@dataclass(frozen=True)
class StopPrediction:
    problem_id: str
    round_index: int
    stop_score: float


class RandomForestStopModel:
    """Random Forest classifier for low-value-continuation stop scores."""

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_depth: int | None = 6,
        random_state: int = 13,
        class_weight: str | None = "balanced",
    ) -> None:
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError as exc:
            raise RuntimeError(
                "scikit-learn is required for RandomForestStopModel. "
                "Install project dependencies before training."
            ) from exc

        self.feature_columns = RUNTIME_FEATURE_COLUMNS
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight=class_weight,
        )

    def fit(self, records: list[RoundFeatureRecord]) -> "RandomForestStopModel":
        x_rows = [record.model_features() for record in records]
        y_rows = [int(record.low_value_continue) for record in records]
        self.model.fit(x_rows, y_rows)
        return self

    def predict_stop_scores(self, records: list[RoundFeatureRecord]) -> list[StopPrediction]:
        x_rows = [record.model_features() for record in records]
        probabilities = self.model.predict_proba(x_rows)
        class_to_index = {label: index for index, label in enumerate(self.model.classes_)}
        low_value_index = class_to_index.get(1)

        predictions = []
        for record, probability in zip(records, probabilities):
            score = 0.0 if low_value_index is None else float(probability[low_value_index])
            predictions.append(
                StopPrediction(
                    problem_id=record.problem_id,
                    round_index=record.round_index,
                    stop_score=score,
                )
            )
        return predictions
