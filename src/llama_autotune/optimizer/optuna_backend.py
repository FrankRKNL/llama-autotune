from __future__ import annotations

from typing import Any

from ..errors import UnsupportedError
from ..search_space.schema import ParameterKind, SearchSpace


class OptunaAskTellAdapter:
    """Optional ask/tell bridge; lifecycle and policy remain project-owned."""

    def __init__(self, search_space: SearchSpace, *, storage: str, study_name: str, seed: int):
        try:
            import optuna
        except ImportError as exc:
            raise UnsupportedError("install llama-autotune[optuna] for the Optuna backend") from exc
        sampler = optuna.samplers.TPESampler(
            seed=seed,
            multivariate=True,
            group=True,
            constant_liar=True,
        )
        self.study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=sampler,
        )
        self.optuna = optuna
        self.search_space = search_space
        self.active_trials: dict[int, Any] = {}

    def ask(self, base: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        trial = self.study.ask()
        values = dict(base or {})
        for spec in self.search_space.parameters:
            if not spec.active(values) or spec.name in values:
                continue
            if spec.kind in {
                ParameterKind.CATEGORICAL,
                ParameterKind.ORDERED,
                ParameterKind.BOOLEAN,
            }:
                values[spec.name] = trial.suggest_categorical(spec.name, list(spec.values))
            elif spec.kind == ParameterKind.INTEGER:
                values[spec.name] = trial.suggest_int(
                    spec.name, int(min(spec.values)), int(max(spec.values))
                )
            elif spec.kind == ParameterKind.FLOAT:
                values[spec.name] = trial.suggest_float(
                    spec.name, float(min(spec.values)), float(max(spec.values))
                )
        self.active_trials[trial.number] = trial
        return trial.number, self.search_space.normalize(values)

    def tell(self, number: int, score: float | None, *, failed: bool = False) -> None:
        trial = self.active_trials.pop(number)
        if failed:
            self.study.tell(trial, state=self.optuna.trial.TrialState.FAIL)
        else:
            self.study.tell(trial, score)
