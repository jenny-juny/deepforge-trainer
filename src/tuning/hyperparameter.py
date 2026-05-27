"""
Hyperparameter search using Optuna with support for Bayesian and random search.
"""

from typing import Optional, Dict, Any, Callable, List, Tuple
from dataclasses import dataclass, field
import json
from pathlib import Path

import optuna
from loguru import logger


@dataclass
class SearchSpace:
    """Defines the hyperparameter search space."""
    name: str
    param_type: str  # float, int, categorical, log_float, log_int
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Optional[list] = None
    step: Optional[float] = None


@dataclass
class SearchResult:
    """Result of a hyperparameter search."""
    best_params: Dict[str, Any]
    best_value: float
    n_trials: int
    study_name: str
    trial_history: List[Dict[str, Any]] = field(default_factory=list)


class HyperparameterSearch:
    """
    Automated hyperparameter optimization using Optuna.

    Supports:
    - Bayesian optimization (TPE sampler)
    - Random search
    - Grid search
    - Median pruner for early stopping of unpromising trials
    - Multi-objective optimization
    """

    def __init__(
        self,
        study_name: str = "deepforge-hpo",
        storage: Optional[str] = None,
        direction: str = "minimize",
        sampler: str = "tpe",
        pruner: str = "median",
        n_trials: int = 100,
        timeout: Optional[int] = None,
        n_jobs: int = 1,
    ):
        self.study_name = study_name
        self.storage = storage
        self.direction = direction
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_jobs = n_jobs

        # Configure sampler
        if sampler == "tpe":
            optuna_sampler = optuna.samplers.TPESampler(seed=42)
        elif sampler == "random":
            optuna_sampler = optuna.samplers.RandomSampler(seed=42)
        elif sampler == "grid":
            optuna_sampler = optuna.samplers.GridSampler({})
        else:
            raise ValueError(f"Unknown sampler: {sampler}")

        # Configure pruner
        if pruner == "median":
            optuna_pruner = optuna.pruners.MedianPruner()
        elif pruner == "hyperband":
            optuna_pruner = optuna.pruners.HyperbandPruner()
        elif pruner == "none":
            optuna_pruner = optuna.pruners.NopPruner()
        else:
            raise ValueError(f"Unknown pruner: {pruner}")

        self.study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction=direction,
            sampler=optuna_sampler,
            pruner=optuna_pruner,
            load_if_exists=True,
        )

    def add_search_space(self, trial: optuna.Trial, spaces: List[SearchSpace]) -> Dict[str, Any]:
        """Sample hyperparameters from the search space."""
        params = {}
        for space in spaces:
            if space.param_type == "float":
                params[space.name] = trial.suggest_float(
                    space.name, space.low, space.high, step=space.step
                )
            elif space.param_type == "log_float":
                params[space.name] = trial.suggest_float(
                    space.name, space.low, space.high, log=True
                )
            elif space.param_type == "int":
                params[space.name] = trial.suggest_int(
                    space.name, int(space.low), int(space.high), step=int(space.step) if space.step else 1
                )
            elif space.param_type == "log_int":
                params[space.name] = trial.suggest_int(
                    space.name, int(space.low), int(space.high), log=True
                )
            elif space.param_type == "categorical":
                params[space.name] = trial.suggest_categorical(space.name, space.choices)
            else:
                raise ValueError(f"Unknown param_type: {space.param_type}")
        return params

    def optimize(
        self,
        objective_fn: Callable[[Dict[str, Any]], float],
        search_spaces: List[SearchSpace],
    ) -> SearchResult:
        """
        Run hyperparameter optimization.

        Args:
            objective_fn: Function that takes hyperparameters and returns metric value
            search_spaces: List of search space definitions

        Returns:
            SearchResult with best parameters and history
        """
        logger.info(f"Starting HPO: {self.study_name}, {self.n_trials} trials")

        def objective(trial: optuna.Trial) -> float:
            params = self.add_search_space(trial, search_spaces)
            try:
                value = objective_fn(params)
                return value
            except Exception as e:
                logger.error(f"Trial {trial.number} failed: {e}")
                raise optuna.TrialPruned()

        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            n_jobs=self.n_jobs,
            show_progress_bar=True,
        )

        # Build result
        trial_history = []
        for trial in self.study.trials:
            trial_history.append({
                "trial_number": trial.number,
                "params": trial.params,
                "value": trial.value,
                "state": trial.state.name,
            })

        result = SearchResult(
            best_params=self.study.best_params,
            best_value=self.study.best_value,
            n_trials=len(self.study.trials),
            study_name=self.study_name,
            trial_history=trial_history,
        )

        logger.info(
            f"HPO complete: best_value={result.best_value:.4f}, "
            f"best_params={result.best_params}"
        )

        return result

    def get_best_params(self) -> Dict[str, Any]:
        """Get the best hyperparameters found."""
        return self.study.best_params

    def get_param_importances(self) -> Dict[str, float]:
        """Calculate hyperparameter importances."""
        try:
            importances = optuna.importance.get_param_importances(self.study)
            return dict(importances)
        except Exception:
            return {}

    def save_results(self, filepath: str):
        """Save search results to JSON."""
        results = {
            "study_name": self.study_name,
            "best_params": self.study.best_params,
            "best_value": self.study.best_value,
            "n_trials": len(self.study.trials),
        }
        with open(filepath, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"HPO results saved to {filepath}")
