"""End-to-end OASIS Set Inversion Pipeline.

Responsibility:
    Connects all modular OASIS components into a reproducible, 5-stage pipeline:
        1. Problem Specification  (domain Omega + forward F + target U -> oracle phi)
        2. Active Learning Fit    (Algorithm 2.1 via OASIS)
        3. Evaluation             (grid, Monte Carlo, or custom test set metrics)
        4. Visualization          (2D comparison or high-D 2D cross-section slice)
        5. Persistence & Export   (model.pkl, report.json, samples.npz, figures)
    Also supports batch execution across multiple problems and reloading saved
    models for fast offline inference.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from .active_learner import OASIS, OASISResult
from .classifier import SVMManifoldClassifier
from .config import OASISConfig
from .domain import BoxDomain, StateSpace
from .metrics import EvaluationMetrics, evaluate_on_grid, evaluate_predictions
from .oracle import SetInversionOracle
from .target_set import TargetSet
from .visualization import plot_2d_comparison, plot_2d_slice


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug or "oasis_run"


@dataclass
class ProblemSpec:
    """Declarative specification of a set-inversion problem P = F^{-1}(U)."""

    name: str
    domain: Union[StateSpace, Sequence[Sequence[float]]]
    forward_fn: Optional[Callable[[np.ndarray], Union[float, np.ndarray]]] = None
    target_set: Optional[Union[TargetSet, Tuple[float, float], Sequence[Tuple[float, float]]]] = None
    oracle: Optional[SetInversionOracle] = None
    vectorized: bool = False
    feature_names: Optional[Sequence[str]] = None

    def build_domain(self) -> StateSpace:
        if isinstance(self.domain, StateSpace):
            return self.domain
        return BoxDomain(self.domain)

    def build_oracle(self) -> SetInversionOracle:
        if self.oracle is not None:
            return self.oracle
        if self.forward_fn is None or self.target_set is None:
            raise ValueError(
                "Provide either `oracle` or both `forward_fn` and `target_set` in ProblemSpec."
            )
        return SetInversionOracle(
            forward_fn=self.forward_fn,
            target_set=self.target_set,
            vectorized=self.vectorized,
        )


@dataclass
class PipelineConfig:
    """Configuration controlling evaluation, visualization, and artifact export stages."""

    oasis: OASISConfig = field(default_factory=OASISConfig)
    # Evaluation settings
    evaluate: bool = True
    eval_mode: str = "auto"  # "auto" | "grid" | "monte_carlo" | "none"
    eval_grid_resolution: int = 201
    eval_mc_samples: int = 20_000
    eval_seed: Optional[int] = 12345
    # Visualization settings
    visualize: bool = True
    plot_resolution: int = 201
    slice_axes: Tuple[int, int] = (0, 1)
    # Persistence & artifact export
    output_dir: Optional[Union[str, Path]] = None
    save_model: bool = True
    save_report: bool = True
    save_samples: bool = True


@dataclass
class PipelineArtifacts:
    """Structured output returned by `OASISPipeline.run()`."""

    problem_name: str
    domain: StateSpace
    result: OASISResult
    metrics: Optional[EvaluationMetrics] = None
    run_dir: Optional[Path] = None
    model_path: Optional[Path] = None
    report_path: Optional[Path] = None
    samples_path: Optional[Path] = None
    figure_path: Optional[Path] = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels `{-1, +1}` using the fitted pipeline classifier."""
        return self.result.predict(X)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Evaluate `psi_N(x)` using the fitted pipeline classifier."""
        return self.result.decision_function(X)

    def to_summary_dict(self) -> Dict[str, object]:
        """Serialize run telemetry and metrics into a JSON-friendly dictionary."""
        summary: Dict[str, object] = {
            "problem_name": self.problem_name,
            "dim": self.domain.dim,
            "n_initial": self.result.n_initial,
            "n_total": int(len(self.result.X)),
            "n_active": int(len(self.result.X_active)),
            "n_support_vectors": self.result.classifier.n_support_vectors,
            "calibrated_gamma": self.result.classifier.gamma_,
            "empirical_error": self.result.classifier.empirical_error_,
            "training_time_s": round(self.result.training_time, 6),
            "oracle_evaluations": self.result.oracle_evaluations,
            "oracle_time_s": round(self.result.oracle_time, 6),
        }
        if self.metrics is not None:
            summary["metrics"] = asdict(self.metrics)
        summary["artifacts"] = {
            "run_dir": str(self.run_dir) if self.run_dir else None,
            "model_path": str(self.model_path) if self.model_path else None,
            "report_path": str(self.report_path) if self.report_path else None,
            "samples_path": str(self.samples_path) if self.samples_path else None,
            "figure_path": str(self.figure_path) if self.figure_path else None,
        }
        return summary


class OASISPipeline:
    """Orchestrates the full OASIS workflow from problem definition to persisted artifacts."""

    def __init__(
        self,
        problem: ProblemSpec,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self.problem = problem
        self.config = config or PipelineConfig()
        self.domain_: Optional[StateSpace] = None
        self.learner_: Optional[OASIS] = None
        self.artifacts_: Optional[PipelineArtifacts] = None

    def _resolve_eval_mode(self, dim: int) -> str:
        mode = self.config.eval_mode.lower()
        if mode == "auto":
            return "grid" if dim <= 3 else "monte_carlo"
        return mode

    def _run_evaluation(
        self,
        classifier: SVMManifoldClassifier,
        domain: StateSpace,
        eval_oracle: SetInversionOracle,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
    ) -> Optional[EvaluationMetrics]:
        if not self.config.evaluate or self.config.eval_mode.lower() == "none":
            return None

        if X_test is not None:
            y_true = (
                np.asarray(y_test, dtype=int).ravel()
                if y_test is not None
                else np.atleast_1d(eval_oracle(X_test)).astype(int)
            )
            return evaluate_predictions(classifier=classifier, X_test=X_test, y_true=y_true)

        mode = self._resolve_eval_mode(domain.dim)
        if mode == "grid":
            return evaluate_on_grid(
                classifier=classifier,
                domain=domain,
                ground_truth_oracle=eval_oracle,
                resolution=self.config.eval_grid_resolution,
            )
        if mode == "monte_carlo":
            rng = np.random.default_rng(self.config.eval_seed)
            X_mc = domain.sample(self.config.eval_mc_samples, strategy="uniform", rng=rng)
            y_mc = np.atleast_1d(eval_oracle(X_mc)).astype(int)
            return evaluate_predictions(classifier=classifier, X_test=X_mc, y_true=y_mc)

        raise ValueError(
            f"Unknown eval_mode {self.config.eval_mode!r}; use 'auto', 'grid', 'monte_carlo', or 'none'."
        )

    def _run_visualization(
        self,
        result: OASISResult,
        domain: StateSpace,
        eval_oracle: SetInversionOracle,
        run_dir: Optional[Path],
    ) -> Optional[Path]:
        if not self.config.visualize or run_dir is None or domain.dim < 2:
            return None

        fig_path = run_dir / f"{_slugify(self.problem.name)}.png"
        if domain.dim == 2:
            xlabel = (
                self.problem.feature_names[0]
                if self.problem.feature_names and len(self.problem.feature_names) >= 2
                else "x1"
            )
            ylabel = (
                self.problem.feature_names[1]
                if self.problem.feature_names and len(self.problem.feature_names) >= 2
                else "x2"
            )
            fig = plot_2d_comparison(
                result=result,
                domain=domain,
                ground_truth_oracle=eval_oracle,
                resolution=self.config.plot_resolution,
                title=self.problem.name,
                xlabel=xlabel,
                ylabel=ylabel,
                save_path=fig_path,
            )
            plt.close(fig)
            return fig_path

        fig = plot_2d_slice(
            result=result,
            domain=domain,
            axes_indices=self.config.slice_axes,
            resolution=self.config.plot_resolution,
            title=f"{self.problem.name} ({domain.dim}D Slice)",
            save_path=fig_path,
        )
        plt.close(fig)
        return fig_path

    def run(
        self,
        X_init: Optional[np.ndarray] = None,
        y_init: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
    ) -> PipelineArtifacts:
        """Execute all pipeline stages end-to-end and return `PipelineArtifacts`."""
        # Stage 1: Build domain & oracles
        domain = self.problem.build_domain()
        train_oracle = self.problem.build_oracle()
        eval_oracle = self.problem.build_oracle()
        self.domain_ = domain

        # Stage 2: Active Learning Fit (Algorithm 2.1)
        learner = OASIS(domain=domain, oracle=train_oracle, config=self.config.oasis)
        result = learner.fit(X_init=X_init, y_init=y_init)
        self.learner_ = learner

        # Stage 3: Evaluation
        metrics = self._run_evaluation(
            classifier=result.classifier,
            domain=domain,
            eval_oracle=eval_oracle,
            X_test=X_test,
            y_test=y_test,
        )

        # Prepare export directory if requested
        run_dir: Optional[Path] = None
        if self.config.output_dir is not None:
            run_dir = Path(self.config.output_dir) / _slugify(self.problem.name)
            run_dir.mkdir(parents=True, exist_ok=True)

        # Stage 4: Visualization
        figure_path = self._run_visualization(
            result=result,
            domain=domain,
            eval_oracle=eval_oracle,
            run_dir=run_dir,
        )

        # Stage 5: Persistence & Artifact Export
        model_path: Optional[Path] = None
        samples_path: Optional[Path] = None
        report_path: Optional[Path] = None

        artifacts = PipelineArtifacts(
            problem_name=self.problem.name,
            domain=domain,
            result=result,
            metrics=metrics,
            run_dir=run_dir,
            figure_path=figure_path,
        )

        if run_dir is not None:
            if self.config.save_model:
                model_path = run_dir / "model.pkl"
                self.save_model(result.classifier, model_path, metadata={"problem_name": self.problem.name})
                artifacts.model_path = model_path

            if self.config.save_samples:
                samples_path = run_dir / "samples.npz"
                np.savez(
                    samples_path,
                    X_initial=result.X_initial,
                    y_initial=result.y_initial,
                    X_active=result.X_active,
                    y_active=result.y_active,
                )
                artifacts.samples_path = samples_path

            if self.config.save_report:
                report_path = run_dir / "report.json"
                artifacts.report_path = report_path
                report_path.write_text(
                    json.dumps(artifacts.to_summary_dict(), indent=2),
                    encoding="utf-8",
                )

        self.artifacts_ = artifacts
        return artifacts

    @staticmethod
    def save_model(
        classifier: SVMManifoldClassifier,
        path: Union[str, Path],
        metadata: Optional[Dict[str, object]] = None,
    ) -> Path:
        """Persist a fitted `SVMManifoldClassifier` to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"classifier": classifier, "metadata": metadata or {}}
        with out.open("wb") as f:
            pickle.dump(payload, f)
        return out

    @staticmethod
    def load_model(path: Union[str, Path]) -> SVMManifoldClassifier:
        """Reload a persisted `SVMManifoldClassifier` for fast offline inference."""
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, SVMManifoldClassifier):
            return payload
        return payload["classifier"]


def run_batch_pipeline(
    problems: Sequence[ProblemSpec],
    config: Optional[PipelineConfig] = None,
    configs_by_name: Optional[Dict[str, PipelineConfig]] = None,
    summary_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, PipelineArtifacts]:
    """Run a sequence of `ProblemSpec` instances through `OASISPipeline` and aggregate reports."""
    base_cfg = config or PipelineConfig()
    results: Dict[str, PipelineArtifacts] = {}
    summary_payload: Dict[str, object] = {}

    for spec in problems:
        cfg = (
            configs_by_name[spec.name]
            if (configs_by_name is not None and spec.name in configs_by_name)
            else base_cfg
        )
        pipe = OASISPipeline(problem=spec, config=cfg)
        art = pipe.run()
        results[spec.name] = art
        summary_payload[spec.name] = art.to_summary_dict()

    out_root = summary_dir or base_cfg.output_dir
    if out_root is not None:
        out_path = Path(out_root)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "batch_summary.json").write_text(
            json.dumps(summary_payload, indent=2),
            encoding="utf-8",
        )

    return results
