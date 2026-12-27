"""OASIS: Optimization-based Active learning framework for Set Inversion with SVM.

Public API exports from each single-responsibility module.
"""

from .active_learner import IterationRecord, OASIS, OASISResult, solve_set_inversion
from .classifier import SVMManifoldClassifier
from .config import KernelConfig, OASISConfig, OptimizerConfig, SamplingStrategy
from .domain import BoxDomain, ConstrainedDomain, StateSpace
from .kernels import (
    BaseKernel,
    CustomKernel,
    GRBFKernel,
    LaplacianKernel,
    Matern32Kernel,
    Matern52Kernel,
    PolynomialKernel,
    build_kernel,
)
from .manifold_optimizer import ManifoldProjector, ProjectionResult
from .metrics import EvaluationMetrics, evaluate_on_grid, evaluate_predictions
from .oracle import SetInversionOracle
from .pipeline import (
    OASISPipeline,
    PipelineArtifacts,
    PipelineConfig,
    ProblemSpec,
    run_batch_pipeline,
)
from .target_set import (
    BallTargetSet,
    BoxTargetSet,
    ComplementTargetSet,
    IntersectionTargetSet,
    PredicateTargetSet,
    TargetSet,
    UnionTargetSet,
)
from .visualization import plot_2d_comparison, plot_2d_slice

__all__ = [
    # Core Active Learner
    "OASIS",
    "OASISResult",
    "IterationRecord",
    "solve_set_inversion",
    # Configurations
    "OASISConfig",
    "KernelConfig",
    "OptimizerConfig",
    "SamplingStrategy",
    # Domains (Omega)
    "StateSpace",
    "BoxDomain",
    "ConstrainedDomain",
    # Target Sets (U) & Oracle (phi)
    "TargetSet",
    "BoxTargetSet",
    "BallTargetSet",
    "PredicateTargetSet",
    "UnionTargetSet",
    "IntersectionTargetSet",
    "ComplementTargetSet",
    "SetInversionOracle",
    # Kernels, Classifier (psi_n), & SQP Projector
    "BaseKernel",
    "GRBFKernel",
    "PolynomialKernel",
    "Matern32Kernel",
    "Matern52Kernel",
    "LaplacianKernel",
    "CustomKernel",
    "build_kernel",
    "SVMManifoldClassifier",
    "ManifoldProjector",
    "ProjectionResult",
    # Evaluation & Visualization
    "EvaluationMetrics",
    "evaluate_predictions",
    "evaluate_on_grid",
    "plot_2d_comparison",
    "plot_2d_slice",
    # End-to-End Pipeline
    "ProblemSpec",
    "PipelineConfig",
    "PipelineArtifacts",
    "OASISPipeline",
    "run_batch_pipeline",
]
