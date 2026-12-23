"""Decision models: typed questions in, probabilities out.

One contract, :class:`DecisionModel`, over every kind of model that decides
instead of writing: it reads a state, answers named questions and returns
numbers a program can put a threshold on. Requests and responses follow the
``system-one`` JSON shared by the decision model cards on Hugging Face.

Submodule import: ``from tempest_agents.decisions import DecisionRequest``.
Imports with no optional extra.

Names load on first access (PEP 562) through :func:`__getattr__`, so
importing this package does not import every submodule it re-exports.
Type checkers read the names from the ``TYPE_CHECKING`` block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tempest_agents._lazy import load_lazy_attribute

if TYPE_CHECKING:
    from tempest_agents.decisions.agent import DEFAULT_AUDIENCE as DEFAULT_AUDIENCE
    from tempest_agents.decisions.agent import (
        build_explanation_prompt as build_explanation_prompt,
    )
    from tempest_agents.decisions.agent import decision_tool as decision_tool
    from tempest_agents.decisions.agent import explain_decision as explain_decision
    from tempest_agents.decisions.errors import (
        DecisionBackendError as DecisionBackendError,
    )
    from tempest_agents.decisions.evaluation import CalibrationBin as CalibrationBin
    from tempest_agents.decisions.evaluation import (
        ClassificationEvaluation as ClassificationEvaluation,
    )
    from tempest_agents.decisions.evaluation import Evaluation as Evaluation
    from tempest_agents.decisions.evaluation import EvaluationError as EvaluationError
    from tempest_agents.decisions.evaluation import LabeledDecision as LabeledDecision
    from tempest_agents.decisions.evaluation import (
        MultiLabelEvaluation as MultiLabelEvaluation,
    )
    from tempest_agents.decisions.evaluation import (
        RegressionEvaluation as RegressionEvaluation,
    )
    from tempest_agents.decisions.evaluation import ScoreEvaluation as ScoreEvaluation
    from tempest_agents.decisions.evaluation import (
        evaluate_decisions as evaluate_decisions,
    )
    from tempest_agents.decisions.http import (
        SystemOneHTTPDecisionModel as SystemOneHTTPDecisionModel,
    )
    from tempest_agents.decisions.judge import JudgeCallable as JudgeCallable
    from tempest_agents.decisions.judge import JudgeDecisionModel as JudgeDecisionModel
    from tempest_agents.decisions.judge import SystemOneCallable as SystemOneCallable
    from tempest_agents.decisions.judge import SystemOneJudge as SystemOneJudge
    from tempest_agents.decisions.local import (
        TransformersDecisionModel as TransformersDecisionModel,
    )
    from tempest_agents.decisions.policy import DecisionPolicy as DecisionPolicy
    from tempest_agents.decisions.policy import QuestionPolicy as QuestionPolicy
    from tempest_agents.decisions.policy import Verdict as Verdict
    from tempest_agents.decisions.protocols import DecisionModel as DecisionModel
    from tempest_agents.decisions.schemas import Answer as Answer
    from tempest_agents.decisions.schemas import ChoiceAnswer as ChoiceAnswer
    from tempest_agents.decisions.schemas import ChoiceQuestion as ChoiceQuestion
    from tempest_agents.decisions.schemas import (
        DecisionExplanation as DecisionExplanation,
    )
    from tempest_agents.decisions.schemas import DecisionRequest as DecisionRequest
    from tempest_agents.decisions.schemas import DecisionResponse as DecisionResponse
    from tempest_agents.decisions.schemas import DecisionUsage as DecisionUsage
    from tempest_agents.decisions.schemas import FeatureEffect as FeatureEffect
    from tempest_agents.decisions.schemas import NoulAnswer as NoulAnswer
    from tempest_agents.decisions.schemas import NoulCriteria as NoulCriteria
    from tempest_agents.decisions.schemas import NoulQuestion as NoulQuestion
    from tempest_agents.decisions.schemas import NumberAnswer as NumberAnswer
    from tempest_agents.decisions.schemas import NumberQuestion as NumberQuestion
    from tempest_agents.decisions.schemas import Question as Question
    from tempest_agents.decisions.schemas import ScoreAnswer as ScoreAnswer
    from tempest_agents.decisions.schemas import ScoreQuestion as ScoreQuestion
    from tempest_agents.decisions.tabular.manifest import (
        MANIFEST_METADATA_KEY as MANIFEST_METADATA_KEY,
    )
    from tempest_agents.decisions.tabular.manifest import FeatureSpec as FeatureSpec
    from tempest_agents.decisions.tabular.manifest import (
        TabularManifest as TabularManifest,
    )
    from tempest_agents.decisions.tabular.manifest import (
        decision_model_sha256 as decision_model_sha256,
    )
    from tempest_agents.decisions.tabular.manifest import (
        write_decision_manifest as write_decision_manifest,
    )
    from tempest_agents.decisions.tabular.model import (
        TabularDecisionModel as TabularDecisionModel,
    )
    from tempest_agents.decisions.vision import (
        DetectionDecisionModel as DetectionDecisionModel,
    )
    from tempest_agents.decisions.vision import DetectionQuestion as DetectionQuestion
    from tempest_agents.decisions.vision import (
        VisionDecisionModel as VisionDecisionModel,
    )

_LAZY_ATTRIBUTES: dict[str, str] = {
    "DEFAULT_AUDIENCE": "tempest_agents.decisions.agent",
    "build_explanation_prompt": "tempest_agents.decisions.agent",
    "decision_tool": "tempest_agents.decisions.agent",
    "explain_decision": "tempest_agents.decisions.agent",
    "CalibrationBin": "tempest_agents.decisions.evaluation",
    "ClassificationEvaluation": "tempest_agents.decisions.evaluation",
    "Evaluation": "tempest_agents.decisions.evaluation",
    "EvaluationError": "tempest_agents.decisions.evaluation",
    "LabeledDecision": "tempest_agents.decisions.evaluation",
    "MultiLabelEvaluation": "tempest_agents.decisions.evaluation",
    "RegressionEvaluation": "tempest_agents.decisions.evaluation",
    "ScoreEvaluation": "tempest_agents.decisions.evaluation",
    "evaluate_decisions": "tempest_agents.decisions.evaluation",
    "Answer": "tempest_agents.decisions.schemas",
    "ChoiceAnswer": "tempest_agents.decisions.schemas",
    "ChoiceQuestion": "tempest_agents.decisions.schemas",
    "DecisionBackendError": "tempest_agents.decisions.errors",
    "DecisionExplanation": "tempest_agents.decisions.schemas",
    "DecisionModel": "tempest_agents.decisions.protocols",
    "DecisionPolicy": "tempest_agents.decisions.policy",
    "DecisionRequest": "tempest_agents.decisions.schemas",
    "DecisionResponse": "tempest_agents.decisions.schemas",
    "DecisionUsage": "tempest_agents.decisions.schemas",
    "DetectionDecisionModel": "tempest_agents.decisions.vision",
    "DetectionQuestion": "tempest_agents.decisions.vision",
    "FeatureEffect": "tempest_agents.decisions.schemas",
    "JudgeCallable": "tempest_agents.decisions.judge",
    "JudgeDecisionModel": "tempest_agents.decisions.judge",
    "NoulAnswer": "tempest_agents.decisions.schemas",
    "NoulCriteria": "tempest_agents.decisions.schemas",
    "NoulQuestion": "tempest_agents.decisions.schemas",
    "NumberAnswer": "tempest_agents.decisions.schemas",
    "NumberQuestion": "tempest_agents.decisions.schemas",
    "Question": "tempest_agents.decisions.schemas",
    "QuestionPolicy": "tempest_agents.decisions.policy",
    "ScoreAnswer": "tempest_agents.decisions.schemas",
    "ScoreQuestion": "tempest_agents.decisions.schemas",
    "SystemOneCallable": "tempest_agents.decisions.judge",
    "SystemOneHTTPDecisionModel": "tempest_agents.decisions.http",
    "SystemOneJudge": "tempest_agents.decisions.judge",
    "FeatureSpec": "tempest_agents.decisions.tabular.manifest",
    "MANIFEST_METADATA_KEY": "tempest_agents.decisions.tabular.manifest",
    "TabularDecisionModel": "tempest_agents.decisions.tabular.model",
    "TabularManifest": "tempest_agents.decisions.tabular.manifest",
    "TransformersDecisionModel": "tempest_agents.decisions.local",
    "Verdict": "tempest_agents.decisions.policy",
    "VisionDecisionModel": "tempest_agents.decisions.vision",
    "decision_model_sha256": "tempest_agents.decisions.tabular.manifest",
    "write_decision_manifest": "tempest_agents.decisions.tabular.manifest",
}
"""Exported name → submodule that defines it, for :func:`__getattr__`."""

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        """Import an exported name on first access and cache it.

        Defined only when not type checking: a module-level ``__getattr__``
        makes a checker type **every** unknown attribute as ``Any``, so a
        misspelled name would stop being an error in the consumer's code.
        Checkers read the names from the ``TYPE_CHECKING`` block instead.

        Args:
            name (str): The attribute being looked up.

        Returns:
            Any: The object the defining submodule exports under ``name``,
            or the submodule itself.

        Raises:
            AttributeError: When ``name`` is neither exported nor a
                submodule.
        """
        return load_lazy_attribute(__name__, name, _LAZY_ATTRIBUTES, globals())


def __dir__() -> list[str]:
    """List the exported names, loaded or not.

    Returns:
        list[str]: :data:`__all__` plus the module's own globals.
    """
    return sorted({*globals(), *__all__})


__all__: list[str] = [
    "DEFAULT_AUDIENCE",
    "MANIFEST_METADATA_KEY",
    "Answer",
    "CalibrationBin",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "ClassificationEvaluation",
    "DecisionBackendError",
    "DecisionExplanation",
    "DecisionModel",
    "DecisionPolicy",
    "DecisionRequest",
    "DecisionResponse",
    "DecisionUsage",
    "DetectionDecisionModel",
    "DetectionQuestion",
    "Evaluation",
    "EvaluationError",
    "FeatureEffect",
    "FeatureSpec",
    "JudgeCallable",
    "JudgeDecisionModel",
    "LabeledDecision",
    "MultiLabelEvaluation",
    "NoulAnswer",
    "NoulCriteria",
    "NoulQuestion",
    "NumberAnswer",
    "NumberQuestion",
    "Question",
    "QuestionPolicy",
    "RegressionEvaluation",
    "ScoreAnswer",
    "ScoreEvaluation",
    "ScoreQuestion",
    "SystemOneCallable",
    "SystemOneHTTPDecisionModel",
    "SystemOneJudge",
    "TabularDecisionModel",
    "TabularManifest",
    "TransformersDecisionModel",
    "Verdict",
    "VisionDecisionModel",
    "build_explanation_prompt",
    "decision_model_sha256",
    "decision_tool",
    "evaluate_decisions",
    "explain_decision",
    "write_decision_manifest",
]
