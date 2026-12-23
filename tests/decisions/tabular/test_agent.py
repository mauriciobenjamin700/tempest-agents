"""A real tabular model delivered to an agent: tool schema, result and prompt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tempest_common.errors import InvalidInputError

from tempest_agents.agents import AgentContext, AgentToolError
from tempest_agents.decisions import (
    ChoiceAnswer,
    DecisionPolicy,
    DecisionRequest,
    NoulQuestion,
    Question,
    QuestionPolicy,
    TabularDecisionModel,
    build_explanation_prompt,
    decision_tool,
)
from tests.decisions.tabular.conftest import ExportedModel


def _model(exported: ExportedModel, directory: Path) -> TabularDecisionModel:
    return TabularDecisionModel.load(exported.copy_to(directory))


def test_tool_parameters_are_the_feature_schema(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = _model(stock_classifier, tmp_path)

    tool = decision_tool(model, name="stock", description="Predict the stock trend.")

    assert tool.parameters == model.manifest.features_schema()


def test_tabular_questions_must_match_the_manifest(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = _model(stock_classifier, tmp_path)
    other: dict[str, Question] = {"stock_trend": NoulQuestion(instructions="Down?")}

    with pytest.raises(InvalidInputError):
        decision_tool(model, name="stock", description="d", questions=other)


async def test_tool_result_carries_the_features_effects(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = _model(stock_classifier, tmp_path)
    tool = decision_tool(
        model,
        name="stock",
        description="d",
        policy=DecisionPolicy(
            questions={"stock_trend": QuestionPolicy(review_margin=0.05)}
        ),
    )
    row = stock_classifier.rows[0]

    result = await tool.invoke(dict(row), AgentContext())

    entry = json.loads(result.text)["stock_trend"]
    expected = await model.predict(dict(row))
    assert isinstance(expected, ChoiceAnswer)
    assert entry["answer"]["choice"] == expected.choice
    assert entry["verdict"]["outcomes"] == [expected.choice]
    assert expected.explanation is not None
    assert [effect["feature"] for effect in entry["explanation"]["effects"]] == [
        effect.feature for effect in expected.explanation.effects
    ]


async def test_a_missing_feature_is_a_tool_error_naming_it(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    tool = decision_tool(_model(stock_classifier, tmp_path), name="s", description="d")
    row = dict(stock_classifier.rows[0])
    del row["stock_level"]

    with pytest.raises(AgentToolError) as caught:
        await tool.invoke(row, AgentContext())

    detail = json.loads(str(caught.value))
    assert detail["code"] == "DECISION_FEATURE_MISSING"
    assert "stock_level" in detail["message"]


async def test_prompt_renders_the_real_explanation(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = _model(stock_classifier, tmp_path)
    request = DecisionRequest(
        state=dict(stock_classifier.rows[0]),
        questions={model.manifest.question: model.manifest.to_question()},
    )
    response = await model.decide(request)
    answer = response.answers["stock_trend"]
    assert isinstance(answer, ChoiceAnswer)
    assert answer.explanation is not None

    text = "\n".join(
        message["content"]
        for message in build_explanation_prompt(
            request, response, features=model.manifest.features
        )
    )

    for probability in answer.probabilities.values():
        assert f"{probability * 100:.1f}%" in text
    for effect in answer.explanation.effects:
        assert f"{effect.delta * 100:+.1f} p.p." in text
    assert "Units on the shelf" in text
