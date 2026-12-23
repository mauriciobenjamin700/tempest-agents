"""Tabular decision models: an ONNX export plus a manifest.

The team trains a scikit-learn or boosting model, exports it to ONNX and
describes it with a :class:`TabularManifest`; :class:`TabularDecisionModel`
checks the file digest, validates each request against the manifest and
answers with probabilities per label or a value, plus a typical-value
explanation.

Submodule import: ``from tempest_agents.decisions.tabular import
TabularDecisionModel`` (the names are also exported by
``tempest_agents.decisions``). Loading and running a model needs the extra
``decision-tabular``; writing an embedded manifest needs ``onnx``, in the
same extra.

Names load on first access (PEP 562) through :func:`__getattr__`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tempest_agents._lazy import load_lazy_attribute

if TYPE_CHECKING:
    from tempest_agents.decisions.tabular.manifest import (
        MANIFEST_METADATA_KEY as MANIFEST_METADATA_KEY,
    )
    from tempest_agents.decisions.tabular.manifest import FeatureSpec as FeatureSpec
    from tempest_agents.decisions.tabular.manifest import FeatureType as FeatureType
    from tempest_agents.decisions.tabular.manifest import FeatureValue as FeatureValue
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

_LAZY_ATTRIBUTES: dict[str, str] = {
    "FeatureSpec": "tempest_agents.decisions.tabular.manifest",
    "FeatureType": "tempest_agents.decisions.tabular.manifest",
    "FeatureValue": "tempest_agents.decisions.tabular.manifest",
    "MANIFEST_METADATA_KEY": "tempest_agents.decisions.tabular.manifest",
    "TabularDecisionModel": "tempest_agents.decisions.tabular.model",
    "TabularManifest": "tempest_agents.decisions.tabular.manifest",
    "decision_model_sha256": "tempest_agents.decisions.tabular.manifest",
    "write_decision_manifest": "tempest_agents.decisions.tabular.manifest",
}
"""Exported name → submodule that defines it, for :func:`__getattr__`."""

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        """Import an exported name on first access and cache it.

        Defined only when not type checking, so a misspelled name stays an
        error in the consumer's checker.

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
    "MANIFEST_METADATA_KEY",
    "FeatureSpec",
    "FeatureType",
    "FeatureValue",
    "TabularDecisionModel",
    "TabularManifest",
    "decision_model_sha256",
    "write_decision_manifest",
]
