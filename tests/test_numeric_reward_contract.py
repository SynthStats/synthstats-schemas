"""The numeric scorer's reward contract is enforced at its schema boundary."""

import json
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
from pydantic import Field, ValidationError, model_serializer
from test_stock_admission_contract import CONTEXT as STOCK_CONTEXT
from test_stock_admission_contract import _refused as stock_refused
from test_stock_admission_contract import _scored as stock_scored

from synthstats_schemas import RewardArtifact

FIXTURES = Path(__file__).parent / "fixtures"
CONTEXT = {"expected_contract": "synthstats.harbor.numeric_admission.v1"}


@pytest.mark.parametrize("kind", ["score", "refusal"])
def test_retained_numeric_records_validate(kind):
    artifact = json.loads((FIXTURES / f"pymc_numeric_{kind}_train.json").read_text())
    RewardArtifact.model_validate(artifact, context=CONTEXT)


def test_score_cannot_pass_more_layers_than_exist():
    artifact = json.loads((FIXTURES / "pymc_numeric_score_train.json").read_text())
    artifact["metrics"].update(passed_layers=100, total_layers=1)
    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, context=CONTEXT)


def test_numeric_score_cannot_disagree_with_reward():
    artifact = json.loads((FIXTURES / "pymc_numeric_score_train.json").read_text())
    artifact["reward"] = -123.0
    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, context=CONTEXT)


@pytest.mark.parametrize(
    ("kind", "path", "value"),
    [
        ("score", ("provenance", "admission_contract"), None),
        ("score", ("provenance", "profile"), "other"),
        ("score", ("metrics", "baseline_score"), True),
        ("score", ("metrics", "holdout_elpd"), None),
        ("score", ("reward_transform", "authoritative"), False),
        ("score", ("reward_transform", "authoritative"), 1),
        ("score", ("reward_transform", "baseline_score"), 999.0),
        ("score", ("scalarization", "weights"), {"holdout_elpd": 2.0}),
        ("score", ("reward_components", 0, "weight"), 2.0),
        ("score", ("reward_components", 0, "log_contribution"), 99.0),
        ("refusal", ("reward",), 1.0),
        ("refusal", ("reward_transform", "authoritative"), False),
        ("refusal", ("reward_transform", "authoritative"), 1),
        ("refusal", ("reward_components", 0, "weight"), 2.0),
    ],
)
def test_numeric_records_reject_contradictory_envelope(kind, path, value):
    artifact = json.loads((FIXTURES / f"pymc_numeric_{kind}_train.json").read_text())
    parent = artifact
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = value
    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, context=CONTEXT)


def test_refusal_gate_copies_cannot_contradict_each_other():
    artifact = json.loads((FIXTURES / "pymc_numeric_refusal_train.json").read_text())
    gate = {
        "name": "min_predictive_scale", "applicable": None, "assessed": False,
        "passed": None, "status": "unassessed", "data_std": None,
        "min_pred_std": None, "threshold": None, "detail": "density_gate_status=unassessed",
    }
    for diagnostics in (artifact["diagnostics"], artifact["reward_components"][0]["diagnostics"]):
        diagnostics.update(
            density_gates=[gate.copy()], density_gate_applicable=None,
            density_gate_assessed=False, density_gate_passed=None,
            density_gate_status="unassessed", density_gate_threshold=1.0,
        )
    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, context=CONTEXT)


def test_retained_numeric_compilation_refusal_validates():
    artifact = json.loads((FIXTURES / "compilation_refusal_train.json").read_text())
    RewardArtifact.model_validate(artifact, context=CONTEXT)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("provenance", "verifier"), "other"),
        (("reward_transform", "authoritative"), 1),
        (("reward_transform", "pass_log_reward"), 1.0),
        (("reward",), 1.0),
        (("reward_components", 0, "weight"), 2.0),
        (("reward_components", 0, "diagnostics", "failure_reason"), "different"),
        (("scalarization", "weights"), {"compilation_cascade": 2.0}),
    ],
)
def test_compilation_refusal_rejects_contradictory_envelope(path, value):
    artifact = json.loads((FIXTURES / "compilation_refusal_train.json").read_text())
    parent = artifact
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = value
    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, context=CONTEXT)


def _validate_as(form, payload, context):
    if form == "instance":
        built = RewardArtifact.model_validate(payload)
        return RewardArtifact.model_validate(built, context=context)
    if form == "attributes":
        return RewardArtifact.model_validate(
            SimpleNamespace(**payload), from_attributes=True, context=context
        )
    if form == "mapping":
        return RewardArtifact.model_validate(
            MappingProxyType(payload), strict=False, context=context
        )
    return RewardArtifact.model_validate(payload, context=context)


def _fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def _compilation_refusal():
    # Only a dict input has its components summary filled in.
    payload = _fixture("compilation_refusal_train")
    return {**payload, "components": {c["name"]: c["value"] for c in payload["reward_components"]}}


VALID_RECORDS = {
    "numeric-score": (lambda: _fixture("pymc_numeric_score_train"), CONTEXT),
    "numeric-refusal": (lambda: _fixture("pymc_numeric_refusal_train"), CONTEXT),
    "compilation-refusal": (_compilation_refusal, CONTEXT),
    "stock-score": (stock_scored, STOCK_CONTEXT),
    "stock-refusal": (stock_refused, STOCK_CONTEXT),
}


@pytest.mark.parametrize("record", list(VALID_RECORDS))
@pytest.mark.parametrize("form", ["dict", "instance", "attributes", "mapping"])
def test_expected_contract_accepts_a_valid_record_in_every_input_form(record, form):
    build, context = VALID_RECORDS[record]
    artifact = build()

    assert _validate_as(form, artifact, context).reward == artifact["reward"]


@pytest.mark.parametrize("form", ["dict", "instance", "attributes", "mapping"])
def test_expected_contract_binds_every_input_form(form):
    # Without a declared contract the row passes the general envelope, so an
    # instance can be built; the caller's expectation must still refuse it.
    artifact = json.loads((FIXTURES / "pymc_numeric_score_train.json").read_text())
    del artifact["provenance"]["admission_contract"]
    artifact["reward"] = -123.0

    with pytest.raises(ValidationError):
        _validate_as(form, artifact, CONTEXT)


@pytest.mark.parametrize("form", ["attributes", "mapping"])
def test_declared_contract_binds_attribute_and_mapping_inputs(form):
    artifact = json.loads((FIXTURES / "pymc_numeric_score_train.json").read_text())
    artifact["reward"] = -123.0

    with pytest.raises(ValidationError):
        _validate_as(form, artifact, None)


@pytest.mark.parametrize("binding", ["declared", "expected", "both"])
def test_compilation_refusal_without_a_disposition_is_refused(binding):
    artifact = json.loads((FIXTURES / "compilation_refusal_train.json").read_text())
    del artifact["diagnostics"]["disposition"]
    artifact["reward"] = -123.0
    artifact["reward_transform"] = {"authoritative": False}
    if binding == "expected":
        del artifact["provenance"]["admission_contract"]

    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(
            artifact, context=None if binding == "declared" else CONTEXT
        )


def _declared_but_broken(name):
    artifact = _fixture(name)
    artifact["reward"] = -123.0
    if name == "compilation_refusal_train":
        del artifact["diagnostics"]["disposition"]
        artifact["reward_transform"] = {"authoritative": False}
    return artifact


@pytest.mark.parametrize("key", ["provenance", "diagnostics"])
@pytest.mark.parametrize("name", ["pymc_numeric_score_train", "compilation_refusal_train"])
def test_a_declaration_inside_a_nested_mapping_binds(name, key):
    artifact = _declared_but_broken(name)
    artifact[key] = MappingProxyType(artifact[key])

    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, strict=False)


@pytest.mark.parametrize("context", [None, CONTEXT], ids=["declared", "expected"])
@pytest.mark.parametrize("key", ["provenance", "diagnostics"])
@pytest.mark.parametrize("name", ["pymc_numeric_score_train", "compilation_refusal_train"])
def test_a_valid_record_with_a_nested_mapping_is_accepted(name, key, context):
    artifact = _fixture(name)
    artifact[key] = MappingProxyType(artifact[key])

    record = RewardArtifact.model_validate(artifact, strict=False, context=context)

    assert record.reward == artifact["reward"]


@pytest.mark.parametrize("key", ["provenance", "diagnostics"])
def test_a_nested_mapping_does_not_waive_a_required_key(key):
    artifact = _fixture("pymc_numeric_score_train")
    del artifact["schema_version"]
    artifact[key] = MappingProxyType(artifact[key])

    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, strict=False, context=CONTEXT)


class _SourceHidden(RewardArtifact):
    reward_source: str = Field(exclude=True)


class _WireText(RewardArtifact):
    @model_serializer
    def serialize(self):
        return "opaque"


@pytest.mark.parametrize("subclass", [_SourceHidden, _WireText])
def test_a_subclass_serializer_cannot_hide_a_record_from_the_contract(subclass):
    record = subclass.model_validate(
        {
            "reward_source": "validation.pymc_elpd",
            "evidence_kind": "verifier",
            "truth_owner": "verifier",
            "producer": "ppl_synth_data.harbor.pymc_verifier",
            "training_log_reward": 99.0,
            "reward": -123.0,
            "reward_transform": {},
            "diagnostics": {"disposition": "scored"},
        }
    )

    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(record, context=CONTEXT)


class _TypedOnly(RewardArtifact):
    components: dict[str, float | None] = Field(default_factory=dict, exclude=True)


def test_an_instance_that_excludes_the_components_summary_is_accepted():
    record = _TypedOnly.model_validate(_fixture("pymc_numeric_score_train"))

    assert RewardArtifact.model_validate(record, context=CONTEXT).reward == record.reward


class _Labelled(RewardArtifact):
    metadata_tag: str = "note"


def test_an_instance_of_a_subclass_that_adds_a_field_is_accepted():
    record = _Labelled.model_validate(_fixture("pymc_numeric_score_train"))

    assert RewardArtifact.model_validate(record, context=CONTEXT).reward == record.reward


def test_an_instance_without_a_contract_is_not_reserialized():
    record = RewardArtifact(
        reward_source="validation.pymc_elpd",
        evidence_kind="verifier",
        truth_owner="verifier",
        producer="ppl_synth_data.harbor.pymc_verifier",
        training_log_reward=0.0,
        reward_transform={},
    )
    record.metrics["unexpected"] = object()

    assert RewardArtifact.model_validate(record).reward_source == "validation.pymc_elpd"


def _cyclic_mapping():
    inner: dict = {}
    proxy = MappingProxyType(inner)
    inner["self"] = proxy
    return proxy


def _deep_mapping():
    value: object = {}
    for _ in range(1200):
        value = MappingProxyType({"next": value})
    return value


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "lax"])
@pytest.mark.parametrize("build", [_cyclic_mapping, _deep_mapping], ids=["cyclic", "deep"])
def test_an_unreadable_mapping_is_refused_with_a_validation_error(build, strict):
    artifact = _fixture("pymc_numeric_score_train")
    artifact["provenance"] = build()

    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, strict=strict, context=CONTEXT)


@pytest.mark.parametrize("wrap", [dict, MappingProxyType], ids=["dict", "proxy"])
def test_a_mapping_inside_diagnostics_is_judged_alike_however_it_is_held(wrap):
    artifact = _fixture("compilation_refusal_train")
    inner = {**artifact["diagnostics"], "extra": MappingProxyType({"x": 1})}
    artifact["diagnostics"] = wrap(inner)

    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(artifact, strict=False, context=CONTEXT)


def test_an_instance_without_a_provenance_mapping_is_not_an_error():
    record = RewardArtifact.model_validate(_fixture("pymc_numeric_score_train"))
    stripped = record.model_copy(update={"provenance": None})

    assert RewardArtifact.model_validate(stripped).reward == record.reward
    with pytest.raises(ValidationError):
        RewardArtifact.model_validate(stripped, context=CONTEXT)
