from simopus.sdk.estimator.models.umd.composition import evaluate_composition
from simopus.sdk.estimator.results.performance_result import PerformanceResult


def _recording_resolver(calls):
    def resolve(node_id):
        calls.append(node_id)
        return PerformanceResult(0.1, energy_mj=0.3, source="silicon")

    return resolve


def test_repeat_evaluates_its_child_once_and_adds_it_per_layer():
    calls = []
    layer = ["sum", ["node", "attn"], ["node", "mlp"]]

    result = evaluate_composition(
        ["repeat", "layers", layer],
        env={},
        layer_repeat={"layers": 61},
        resolve_node=_recording_resolver(calls),
    )

    assert calls == ["attn", "mlp"]
    one_layer = PerformanceResult(0.1, energy_mj=0.3) + PerformanceResult(
        0.1, energy_mj=0.3
    )
    expected = PerformanceResult(0.0)
    for _ in range(61):
        expected += one_layer
    assert float(result) == float(expected)
    assert result.energy_mj == expected.energy_mj
    assert result.source == "silicon"


def test_repeat_of_zero_layers_resolves_nothing():
    calls = []

    result = evaluate_composition(
        ["repeat", "layers", ["node", "attn"]],
        env={},
        layer_repeat={"layers": 0},
        resolve_node=_recording_resolver(calls),
    )

    assert calls == []
    assert float(result) == 0.0
