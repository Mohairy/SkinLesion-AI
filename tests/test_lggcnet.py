import pytest
import torch

from src.models.lggcnet import GraphAttention, LGGCAttention, LGGCNet, build_lggcnet


def count(model):
    return sum(p.numel() for p in model.parameters())


def count_like_keras(model):
    """Keras also counts the running mean and variance of BatchNorm."""
    running = sum(b.numel() for name, b in model.named_buffers() if "running" in name)
    return count(model) + running


def test_parameter_count_is_the_same_as_in_the_paper():
    # Paper, Table 4: 0.812 million with attention and 0.358 million without
    model = LGGCNet(num_classes=1)
    attention = sum(count(m) for m in model.modules() if isinstance(m, LGGCAttention))
    assert round(count_like_keras(model) / 1e6, 3) == 0.812
    assert round((count_like_keras(model) - attention) / 1e6, 3) == 0.358


@pytest.mark.parametrize("experiment", ["e1", "e2"])
def test_output_shape_and_gradients(experiment):
    model = build_lggcnet(experiment)
    scores = model(torch.rand(2, 3, 64, 64))
    assert scores.shape == (2, 2)
    scores.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_attention_keeps_the_shape():
    x = torch.rand(2, 32, 28, 28)
    assert LGGCAttention(32)(x).shape == x.shape


def test_graph_attention_follows_the_formula():
    graph = GraphAttention(8, reduction=1)
    x = torch.rand(2, 8, 6, 6)
    nodes = x.flatten(2).transpose(1, 2)
    q, k, v = graph.query(nodes), graph.key(nodes), graph.value(nodes)
    expected = torch.softmax(q @ k.transpose(1, 2) / 8 ** 0.5, dim=-1) @ v
    expected = expected.transpose(1, 2).reshape(2, 8, 6, 6)
    assert torch.allclose(graph(x), expected, atol=1e-5)


def test_e2_is_e1_without_graph_and_with_the_same_start_weights():
    torch.manual_seed(42)
    e1 = build_lggcnet("e1").state_dict()
    torch.manual_seed(42)
    e2 = build_lggcnet("e2").state_dict()
    assert {name for name in e1 if name not in e2} == {name for name in e1 if ".graph." in name}
    assert all(torch.equal(e1[name], e2[name]) for name in e2)


def test_unknown_experiment_is_refused():
    with pytest.raises(ValueError):
        build_lggcnet("e3")
