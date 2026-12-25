"""The checks from the Lab 1 report."""
import pytest
import torch

from common.data import load_shakespeare, noisy_1d
from common.utils import Logger, set_seed
from ml import predictions
from ml.attention import attention
from ml.config import ModelConfig, TrainConfig
from ml.generate import generate
from ml.kernel import LearnedKernelSmoother, kernel_smoother
from ml.tokenizer import BPETokenizer, CharTokenizer
from ml.train import evaluate, train
from ml.transformer import Transformer

SMALL = dict(vocab_size=50, context=32, n_layers=2, d_model=64, n_heads=4)


def small_model(**changes):
    set_seed(0)
    return Transformer(ModelConfig(**{**SMALL, **changes})).eval()


def random_ids(batch, length, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, SMALL["vocab_size"], (batch, length), generator=generator)


# Part A

def test_part_a_shapes():
    x, y = noisy_1d(torch.sin, 30, 0.1)
    prediction, weights = kernel_smoother(torch.linspace(0, 5, 7), x, y, 0.5)
    assert prediction.shape == (7,)
    assert weights.shape == (7, 30)


def test_part_a_wide_kernel_matches_your_prediction():
    x, y = noisy_1d(torch.sin, 30, 0.1)
    prediction, _ = kernel_smoother(torch.linspace(0, 5, 7), x, y, 1e4)
    expected = torch.as_tensor(predictions.wide_kernel_limit(y), dtype=y.dtype).expand(7)
    torch.testing.assert_close(prediction, expected, atol=1e-3, rtol=1e-3)


def test_part_a_fit_changes_the_parameters():
    x, y = noisy_1d(torch.sin, 30, 0.1)
    model = LearnedKernelSmoother()
    before = [p.detach().clone() for p in model.parameters()]
    model.fit(x, y)
    assert before, "the model has no learned parameters"
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


# Part B

def test_part_b_char_round_trip():
    text = load_shakespeare()
    tokenizer = CharTokenizer(text)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_part_b_bpe_round_trip_and_size():
    text = load_shakespeare()[:20_000]
    tokenizer = BPETokenizer(text, 300)
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert tokenizer.vocab_size == 300
    assert max(ids) < 300
    assert len(ids) < len(text)


# Part C

@pytest.mark.parametrize("causal", [False, True])
def test_part_c_attention_matches_pytorch(causal):
    set_seed(0)
    q, k, v = (torch.randn(2, 4, 10, 16) for _ in range(3))
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
    torch.testing.assert_close(attention(q, k, v, causal), expected, atol=1e-5, rtol=1e-4)


def test_part_c_untrained_loss_matches_your_prediction():
    loss = evaluate(small_model(), random_ids(1, 5000)[0])
    assert loss == pytest.approx(predictions.untrained_loss(SMALL["vocab_size"]), rel=0.1)


def test_part_c_later_token_does_not_change_earlier_outputs():
    model, ids = small_model(), random_ids(2, 20)
    changed = ids.clone()
    changed[:, 12] = (changed[:, 12] + 1) % SMALL["vocab_size"]
    with torch.no_grad():
        a, b = model(ids)[0], model(changed)[0]
    torch.testing.assert_close(a[:, :12], b[:, :12], atol=1e-5, rtol=1e-4)
    assert not torch.allclose(a[:, 12:], b[:, 12:]), "the changed token has no effect"


def test_part_c_model_memorizes_one_batch():
    model = small_model()
    ids = random_ids(1, SMALL["context"] + 1)[0]
    logger = Logger(quiet=True)
    train(model, ids, ids, TrainConfig(steps=300, batch=4, lr=1e-3, eval_every=100), logger)
    assert logger.series("val_loss")[1][-1] < 0.1


# Part D

def test_part_d_cache_does_not_change_the_tokens():
    model, prompt = small_model(), random_ids(2, 5)
    with torch.no_grad():
        slow = generate(model, prompt, 20, use_cache=False)
        fast = generate(model, prompt, 20, use_cache=True)
    assert slow.shape == (2, 25)
    assert torch.equal(slow, fast)


def test_part_d_cached_logits_match():
    model, ids = small_model(), random_ids(2, 16)
    with torch.no_grad():
        full, _ = model(ids)
        first, cache = model(ids[:, :10], use_cache=True)
        parts = [first]
        for t in range(10, 16):
            logits, cache = model(ids[:, t:t + 1], cache=cache, use_cache=True)
            parts.append(logits)
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-4, rtol=1e-3)
