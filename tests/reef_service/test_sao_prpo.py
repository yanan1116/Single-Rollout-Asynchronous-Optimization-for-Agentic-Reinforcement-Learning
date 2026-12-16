"""Tests for SAO's critic-free PRPO switch (``--sao-advantage prpo``, ``recipes.sao.slime``).

PRPO (rLLM's ``calculate_prpo_advantages``): one rollout per prompt, advantage ``(r - mean(r)) / (std(r) + 1e-6)``
over the step's batch, trained with PPO's clipped surrogate. They need CPU ``torch`` only: ``megatron.core.mpu``
is replaced by a stand-in that reports the data-parallel size.
"""

from __future__ import annotations

import math
import sys
import types
from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")

from recipes.sao.slime import SaoAlgorithm, SaoSettings  # noqa: E402
from recipes.sao.slime.objective import (  # noqa: E402
    batch_normalized_advantages,
    compute_ppo_clip_loss,
    prpo_advantages,
    reported_advantages,
    sao_advantages,
    sao_loss,
)


@pytest.fixture
def fake_mpu(monkeypatch):
    """``megatron.core.mpu`` with a settable data-parallel size (Megatron is not installed on CPU)."""
    state = {"dp": 1}
    mpu = types.SimpleNamespace(
        get_data_parallel_world_size=lambda: state["dp"],
        get_context_parallel_world_size=lambda: 1,
    )
    core = types.ModuleType("megatron.core")
    core.mpu = mpu
    megatron = types.ModuleType("megatron")
    megatron.core = core
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    return state


def reference_prpo(rewards: list[float]) -> list[float]:
    """rLLM's formula written independently: population std, epsilon 1e-6 added to the std."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5
    return [(r - mean) / (std + 1e-6) for r in rewards]


@pytest.mark.parametrize(
    "rewards",
    [[1.0, 0.0, 0.0, 1.0, 1.0], [0.25, 0.5, 0.75], [0.0, 0.6, 1.0, 1.0, 0.2, 0.0, 0.0, 0.9]],
)
def test_batch_normalized_advantages_match_the_reference(rewards) -> None:
    assert batch_normalized_advantages(rewards) == pytest.approx(reference_prpo(rewards), abs=1e-12)
    assert sum(batch_normalized_advantages(rewards)) == pytest.approx(0.0, abs=1e-9)


def test_equal_rewards_and_a_single_rollout_give_zero_advantages() -> None:
    assert batch_normalized_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert batch_normalized_advantages([0.7]) == [0.0]


def test_batch_normalized_advantages_reject_empty_and_non_finite() -> None:
    with pytest.raises(ValueError):
        batch_normalized_advantages([])
    with pytest.raises(ValueError):
        batch_normalized_advantages([1.0, math.nan])


def test_ppo_clip_loss_matches_the_clipped_surrogate() -> None:
    log_ratio = torch.tensor([-0.5, -0.1, 0.0, 0.1, 0.4, 0.4, -0.5])
    ppo_kl = -log_ratio  # ppo_kl = log p_rollout - log p_theta
    adv = torch.tensor([1.0, -1.0, 2.0, 1.0, 1.0, -1.0, -1.0])
    losses, clipfrac = compute_ppo_clip_loss(ppo_kl, adv, 0.2, 0.28)
    ratio = log_ratio.exp()
    expected = []
    for r, a in zip(ratio.tolist(), adv.tolist(), strict=True):
        expected.append(max(-a * r, -a * min(max(r, 0.8), 1.28)))
    assert losses.tolist() == pytest.approx(expected, rel=1e-6)
    # Clipped where the bound binds against the advantage's sign: r=0.61 with A<0, r=1.49 with A>0.
    assert clipfrac.tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]


def test_ppo_clip_gradient_is_zero_outside_the_band_in_the_advantage_direction() -> None:
    log_p = torch.tensor([0.4, 0.0], requires_grad=True)  # ratio 1.49 (clipped for A>0), 1.0 (inside)
    losses, _ = compute_ppo_clip_loss(-log_p, torch.tensor([1.0, 1.0]), 0.2, 0.28)
    losses.sum().backward()
    assert log_p.grad.tolist() == pytest.approx([0.0, -1.0])


def test_sao_loss_routes_on_the_switch() -> None:
    ppo_kl = torch.tensor([0.0, -0.4])
    log_probs = torch.tensor([-1.0, -0.6])
    adv = torch.tensor([1.0, 1.0])
    prpo = sao_loss(Namespace(sao_advantage="prpo", eps_clip=0.2, eps_clip_high=0.28), ppo_kl, log_probs, adv)
    assert prpo[0].tolist() == pytest.approx(compute_ppo_clip_loss(ppo_kl, adv, 0.2, 0.28)[0].tolist())
    # Default (no attribute, or gae): SAO's DIS loss, unchanged.
    for args in (Namespace(eps_clip=0.3, eps_clip_high=5.0), Namespace(sao_advantage="gae", eps_clip=0.3, eps_clip_high=5.0)):
        sao = sao_loss(args, ppo_kl, log_probs, adv)
        ratio = (-ppo_kl).exp()
        assert sao[0].tolist() == pytest.approx((-ratio * adv * log_probs).tolist())


def test_prpo_advantages_broadcast_over_action_tokens_only(fake_mpu) -> None:
    rewards = [1.0, 0.0, 0.5]
    masks = [torch.tensor([1, 1, 0, 0, 1]), torch.tensor([1, 1, 1]), torch.tensor([0, 1])]
    data = {"rewards": rewards, "action_masks": masks, "kl": [torch.zeros(len(m)) for m in masks]}
    prpo_advantages(data)
    per_rollout = reference_prpo(rewards)
    for adv, ret, mask, a in zip(data["advantages"], data["returns"], masks, per_rollout, strict=True):
        assert adv.dtype == torch.float32
        assert adv.tolist() == pytest.approx((mask.float() * a).tolist())
        assert ret.tolist() == adv.tolist()


def test_prpo_advantages_without_action_masks_train_every_response_token(fake_mpu) -> None:
    data = {"rewards": [1.0, 0.0], "kl": [torch.zeros(3), torch.zeros(2)]}
    prpo_advantages(data)
    assert data["advantages"][0].tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-5)
    assert data["advantages"][1].tolist() == pytest.approx([-1.0, -1.0], abs=1e-5)


def test_prpo_advantages_refuse_data_parallelism(fake_mpu) -> None:
    fake_mpu["dp"] = 2
    with pytest.raises(RuntimeError, match="data-parallel size 1"):
        prpo_advantages({"rewards": [1.0, 0.0], "kl": [torch.zeros(1), torch.zeros(1)]})


def test_sao_advantage_hook_takes_the_prpo_path_without_critic_values(fake_mpu) -> None:
    data = {"rewards": [1.0, 0.0], "kl": [torch.zeros(2), torch.zeros(2)], "action_masks": [torch.ones(2), torch.ones(2)]}
    sao_advantages(Namespace(sao_advantage="prpo"), data)
    assert data["advantages"][0][0].item() == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError, match="critic values"):
        sao_advantages(Namespace(sao_advantage="gae"), {"rewards": [1.0]})


def test_parse_and_apply_the_switch() -> None:
    algo = SaoAlgorithm()
    settings, rest = algo.parse_specific_options(["--sao-advantage", "prpo", "--lr", "1e-5"])
    assert settings.advantage == "prpo" and rest == ["--lr", "1e-5"]
    default, _ = algo.parse_specific_options([])
    assert default.advantage == "gae"
    args = Namespace()
    algo.apply_driver_options(args, settings)
    assert args.sao_advantage == "prpo"
    with pytest.raises(SystemExit):
        algo.parse_specific_options(["--sao-advantage", "bogus"])
    grpo, _ = algo.parse_specific_options(["--sao-advantage", "grpo"])
    assert grpo.advantage == "grpo"


def prpo_args(**overrides) -> Namespace:
    values = dict(
        sao_advantage="prpo",
        use_critic=False,
        num_critic_only_steps=0,
        eps_clip=0.2,
        eps_clip_high=0.28,
        eps_clip_high_explicit=True,
        sao_length_adaptive_lambda=False,
        sao_echo_coef=0.0,
    )
    values.update(overrides)
    return Namespace(**values)


def test_validate_accepts_a_prpo_config_without_a_critic() -> None:
    SaoAlgorithm().validate_specific_args(prpo_args(), "test")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"use_critic": True}, "drop --use-critic"),
        ({"num_critic_only_steps": 10}, "num-critic-only-steps must be 0"),
        ({"sao_length_adaptive_lambda": True}, "length-adaptive"),
        ({"sao_echo_coef": 0.05}, "ECHO"),
        ({"eps_clip_high": 5.0}, "--eps-clip-high in"),
        ({"eps_clip_high_explicit": False}, "explicit --eps-clip-high"),
        ({"score_centering": True}, "score-centering"),
    ],
)
def test_validate_rejects_sao_only_settings_with_prpo(override, message) -> None:
    with pytest.raises(RuntimeError, match=message):
        SaoAlgorithm().validate_specific_args(prpo_args(**override), "test")


def test_validate_keeps_sao_requiring_a_critic_by_default() -> None:
    args = prpo_args(sao_advantage="gae")
    with pytest.raises(RuntimeError, match="requires a value model"):
        SaoAlgorithm().validate_specific_args(args, "test")


class FakeGroup:
    def __init__(self) -> None:
        self.calls = []

    def async_train(self, rollout_id, refs, external_data=None):
        self.calls.append((rollout_id, external_data))
        return [f"result-{rollout_id}"]


def test_prpo_trains_only_the_actor_every_step_even_with_a_warmup_configured() -> None:
    bound = SaoAlgorithm().bind(SaoSettings(advantage="prpo"), critic_only_steps=0)
    actor = FakeGroup()
    for step in range(3):
        result = bound.train(step, "refs", actor_group=actor, critic_group=None, resolve=lambda x: x)
        assert result.durable_metrics == {"sao/critic_updates": 0, "sao/actor_trained": 1}
    assert actor.calls == [(0, None), (1, None), (2, None)]
    with pytest.raises(RuntimeError, match="no value model"):
        bound.train(3, "refs", actor_group=actor, critic_group=FakeGroup(), resolve=lambda x: x)


def test_default_bind_is_sao() -> None:
    assert SaoAlgorithm().bind(SaoSettings())._advantage == "gae"
    assert SaoAlgorithm().bind(None)._advantage == "gae"


# --- GRPO (--sao-advantage grpo): the reported score is the driver's group-normalized advantage ---


def test_grpo_uses_the_reported_scores_as_advantages_without_renormalizing() -> None:
    reported = [1.2, -0.8, 0.0]  # already group-normalized by the driver; NOT batch-normalized again
    masks = [torch.tensor([1, 0, 1]), torch.tensor([1, 1]), torch.tensor([0, 1])]
    data = {"rewards": reported, "action_masks": masks, "kl": [torch.zeros(len(m)) for m in masks]}
    reported_advantages(data)
    for adv, ret, mask, a in zip(data["advantages"], data["returns"], masks, reported, strict=True):
        assert adv.dtype == torch.float32
        assert adv.tolist() == pytest.approx((mask.float() * a).tolist())
        assert ret.tolist() == adv.tolist()


def test_grpo_needs_no_data_parallel_restriction_and_rejects_non_finite(fake_mpu) -> None:
    fake_mpu["dp"] = 2
    data = {"rewards": [0.5], "kl": [torch.zeros(2)]}
    sao_advantages(Namespace(sao_advantage="grpo"), data)
    assert data["advantages"][0].tolist() == pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError, match="finite"):
        reported_advantages({"rewards": [math.inf], "kl": [torch.zeros(1)]})


def test_grpo_trains_with_the_ppo_clip_loss_and_validates_like_prpo() -> None:
    ppo_kl = torch.tensor([0.0, -0.4])
    adv = torch.tensor([1.0, -1.0])
    grpo = sao_loss(Namespace(sao_advantage="grpo", eps_clip=0.2, eps_clip_high=0.28), ppo_kl, torch.zeros(2), adv)
    assert grpo[0].tolist() == pytest.approx(compute_ppo_clip_loss(ppo_kl, adv, 0.2, 0.28)[0].tolist())
    SaoAlgorithm().validate_specific_args(prpo_args(sao_advantage="grpo"), "test")
    with pytest.raises(RuntimeError, match="drop --use-critic"):
        SaoAlgorithm().validate_specific_args(prpo_args(sao_advantage="grpo", use_critic=True), "test")
