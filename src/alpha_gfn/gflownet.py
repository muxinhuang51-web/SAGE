import torch
from gfn.containers import Trajectories
from gfn.env import Env
from gfn.gflownet.trajectory_balance import TBGFlowNet
from gfn.modules import DiscretePolicyEstimator


class EntropyTBGFlowNet(TBGFlowNet):
    def __init__(
        self,
        pf: DiscretePolicyEstimator,
        pb: DiscretePolicyEstimator,
        entropy_coef: float = 0.0,
        entropy_temperature: float = 1.0,
        **kwargs,
    ):
        super().__init__(pf, pb, **kwargs)
        self.entropy_coef = entropy_coef
        self.entropy_temperature = entropy_temperature

    def loss(
        self,
        env: Env,
        trajectories: Trajectories,
        recalculate_all_logprobs: bool = False,
    ) -> torch.Tensor:
        """Trajectory balance loss.

        The trajectory balance loss is described in 2.3 of
        [Trajectory balance: Improved credit assignment in GFlowNets](https://arxiv.org/abs/2201.13259))

        Raises:
            ValueError: if the loss is NaN.
        """
        base_loss = super().loss(
            env=env,
            trajectories=trajectories,
            recalculate_all_logprobs=recalculate_all_logprobs,
        )
        if self.entropy_coef <= 0:
            return base_loss

        entropy_term = torch.zeros((), device=base_loss.device)
        estimator_outputs = getattr(trajectories, 'estimator_outputs', None)
        if estimator_outputs is not None:
            logits = estimator_outputs / self.entropy_temperature
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1)
            entropy_term = entropy.mean() * self.entropy_coef

        loss = base_loss - entropy_term
        if torch.isnan(loss):
            loss = torch.tensor(float('inf'), device=base_loss.device)
        return loss

