## training/optimizer.py
"""Momentum SGD with explicit L2 regularization for paper-faithful training.

The optimizer implements the update described in the paper:

    v_{t+1} = momentum * v_t - lr * (gradient + weight_decay * weight)
    w_{t+1} = w_t + v_{t+1}

Weight decay is therefore applied through the gradient rather than as a
decoupled AdamW-style penalty.
"""

from typing import Any, Callable, Dict, Iterable, Optional

import torch
from torch.optim import Optimizer


class MomentumSGD(Optimizer):
    """SGD with momentum and conventional L2 weight decay.

    Args:
        params: Iterable of parameters to optimize.
        lr: Initial learning rate.
        momentum: Momentum coefficient.
        weight_decay: L2 weight-decay coefficient.
        dampening: Optional momentum dampening coefficient. The paper uses
            zero dampening.
        nesterov: Retained for API compatibility. Nesterov updates are not
            used by the paper and are intentionally not applied.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0005,
        dampening: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if dampening < 0:
            raise ValueError(f"Invalid dampening value: {dampening}")

        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
            "dampening": float(dampening),
            "nesterov": bool(nesterov),
        }
        super().__init__(params, defaults)

        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.requires_grad:
                    parameter_state = self.state[parameter]
                    if "momentum_buffer" not in parameter_state:
                        parameter_state["momentum_buffer"] = torch.zeros_like(
                            parameter, memory_format=torch.preserve_format
                        )

    def step(
        self, closure: Optional[Callable[[], torch.Tensor]] = None
    ) -> Optional[torch.Tensor]:
        """Perform one momentum-SGD update.

        Args:
            closure: Optional callable that reevaluates the model and returns
                the loss. The returned loss is preserved and returned.

        Returns:
            The closure loss when a closure was supplied, otherwise ``None``.
        """
        loss: Optional[torch.Tensor] = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            learning_rate = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            dampening = group["dampening"]

            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise RuntimeError(
                        "MomentumSGD does not support sparse gradients."
                    )

                gradient = parameter.grad
                velocity = self.state[parameter]["momentum_buffer"]

                # Conventional L2 regularization is applied to the gradient.
                # The paper's update is algebraically identical to:
                # v <- momentum*v - lr*gradient - lr*weight_decay*parameter.
                effective_gradient = gradient
                if weight_decay != 0:
                    effective_gradient = gradient + weight_decay * parameter

                velocity.mul_(momentum).add_(
                    effective_gradient, alpha=-(1.0 - dampening) * learning_rate
                )

                # Use ``data`` explicitly to match the paper's in-place
                # parameter update and avoid autograd tracking.
                parameter.data.add_(velocity, alpha=-1.0)

        return loss

    def set_learning_rate(self, lr: float) -> None:
        """Set one identical learning rate for every parameter group."""
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        for group in self.param_groups:
            group["lr"] = float(lr)

    def get_learning_rate(self) -> float:
        """Return the learning rate from the first parameter group."""
        if not self.param_groups:
            raise RuntimeError("The optimizer has no parameter groups.")
        return float(self.param_groups[0]["lr"])

    def velocity_norm(self) -> float:
        """Return the global L2 norm of all momentum buffers."""
        squared_norm = 0.0
        for state in self.state.values():
            velocity = state.get("momentum_buffer")
            if velocity is not None:
                squared_norm += float(torch.sum(velocity.detach() ** 2).item())
        return float(squared_norm ** 0.5)


def _get_config_value(config: Any, name: str, default: Any) -> Any:
    """Read a value from either a mapping or an attribute-style config."""
    if isinstance(config, dict):
        optimizer_config = config.get("optimizer", {})
        if isinstance(optimizer_config, dict) and name in optimizer_config:
            return optimizer_config[name]
        if name in config:
            return config[name]
    else:
        optimizer_config = getattr(config, "optimizer", None)
        if optimizer_config is not None:
            if isinstance(optimizer_config, dict) and name in optimizer_config:
                return optimizer_config[name]
            if hasattr(optimizer_config, name):
                return getattr(optimizer_config, name)
        if hasattr(config, name):
            return getattr(config, name)
    return default


def build_optimizer(model: torch.nn.Module, config: Any) -> MomentumSGD:
    """Construct a paper-faithful optimizer from resolved configuration.

    Trainable convolution and fully connected weight tensors are placed in a
    group with configured weight decay. Biases and other non-weight
    parameters are placed in a group with zero weight decay. Frozen
    parameters are excluded.
    """
    learning_rate = float(_get_config_value(config, "learning_rate", 0.01))
    momentum = float(_get_config_value(config, "momentum", 0.9))
    weight_decay = float(_get_config_value(config, "weight_decay", 0.0005))

    weight_parameters: list[torch.nn.Parameter] = []
    bias_parameters: list[torch.nn.Parameter] = []
    other_parameters: list[torch.nn.Parameter] = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith(".weight"):
            weight_parameters.append(parameter)
        elif name.endswith(".bias"):
            bias_parameters.append(parameter)
        else:
            other_parameters.append(parameter)

    parameter_groups: list[Dict[str, Any]] = []
    if weight_parameters:
        parameter_groups.append(
            {
                "params": weight_parameters,
                "lr": learning_rate,
                "momentum": momentum,
                "weight_decay": weight_decay,
            }
        )
    if bias_parameters:
        parameter_groups.append(
            {
                "params": bias_parameters,
                "lr": learning_rate,
                "momentum": momentum,
                "weight_decay": 0.0,
            }
        )
    if other_parameters:
        parameter_groups.append(
            {
                "params": other_parameters,
                "lr": learning_rate,
                "momentum": momentum,
                "weight_decay": 0.0,
            }
        )

    if not parameter_groups:
        raise ValueError(
            "The model contains no trainable parameters for MomentumSGD."
        )

    return MomentumSGD(
        parameter_groups,
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )