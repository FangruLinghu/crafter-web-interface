## training/sgd.py
"""SGD with momentum and explicit checkpointable velocity buffers.

The canonical ImageNet update implemented here is

    v_{t+1} = mu * v_t - lambda * learning_rate * w_t
              - learning_rate * grad_t
    w_{t+1} = w_t + v_{t+1}

where ``grad_t`` is the gradient of the mean mini-batch loss.  Gradients are
therefore never divided by the batch size a second time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

import torch
from torch import Tensor, nn


@dataclass
class SGDState:
    """Checkpointable state for :class:`SGDWithMomentum`."""

    step: int = 0
    velocity: Dict[str, Tensor] = field(default_factory=dict)
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0005


@dataclass
class SGDSettings:
    """Configuration for the custom SGD optimizer.

    The canonical values are intentionally supplied by the resolved experiment
    configuration rather than being inferred or silently overridden here.
    ``use_amp`` records that an AMP-enabled run was requested, although the
    optimizer itself does not perform gradient scaling; the trainer owns the
    AMP gradient scaler.
    """

    learning_rate: float
    momentum: float
    weight_decay: float
    batch_size: int
    use_amp: bool = False
    amp_dtype: Optional[torch.dtype] = None
    max_grad_norm: Optional[float] = None

    def __post_init__(self) -> None:
        self.learning_rate = _validate_positive_finite(
            self.learning_rate, "learning_rate"
        )
        self.momentum = _validate_finite(self.momentum, "momentum")
        self.weight_decay = _validate_finite(self.weight_decay, "weight_decay")

        if not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError(
                f"batch_size must be a positive integer, got {self.batch_size!r}."
            )
        if self.max_grad_norm is not None:
            self.max_grad_norm = _validate_positive_finite(
                self.max_grad_norm, "max_grad_norm"
            )


class SGDWithMomentum:
    """SGD optimizer implementing the paper's explicit momentum update.

    Parameters are stored in deterministic model registration order.  The
    optimizer intentionally does not delegate to :class:`torch.optim.SGD`, so
    that the update equation and checkpoint format remain explicit and
    reproducible.
    """

    def __init__(self, model: nn.Module, settings: SGDSettings) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be an instance of torch.nn.Module.")
        if not isinstance(settings, SGDSettings):
            raise TypeError("settings must be an instance of SGDSettings.")

        self.model = model
        self.settings = settings
        self.step_count = 0

        self._parameter_names: list[str] = []
        self._parameters: list[nn.Parameter] = []
        self.velocity: Dict[str, Tensor] = {}

        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            self._parameter_names.append(name)
            self._parameters.append(parameter)
            self.velocity[name] = torch.zeros_like(
                parameter, memory_format=torch.preserve_format
            )

    @property
    def step(self) -> int:
        """Number of completed optimizer updates."""

        return self.step_count

    def parameters(self) -> Iterable[nn.Parameter]:
        """Return trainable parameters in deterministic registration order."""

        return tuple(self._parameters)

    def state_dict(self) -> Dict[str, Any]:
        """Return a CPU-safe, serializable optimizer state dictionary."""

        velocity = {
            name: tensor.detach().to(device="cpu").clone()
            for name, tensor in self.velocity.items()
        }
        return {
            "step": self.step_count,
            "learning_rate": self.settings.learning_rate,
            "momentum": self.settings.momentum,
            "weight_decay": self.settings.weight_decay,
            "velocity": velocity,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore optimizer state from a checkpoint.

        Every currently trainable parameter must have a corresponding saved
        velocity entry.  Stale entries are rejected because this optimizer has
        no configuration switch permitting parameter removal or replacement.
        """

        if not isinstance(state, dict):
            raise TypeError("optimizer state must be a dictionary.")

        required_keys = {
            "step",
            "learning_rate",
            "momentum",
            "weight_decay",
            "velocity",
        }
        missing_keys = required_keys.difference(state)
        if missing_keys:
            raise KeyError(
                "Optimizer state is missing required keys: "
                f"{sorted(missing_keys)}."
            )

        saved_velocity = state["velocity"]
        if not isinstance(saved_velocity, dict):
            raise TypeError("optimizer state['velocity'] must be a dictionary.")

        current_names = set(self._parameter_names)
        saved_names = set(saved_velocity)

        missing_velocity = current_names.difference(saved_names)
        if missing_velocity:
            raise KeyError(
                "Saved optimizer state has no velocity entry for parameters: "
                f"{sorted(missing_velocity)}."
            )

        stale_velocity = saved_names.difference(current_names)
        if stale_velocity:
            raise KeyError(
                "Saved optimizer state contains stale velocity entries for "
                f"parameters that are not trainable in the current model: "
                f"{sorted(stale_velocity)}."
            )

        restored_velocity: Dict[str, Tensor] = {}
        for name, parameter in zip(self._parameter_names, self._parameters):
            saved_tensor = saved_velocity[name]
            if not isinstance(saved_tensor, Tensor):
                raise TypeError(
                    f"Saved velocity for {name!r} must be a torch.Tensor."
                )
            if tuple(saved_tensor.shape) != tuple(parameter.shape):
                raise ValueError(
                    f"Saved velocity for {name!r} has shape "
                    f"{tuple(saved_tensor.shape)}, expected "
                    f"{tuple(parameter.shape)}."
                )
            restored_velocity[name] = (
                saved_tensor.detach().to(device=parameter.device, dtype=parameter.dtype).clone()
            )

        self.step_count = int(state["step"])
        if self.step_count < 0:
            raise ValueError("optimizer step must be non-negative.")

        self.settings.learning_rate = _validate_positive_finite(
            float(state["learning_rate"]), "learning_rate"
        )
        self.settings.momentum = _validate_finite(
            float(state["momentum"]), "momentum"
        )
        self.settings.weight_decay = _validate_finite(
            float(state["weight_decay"]), "weight_decay"
        )
        self.velocity = restored_velocity

    def step(
        self,
        model: nn.Module,
        gradients: Optional[Dict[str, Tensor]] = None,
        closure: Optional[Any] = None,
    ) -> Tensor | None:
        """Perform one SGD-with-momentum update.

        Args:
            model: Model whose parameters are updated.
            gradients: Optional mapping from fully qualified parameter names to
                gradients.  When omitted, ``parameter.grad`` is used.
            closure: Optional callable returning the loss for the current
                parameters.

        Returns:
            The closure loss when a closure was supplied, otherwise ``None``.
        """

        if not isinstance(model, nn.Module):
            raise TypeError("model must be an instance of torch.nn.Module.")

        closure_loss: Optional[Tensor] = None
        if closure is not None:
            closure_loss = closure()
            if closure_loss is not None and not isinstance(closure_loss, Tensor):
                raise TypeError("closure must return a torch.Tensor or None.")

        current_parameters = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        expected_parameters = dict(zip(self._parameter_names, self._parameters))
        if current_parameters.keys() != expected_parameters.keys():
            raise ValueError(
                "The model passed to step() must contain the same trainable "
                "parameters as the model used to initialize the optimizer."
            )

        gradient_map = self._resolve_gradients(current_parameters, gradients)
        self._clip_gradients(gradient_map)

        learning_rate = self.settings.learning_rate
        momentum = self.settings.momentum
        weight_decay = self.settings.weight_decay

        with torch.no_grad():
            for name, parameter in expected_parameters.items():
                gradient = gradient_map.get(name)
                if gradient is None:
                    continue

                if gradient.shape != parameter.shape:
                    raise ValueError(
                        f"Gradient for {name!r} has shape {tuple(gradient.shape)}, "
                        f"expected {tuple(parameter.shape)}."
                    )
                if gradient.dtype != parameter.dtype:
                    gradient = gradient.to(dtype=parameter.dtype)
                if gradient.device != parameter.device:
                    gradient = gradient.to(device=parameter.device)

                velocity = self.velocity[name]
                velocity.mul_(momentum)

                if weight_decay != 0.0 and name.endswith(".weight"):
                    velocity.add_(parameter, alpha=-weight_decay * learning_rate)

                velocity.add_(gradient, alpha=-learning_rate)
                parameter.add_(velocity)

        self.step_count += 1
        return closure_loss

    def set_learning_rate(self, learning_rate: float) -> None:
        """Set the learning rate after validating it is positive and finite."""

        self.settings.learning_rate = _validate_positive_finite(
            learning_rate, "learning_rate"
        )

    def _resolve_gradients(
        self,
        parameters: Dict[str, nn.Parameter],
        gradients: Optional[Dict[str, Tensor]],
    ) -> Dict[str, Tensor]:
        if gradients is None:
            resolved: Dict[str, Tensor] = {}
            for name, parameter in parameters.items():
                if parameter.grad is not None:
                    resolved[name] = parameter.grad.detach()
            return resolved

        if not isinstance(gradients, dict):
            raise TypeError("gradients must be a mapping or None.")

        current_names = set(parameters)
        supplied_names = set(gradients)
        unknown_names = supplied_names.difference(current_names)
        if unknown_names:
            raise KeyError(
                "Gradient mapping contains unknown parameter names: "
                f"{sorted(unknown_names)}."
            )

        resolved = {}
        for name, gradient in gradients.items():
            if gradient is None:
                continue
            if not isinstance(gradient, Tensor):
                raise TypeError(
                    f"Gradient for {name!r} must be a torch.Tensor or None."
                )
            resolved[name] = gradient.detach()
        return resolved

    def _clip_gradients(self, gradients: Dict[str, Tensor]) -> None:
        max_grad_norm = self.settings.max_grad_norm
        if max_grad_norm is None or not gradients:
            return

        squared_norm = torch.zeros(
            (),
            dtype=torch.float32,
            device=next(iter(gradients.values())).device,
        )
        for gradient in gradients.values():
            squared_norm = squared_norm + gradient.detach().float().pow(2).sum()

        total_norm = torch.sqrt(squared_norm)
        clip_coefficient = max_grad_norm / (total_norm + 1e-6)
        if clip_coefficient < 1.0:
            for name, gradient in gradients.items():
                gradients[name].mul_(clip_coefficient.to(dtype=gradient.dtype))


def average_gradients(parameters: Iterable[nn.Parameter]) -> Dict[str, Tensor]:
    """Return a detached mapping from parameter names to current gradients.

    The objective used by the trainer already computes the mean gradient over
    the mini-batch.  Consequently, this helper deliberately does not divide
    gradients by the batch size.
    """

    gradients: Dict[str, Tensor] = {}
    for parameter in parameters:
        if parameter.grad is not None:
            name = getattr(parameter, "_training_sgd_name", None)
            if name is None:
                raise ValueError(
                    "Parameter names are unavailable. Use the optimizer's "
                    "named parameter mapping or call average_gradients on "
                    "parameters obtained from a named_parameters() mapping."
                )
            gradients[name] = parameter.grad.detach()
    return gradients


def _validate_finite(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number, got {value!r}.") from exc
    if not torch.isfinite(torch.tensor(result)):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


def _validate_positive_finite(value: float, name: str) -> float:
    result = _validate_finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    return result