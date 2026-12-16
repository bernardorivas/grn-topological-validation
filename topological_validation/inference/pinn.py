"""Physics-informed parameter inference for a fixed regulatory network.

This module is intentionally a reference baseline rather than a PINN research
framework.  It fits only edgewise ``L``, ``U``, and
``T = gamma_source * theta``.  Degradation rates and the chosen response shape
(Hill exponent or ramp half-width) are copied from a template and remain fixed.

Independent trajectories are represented by one neural surrogate
``x(t, x0)``.  The initial condition is part of the network input, and a hard
positive ansatz enforces ``x(t0, x0) = x0``.  This avoids training a separate
network for every initial condition while never splicing trajectories into a
single artificial time series.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..contracts import InferenceResult
from ..datasets import TrajectoryDataset
from ..model import RegulatoryModel, RegulatoryParameters
from ..parameterization import LUTParameterization


PINNFamily = Literal["hill", "ramp"]
ActivationName = Literal["tanh", "silu"]
DTypeName = Literal["float32", "float64"]


@dataclass(frozen=True, slots=True)
class PINNConfig:
    """Reproducible settings for :func:`fit_pinn`.

    ``epochs`` is a fixed Adam schedule, so a completed run is reported as
    numerically successful rather than as proof that a global optimizer was
    found.  Parameter accuracy and topology must be assessed separately.
    """

    fitted_family: PINNFamily = "hill"
    hidden_widths: tuple[int, ...] = (64, 64, 64)
    activation: ActivationName = "tanh"
    epochs: int = 2_000
    learning_rate: float = 1e-3
    data_weight: float = 1.0
    physics_weight: float = 1.0
    collocation_points: int | None = None
    seed: int = 0
    deterministic: bool = True
    dtype: DTypeName = "float64"
    device: str = "cpu"
    log_coordinate_bounds: tuple[float, float] = (-12.0, 12.0)
    gradient_clip_norm: float | None = 100.0
    history_stride: int = 100
    data_space: Literal["linear", "log"] = "linear"
    lbfgs_iterations: int = 0
    warmup_epochs: int = 0

    def validate(self) -> None:
        if self.fitted_family not in ("hill", "ramp"):
            raise ValueError("PINN fitted_family must be 'hill' or 'ramp'")
        if not self.hidden_widths or any(width < 1 for width in self.hidden_widths):
            raise ValueError("hidden_widths must contain positive integers")
        if self.activation not in ("tanh", "silu"):
            raise ValueError("activation must be 'tanh' or 'silu'")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.learning_rate <= 0 or not np.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if (
            not np.isfinite(self.data_weight)
            or not np.isfinite(self.physics_weight)
            or self.data_weight < 0
            or self.physics_weight < 0
        ):
            raise ValueError("loss weights must be finite and nonnegative")
        if self.data_weight == 0 and self.physics_weight == 0:
            raise ValueError("at least one loss weight must be positive")
        if self.collocation_points is not None and self.collocation_points < 2:
            raise ValueError("collocation_points must be at least two")
        lower, upper = self.log_coordinate_bounds
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise ValueError("log_coordinate_bounds must be finite and ordered")
        if self.gradient_clip_norm is not None and (
            not np.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0
        ):
            raise ValueError("gradient_clip_norm must be finite and positive")
        if self.history_stride < 1:
            raise ValueError("history_stride must be positive")
        if self.data_space not in ("linear", "log"):
            raise ValueError("data_space must be 'linear' or 'log'")
        if self.lbfgs_iterations < 0 or self.warmup_epochs < 0:
            raise ValueError("lbfgs_iterations and warmup_epochs must be nonnegative")


class _TrajectoryNetwork(nn.Module):
    """A small MLP taking normalized time and normalized initial state."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_widths: tuple[int, ...],
        activation: ActivationName,
    ) -> None:
        super().__init__()
        activation_type: type[nn.Module] = nn.Tanh if activation == "tanh" else nn.SiLU
        widths = (input_size, *hidden_widths, output_size)
        layers: list[nn.Module] = []
        for index, (left, right) in enumerate(zip(widths[:-1], widths[1:])):
            linear = nn.Linear(left, right)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if index < len(widths) - 2:
                layers.append(activation_type())
        self.layers = nn.Sequential(*layers)

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)


def _torch_dtype(name: DTypeName) -> torch.dtype:
    return torch.float64 if name == "float64" else torch.float32


def _validate_dataset(dataset: TrajectoryDataset, model: RegulatoryModel) -> None:
    if dataset.state_count != model.node_count:
        raise ValueError("dataset state dimension does not match the model")
    if dataset.times.size < 2 or np.any(np.diff(dataset.times) <= 0):
        raise ValueError("dataset times must be strictly increasing")
    if not np.all(np.isfinite(dataset.observed_states)):
        raise ValueError("observed states must be finite")
    if np.any(dataset.initial_conditions <= 0):
        raise ValueError("the hard-positive PINN ansatz needs positive initial states")
    if np.any(dataset.state_scale <= 0) or not np.all(np.isfinite(dataset.state_scale)):
        raise ValueError("dataset state scales must be finite and positive")


def _coordinate_bounds(
    model: RegulatoryModel,
    template: RegulatoryParameters,
    config: PINNConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return box constraints, including shared validity ``theta > width``."""

    codec = LUTParameterization(model, template)
    lower_scalar, upper_scalar = config.log_coordinate_bounds
    lower = np.full(codec.size, lower_scalar, dtype=np.float64)
    upper = np.full(codec.size, upper_scalar, dtype=np.float64)
    # RegulatoryParameters carries both response shapes and validates the
    # fixed half-width even for a Hill fit, so keep every decoded state valid.
    edge_count = model.edge_count
    minimum_products = (
        template.gamma[model.sources]
        * template.ramp_width
        * (1.0 + 1e-8)
    )
    lower[2 * edge_count :] = np.maximum(
        lower[2 * edge_count :], np.log(minimum_products)
    )
    if np.any(lower >= upper):
        raise ValueError("coordinate bounds are incompatible with fixed ramp widths")
    return lower, upper


def _expanded_grid(
    normalized_times: Tensor,
    initial_conditions: Tensor,
) -> tuple[Tensor, Tensor]:
    """Expand a common time grid independently for every initial condition."""

    trajectory_count, state_count = initial_conditions.shape
    time_count = normalized_times.numel()
    normalized = normalized_times.reshape(1, time_count, 1).expand(
        trajectory_count, time_count, 1
    )
    initial = initial_conditions[:, None, :].expand(
        trajectory_count, time_count, state_count
    )
    return normalized.reshape(-1, 1), initial.reshape(-1, state_count)


def _predict_states(
    network: _TrajectoryNetwork,
    normalized_times: Tensor,
    initial_states: Tensor,
    state_scale: Tensor,
) -> Tensor:
    """Positive hard-IC ansatz for a batch of ``(time, x0)`` pairs."""

    features = torch.cat(
        (2.0 * normalized_times - 1.0, initial_states / state_scale), dim=1
    )
    positive_curve = F.softplus(network(features)) * state_scale
    return (1.0 - normalized_times) * initial_states + normalized_times * positive_curve


def _decode_torch_coordinates(
    coordinates: Tensor,
    model: RegulatoryModel,
    template: RegulatoryParameters,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    edge_count = model.edge_count
    low = torch.exp(coordinates[:edge_count])
    high = low + torch.exp(coordinates[edge_count : 2 * edge_count])
    products = torch.exp(coordinates[2 * edge_count :])
    gamma = torch.as_tensor(template.gamma, dtype=dtype, device=device)
    sources = torch.as_tensor(model.sources, dtype=torch.long, device=device)
    theta = products / gamma[sources]
    hill_exponent = torch.as_tensor(
        template.hill_exponent, dtype=dtype, device=device
    )
    ramp_width = torch.as_tensor(template.ramp_width, dtype=dtype, device=device)
    return low, high, theta, gamma, hill_exponent, ramp_width


def _regulatory_rhs(
    states: Tensor,
    coordinates: Tensor,
    model: RegulatoryModel,
    template: RegulatoryParameters,
    family: PINNFamily,
) -> Tensor:
    """Differentiable batch RHS with fixed network wiring and shape parameters."""

    low, high, theta, gamma, exponent, ramp_width = _decode_torch_coordinates(
        coordinates,
        model,
        template,
        dtype=states.dtype,
        device=states.device,
    )
    sources = torch.as_tensor(model.sources, dtype=torch.long, device=states.device)
    source_values = states[:, sources]
    if family == "hill":
        # sigmoid(n(log x - log theta)) is the Hill fraction but avoids powers.
        tiny = torch.finfo(states.dtype).tiny
        active_fraction = torch.sigmoid(
            exponent
            * (
                torch.log(torch.clamp(source_values, min=tiny))
                - torch.log(theta)
            )
        )
    else:
        left = theta - ramp_width
        active_fraction = torch.clamp(
            (source_values - left) / (2.0 * ramp_width), min=0.0, max=1.0
        )

    activating = torch.as_tensor(
        [edge.activating for edge in model.edges],
        dtype=torch.bool,
        device=states.device,
    )
    fraction = torch.where(activating, active_fraction, 1.0 - active_fraction)
    signals = low + (high - low) * fraction

    production_columns: list[Tensor] = []
    for factors in model.logic:
        node_production = torch.ones(
            states.shape[0], dtype=states.dtype, device=states.device
        )
        for factor in factors:
            indices = torch.as_tensor(factor, dtype=torch.long, device=states.device)
            node_production = node_production * signals[:, indices].sum(dim=1)
        production_columns.append(node_production)
    production = torch.stack(production_columns, dim=1)
    return -gamma * states + production


def _time_derivative(
    states: Tensor,
    normalized_times: Tensor,
    duration: float,
    *,
    create_graph: bool,
) -> Tensor:
    columns: list[Tensor] = []
    for state_index in range(states.shape[1]):
        derivative = torch.autograd.grad(
            states[:, state_index].sum(),
            normalized_times,
            create_graph=create_graph,
            retain_graph=True,
        )[0]
        columns.append(derivative[:, 0] / duration)
    return torch.stack(columns, dim=1)


def _fit_pinn_impl(
    model: RegulatoryModel,
    template: RegulatoryParameters,
    dataset: TrajectoryDataset,
    config: PINNConfig,
    initial_coordinates: NDArray[np.float64],
    lower_coordinates: NDArray[np.float64],
    upper_coordinates: NDArray[np.float64],
) -> InferenceResult:
    dtype = _torch_dtype(config.dtype)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")

    times = torch.as_tensor(dataset.times, dtype=dtype, device=device)
    initial_states = torch.as_tensor(
        dataset.initial_conditions, dtype=dtype, device=device
    )
    observed = torch.as_tensor(dataset.observed_states, dtype=dtype, device=device)
    state_scale = torch.as_tensor(dataset.state_scale, dtype=dtype, device=device)
    duration = float(dataset.times[-1] - dataset.times[0])
    normalized_data_times = (times - times[0]) / duration
    data_times_flat, data_initial_flat = _expanded_grid(
        normalized_data_times, initial_states
    )

    collocation_count = config.collocation_points or dataset.times.size
    normalized_collocation = torch.linspace(
        0.0, 1.0, collocation_count, dtype=dtype, device=device
    )
    collocation_times_flat, collocation_initial_flat = _expanded_grid(
        normalized_collocation, initial_states
    )

    network = _TrajectoryNetwork(
        input_size=1 + model.node_count,
        output_size=model.node_count,
        hidden_widths=config.hidden_widths,
        activation=config.activation,
    ).to(device=device, dtype=dtype)
    coordinates = nn.Parameter(
        torch.as_tensor(initial_coordinates, dtype=dtype, device=device).clone()
    )
    lower = torch.as_tensor(lower_coordinates, dtype=dtype, device=device)
    upper = torch.as_tensor(upper_coordinates, dtype=dtype, device=device)
    optimizer = torch.optim.Adam(
        [*network.parameters(), coordinates], lr=config.learning_rate
    )

    residual_scale = torch.clamp(
        torch.as_tensor(template.gamma, dtype=dtype, device=device) * state_scale,
        min=torch.finfo(dtype).eps,
    )
    history: list[dict[str, float | int]] = []
    termination_status = "completed_schedule"
    completed_epochs = 0

    def losses(*, create_graph: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        predicted_data_flat = _predict_states(
            network, data_times_flat, data_initial_flat, state_scale
        )
        predicted_data = predicted_data_flat.reshape_as(observed)
        if config.data_space == "log":  # matched to multiplicative (log-normal) noise
            tiny = torch.finfo(dtype).tiny
            data_loss = torch.mean(
                (torch.log(torch.clamp(predicted_data, min=tiny)) - torch.log(torch.clamp(observed, min=tiny))) ** 2
            )
        else:
            data_loss = torch.mean(((predicted_data - observed) / state_scale) ** 2)

        # Each call needs a fresh leaf so autograd can compute dx/dt.
        physics_times = collocation_times_flat.detach().clone().requires_grad_(True)
        predicted_physics = _predict_states(
            network, physics_times, collocation_initial_flat, state_scale
        )
        derivative = _time_derivative(
            predicted_physics,
            physics_times,
            duration,
            create_graph=create_graph,
        )
        rhs = _regulatory_rhs(
            predicted_physics,
            coordinates,
            model,
            template,
            config.fitted_family,
        )
        physics_loss = torch.mean(((derivative - rhs) / residual_scale) ** 2)
        total = config.data_weight * data_loss + config.physics_weight * physics_loss
        return total, data_loss, physics_loss, predicted_data

    start = perf_counter()
    for epoch in range(1, config.warmup_epochs + config.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        total, data_loss, physics_loss, _ = losses(create_graph=True)
        if not bool(torch.isfinite(total)):
            termination_status = "nonfinite_loss"
            break
        if epoch <= config.warmup_epochs:
            # warm-up: the network learns the data alone; the parameters stay at their start
            (config.data_weight * data_loss).backward()
            coordinates.grad = None
        else:
            total.backward()
        trainable = [*network.parameters(), coordinates]
        if not all(
            parameter.grad is None or bool(torch.all(torch.isfinite(parameter.grad)))
            for parameter in trainable
        ):
            termination_status = "nonfinite_gradient"
            break
        if config.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(trainable, config.gradient_clip_norm)
        optimizer.step()
        with torch.no_grad():
            coordinates.clamp_(min=lower, max=upper)
        completed_epochs = epoch
        if epoch == 1 or epoch % config.history_stride == 0 or epoch == config.epochs:
            history.append(
                {
                    "epoch": epoch,
                    "total_loss": float(total.detach().cpu()),
                    "data_loss": float(data_loss.detach().cpu()),
                    "physics_loss": float(physics_loss.detach().cpu()),
                }
            )

    if config.lbfgs_iterations and termination_status == "completed_schedule":
        trainable = [*network.parameters(), coordinates]
        refine = torch.optim.LBFGS(
            trainable,
            lr=1.0,
            max_iter=config.lbfgs_iterations,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            refine.zero_grad(set_to_none=True)
            total, _, _, _ = losses(create_graph=True)
            total.backward()
            return total

        refine.step(closure)
        with torch.no_grad():
            coordinates.clamp_(min=lower, max=upper)
        if not all(bool(torch.all(torch.isfinite(p))) for p in trainable):
            termination_status = "nonfinite_after_lbfgs"

    final_total, final_data, final_physics, final_prediction = losses(
        create_graph=False
    )
    elapsed = perf_counter() - start
    final_coordinates = coordinates.detach().cpu().numpy().astype(np.float64)
    codec = LUTParameterization(model, template)
    inferred = codec.decode(final_coordinates)
    finite_result = bool(
        torch.isfinite(final_total)
        and torch.isfinite(final_data)
        and torch.isfinite(final_physics)
    )
    converged = termination_status == "completed_schedule" and finite_result

    caveats: tuple[str, ...] = ()
    if config.fitted_family == "ramp":
        caveats = (
            "The literal ramp is nondifferentiable at theta +/- half_width; "
            "autodiff uses the active piecewise branch away from those corners.",
        )
    return InferenceResult(
        method=f"pinn_{config.fitted_family}",
        parameters=codec.as_mapping(inferred),
        converged=converged,
        runtime_seconds=elapsed,
        objective=float(final_total.detach().cpu()),
        metadata={
            "optimizer": "Adam",
            "configuration": asdict(config),
            "termination_status": termination_status,
            "completed_epochs": completed_epochs,
            "loss_history": tuple(history),
            "final_data_loss": float(final_data.detach().cpu()),
            "final_physics_loss": float(final_physics.detach().cpu()),
            "fitted_family": config.fitted_family,
            "generator_family": dataset.generator_family,
            "log_coordinates": final_coordinates,
            "predicted_states": final_prediction.detach().cpu().numpy(),
            "hard_initial_condition": True,
            "learned_quantities": ("low", "high", "threshold_products"),
            "fixed_gamma": template.gamma.copy(),
            "fixed_hill_exponent": template.hill_exponent.copy(),
            "fixed_ramp_width": template.ramp_width.copy(),
            "network_parameter_count": sum(
                parameter.numel() for parameter in network.parameters()
            ),
            "coordinate_parameter_count": int(coordinates.numel()),
            "convergence_meaning": (
                "completed a finite fixed Adam schedule; this is not a global "
                "optimality or topological-validation certificate"
            ),
            "caveats": caveats,
        },
    )


def fit_pinn(
    model: RegulatoryModel,
    template: RegulatoryParameters,
    dataset: TrajectoryDataset,
    *,
    config: PINNConfig | None = None,
    initial_coordinates: ArrayLike | None = None,
) -> InferenceResult:
    """Infer ``(L,U,T)`` using a multi-trajectory PINN and Adam.

    The fitted family may be Hill or literal ramp even when the dataset was
    generated by the discontinuous switching system.  This model mismatch is
    recorded in the result metadata.  Topological validation is deliberately a
    downstream operation and is not part of the training loss.
    """

    settings = config or PINNConfig()
    settings.validate()
    model.validate_parameters(template)
    _validate_dataset(dataset, model)
    codec = LUTParameterization(model, template)
    initial = (
        codec.encode(template)
        if initial_coordinates is None
        else np.asarray(initial_coordinates, dtype=np.float64)
    )
    if initial.shape != (codec.size,) or not np.all(np.isfinite(initial)):
        raise ValueError(f"initial_coordinates must be a finite vector of length {codec.size}")
    lower, upper = _coordinate_bounds(model, template, settings)
    if np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("initial_coordinates lie outside the configured bounds")

    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    devices: list[int] = []
    requested_device = torch.device(settings.device)
    if requested_device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        devices = [requested_device.index or torch.cuda.current_device()]
    try:
        if settings.deterministic:
            torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(settings.seed)
            if requested_device.type == "cuda":
                torch.cuda.manual_seed_all(settings.seed)
            return _fit_pinn_impl(
                model,
                template,
                dataset,
                settings,
                initial,
                lower,
                upper,
            )
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)


__all__ = ["PINNConfig", "fit_pinn"]
