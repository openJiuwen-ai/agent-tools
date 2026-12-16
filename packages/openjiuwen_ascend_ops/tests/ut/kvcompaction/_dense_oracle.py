"""Dense materialised oracle used by the parity tests."""

from __future__ import annotations

import math

import torch
from torch.nn import functional


def _spectral_norm_sq(matrix: torch.Tensor, iterations: int = 8) -> torch.Tensor:
    vector = torch.ones(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
    vector = vector / vector.norm()
    for _ in range(iterations):
        vector = matrix @ vector
        vector = vector / vector.norm()
        vector = matrix.T @ vector
        vector = vector / vector.norm()
    return (vector @ (matrix.T @ (matrix @ vector))).clamp_min(0.0)


def _solve_least_squares(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    ridge: float,
    solver: str,
) -> torch.Tensor:
    numeric_rank, num_keys = matrix.shape
    if solver == "pinv":
        if ridge == 0.0:
            return torch.linalg.pinv(matrix) @ rhs
        if numeric_rank >= num_keys:
            gram = matrix.T @ matrix
            gram.diagonal().add_(ridge)
            return torch.linalg.pinv(gram) @ (matrix.T @ rhs)
        gram = matrix @ matrix.T
        gram.diagonal().add_(ridge)
        return matrix.T @ (torch.linalg.pinv(gram) @ rhs)
    if solver == "cholesky":
        if numeric_rank < num_keys:
            gram = matrix @ matrix.T
            gram.diagonal().add_(ridge)
            if ridge == 0.0:
                gram.diagonal().add_(1e-12 * float(gram.diagonal().abs().mean().clamp_min(1e-30)))
            return matrix.T @ torch.linalg.solve(gram, rhs)
        gram = matrix.T @ matrix
        gram.diagonal().add_(ridge)
        return torch.linalg.solve(gram, matrix.T @ rhs)
    if ridge == 0.0:
        return torch.linalg.lstsq(matrix, rhs, driver="gels").solution
    regularization = math.sqrt(ridge) * torch.eye(num_keys, dtype=matrix.dtype, device=matrix.device)
    augmented_matrix = torch.cat((matrix, regularization), dim=0)
    augmented_rhs = torch.cat(
        (
            rhs,
            torch.zeros((num_keys, rhs.shape[1]), dtype=rhs.dtype, device=rhs.device),
        ),
        dim=0,
    )
    return torch.linalg.lstsq(augmented_matrix, augmented_rhs, driver="gels").solution


class DenseAMOracle:
    """Dense ``(num_queries, seq_len)`` AM-HighestAttnKeys oracle for tests."""

    def __init__(
        self,
        *,
        score_method: str = "rms",
        beta_method: str = "nnls",
        c2_method: str = "lsq",
        nnls_iters: int = 2,
        nnls_lower_bound: float | None = math.exp(-3.0),
        nnls_upper_bound: float | None = math.exp(3.0),
        c2_ridge_lambda: float = 0.0,
        c2_solver: str = "lstsq",
        c2_ridge_scale: str = "spectral",
        pooling: str | None = None,
        kernel_size: int = 7,
        nnls_power_iters: int = 8,
    ) -> None:
        self.score_method = score_method
        self.beta_method = beta_method
        self.c2_method = c2_method
        self.nnls_iters = nnls_iters
        self.nnls_lower_bound = nnls_lower_bound
        self.nnls_upper_bound = nnls_upper_bound
        self.c2_ridge_lambda = c2_ridge_lambda
        self.c2_solver = c2_solver
        self.c2_ridge_scale = c2_ridge_scale
        self.pooling = pooling
        self.kernel_size = kernel_size
        self.nnls_power_iters = nnls_power_iters

    def _key_scores(self, scores: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(scores, dim=1)
        if self.score_method == "rms":
            key_scores = torch.sqrt((weights * weights).mean(dim=0))
        elif self.score_method == "mean":
            key_scores = weights.mean(dim=0)
        else:
            key_scores = weights.max(dim=0).values
        if self.pooling is None:
            return key_scores
        pooled = key_scores.unsqueeze(0).unsqueeze(0)
        if self.pooling == "avgpool":
            pooled = functional.avg_pool1d(
                pooled,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                stride=1,
                count_include_pad=False,
            )
        else:
            pooled = functional.max_pool1d(
                pooled,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                stride=1,
            )
        return pooled.squeeze(0).squeeze(0)

    def _compute_beta(
        self,
        scores: torch.Tensor,
        indices: torch.Tensor,
        target: int,
    ) -> torch.Tensor:
        if self.beta_method == "zero":
            return torch.zeros(target, dtype=torch.float32)
        row_max = scores.max(dim=1).values
        exp_scores = torch.exp(scores - row_max[:, None])
        row_z = exp_scores.sum(dim=1)
        design = exp_scores[:, indices]
        values = torch.linalg.lstsq(design, row_z.unsqueeze(1), driver="gels").solution.squeeze(1)
        lower = 1e-12 if self.nnls_lower_bound is None else float(self.nnls_lower_bound)
        values = values.clamp_min(lower)
        if self.nnls_upper_bound is not None:
            values = values.clamp_max(float(self.nnls_upper_bound))
        if self.nnls_iters:
            eta = 1.0 / max(
                float(_spectral_norm_sq(design, iterations=self.nnls_power_iters).item()),
                1e-12,
            )
            for _ in range(self.nnls_iters):
                gradient = design.T @ (design @ values - row_z)
                values = (values - eta * gradient).clamp_min(lower)
                if self.nnls_upper_bound is not None:
                    values = values.clamp_max(float(self.nnls_upper_bound))
        tiny = torch.finfo(torch.float32).tiny
        return torch.log(values.clamp_min(tiny))

    def _ridge_value(self, design: torch.Tensor, num_queries: int) -> float:
        if not self.c2_ridge_lambda:
            return 0.0
        if self.c2_ridge_scale == "spectral":
            spectral = _spectral_norm_sq(design, iterations=self.nnls_power_iters).item()
            return float(self.c2_ridge_lambda) * float(spectral)
        if self.c2_ridge_scale == "frobenius":
            return float(self.c2_ridge_lambda) * float((design * design).sum().item()) / float(num_queries)
        return float(self.c2_ridge_lambda)

    def compute_compacted_cache(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor,
        t: int,
        attention_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Return ``(C1, beta, C2, indices)`` using dense materialisation."""
        target = min(int(t), keys.shape[0])
        inv_sqrt_d = float(keys.shape[1]) ** -0.5
        scores = (queries @ keys.T).to(torch.float32).mul_(inv_sqrt_d)
        if attention_bias is not None:
            bias = attention_bias.to(torch.float32)
            if bias.ndim == 1:
                scores = scores + bias.unsqueeze(0)
            elif bias.shape[0] == 1 or bias.shape[1] == 1 or bias.shape[0] == queries.shape[0]:
                scores = scores + bias
            else:
                raise ValueError(f"unsupported attention_bias shape {tuple(bias.shape)}")

        weights = torch.softmax(scores, dim=1)
        key_scores = self._key_scores(scores)
        indices = torch.topk(key_scores, target, largest=True, sorted=True).indices
        c1 = keys.index_select(0, indices)

        beta = self._compute_beta(scores, indices, target).to(keys.dtype)
        if self.c2_method == "direct":
            c2 = values.index_select(0, indices)
        else:
            beta32 = beta.to(torch.float32)
            design = torch.softmax(
                (queries @ c1.T).to(torch.float32).mul_(inv_sqrt_d) + beta32.unsqueeze(0),
                dim=1,
            )
            values_target = weights @ values.to(torch.float32)
            ridge = self._ridge_value(design, queries.shape[0])
            solver = "lstsq" if self.c2_solver == "auto" else self.c2_solver
            c2 = _solve_least_squares(design, values_target, ridge=ridge, solver=solver).to(values.dtype)

        return c1, beta, c2, [int(index) for index in indices.tolist()]
