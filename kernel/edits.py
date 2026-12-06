import torch


class EditError(ValueError):
    pass


class LowRankEdits:
    def __init__(self, shapes: dict[str, tuple[int, int]], rank: int, device: torch.device):
        self.shapes = shapes
        self.rank = rank
        self.device = device
        self.factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def add(self, name: str, u, v) -> int:
        out_dim, in_dim = self.shape_of(name)
        u = as_matrix(u, out_dim, "u", self.device)
        v = as_matrix(v, in_dim, "v", self.device)
        if u.shape[1] != v.shape[1]:
            raise EditError(f"u has {u.shape[1]} columns but v has {v.shape[1]}; they must match.")
        if not (torch.isfinite(u).all() and torch.isfinite(v).all()):
            raise EditError("u and v must contain only finite values.")
        old_u, old_v = self.factors.get(name, (u[:, :0], v[:, :0]))
        used = old_u.shape[1] + u.shape[1]
        if used > self.rank:
            left = self.rank - old_u.shape[1]
            raise EditError(f"{name} would use rank {used}, but the limit is {self.rank} per weight ({left} left). Call reset_target() to start over.")
        self.factors[name] = (torch.cat([old_u, u], dim=1), torch.cat([old_v, v], dim=1))
        return used

    def shape_of(self, name: str) -> tuple[int, int]:
        if name not in self.shapes:
            example = next(iter(self.shapes))
            raise EditError(f"'{name}' cannot be edited. Editable weights are the MLP down-projections, for example '{example}'.")
        return self.shapes[name]

    def clear(self) -> None:
        self.factors.clear()

    def delta(self, name: str) -> torch.Tensor:
        u, v = self.factors[name]
        return u @ v.T

    def output_change(self, name: str, inputs: torch.Tensor) -> torch.Tensor | None:
        if name not in self.factors:
            return None
        u, v = self.factors[name]
        return (inputs.to(torch.float32) @ v) @ u.T


def as_matrix(value, rows: int, label: str, device: torch.device) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise EditError(f"{label} must be a tensor.")
    matrix = value.detach().to(device=device, dtype=torch.float32)
    if matrix.dim() == 1:
        matrix = matrix.unsqueeze(1)
    if matrix.dim() != 2 or matrix.shape[0] != rows:
        raise EditError(f"{label} must have shape [{rows}, k] (or [{rows}] for rank 1), got {list(value.shape)}.")
    return matrix


def factor_rank(u: torch.Tensor, v: torch.Tensor) -> int:
    _, r_u = torch.linalg.qr(u.double().cpu())
    _, r_v = torch.linalg.qr(v.double().cpu())
    return int(torch.linalg.matrix_rank(r_u @ r_v.T))
