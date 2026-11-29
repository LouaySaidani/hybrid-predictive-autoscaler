"""Module M4 — contrôleurs (MPC, RL) derrière une interface commune."""
from __future__ import annotations

from agent.capacity import CapacityModel
from agent.controllers.base import Controller
from agent.controllers.mpc import MPCController, solve_dp, solve_milp


def make_controller(cfg: dict, capacity: CapacityModel | None = None) -> Controller:
    capacity = capacity or CapacityModel.from_config(cfg)
    kind = cfg["controller"]["type"]
    if kind == "mpc":
        return MPCController.from_config(cfg, capacity)
    if kind == "rl":
        from agent.controllers.rl import RLController

        return RLController.from_config(cfg, capacity)
    raise ValueError(f"contrôleur inconnu : {kind}")


__all__ = ["Controller", "MPCController", "make_controller", "solve_dp", "solve_milp"]
