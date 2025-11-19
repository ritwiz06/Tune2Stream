"""Generic training loop helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterator

import torch


@dataclass
class Trainer:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None

    def train_epoch(
        self,
        dataloader: Iterator[Dict[str, torch.Tensor]],
        loss_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
    ) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        for batch in dataloader:
            self.optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            total_loss += float(loss.item())
            num_batches += 1
        return total_loss / max(num_batches, 1)

    def evaluate(
        self,
        dataloader: Iterator[Dict[str, torch.Tensor]],
        loss_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
    ) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        with torch.no_grad():
            for batch in dataloader:
                loss = loss_fn(batch)
                total_loss += float(loss.item())
                num_batches += 1
        return total_loss / max(num_batches, 1)
