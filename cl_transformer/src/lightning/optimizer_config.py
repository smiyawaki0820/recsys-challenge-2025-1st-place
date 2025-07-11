from typing import Literal

from pydantic import BaseModel, Field
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class LRSchedulerConfig(BaseModel):
    scheduler: LRScheduler
    interval: Literal["epoch", "step"] = Field(
        default="epoch",
        description=(
            "The unit of the scheduler's step size, could also be 'step'. "
            "'epoch' updates the scheduler on epoch end whereas 'step' "
            "updates it after a optimizer update."
        ),
    )
    frequency: int = Field(
        default=1,
        description=(
            "How many epochs/steps should pass between calls to "
            "`scheduler.step()`. 1 corresponds to updating the learning "
            "rate after every epoch/step."
        ),
    )
    monitor: str = Field(
        default="val_loss",
        description="Metric to to monitor for schedulers like `ReduceLROnPlateau`",
    )
    strict: bool = Field(
        default=True,
        description=(
            "If set to `True`, will enforce that the value specified 'monitor' "
            "is available when the scheduler is updated, thus stopping "
            "training if not found. If set to `False`, it will only produce a warning"
        ),
    )
    name: str | None = Field(
        default=None,
        description=(
            "If using the `LearningRateMonitor` callback to monitor the "
            "learning rate progress, this keyword can be used to specify "
            "a custom logged name"
        ),
    )

    class Config:
        arbitrary_types_allowed = True


class OptimizerConfig(BaseModel):
    optimizer: Optimizer
    lr_scheduler: LRSchedulerConfig | None

    class Config:
        arbitrary_types_allowed = True

    def dict(self) -> dict:
        result = {"optimizer": self.optimizer}
        if self.lr_scheduler is not None:
            result["lr_scheduler"] = self.lr_scheduler.dict()
        return result
