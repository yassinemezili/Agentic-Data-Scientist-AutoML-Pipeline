from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

TaskType = Literal["auto", "binary_classification", "multiclass_classification", "regression"]


class RunRequest(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=64)
    objective: str = Field(max_length=2000)
    target: Optional[str] = None
    task_type: TaskType = "auto"
    project_name: Optional[str] = Field(default=None, max_length=120)

    @field_validator("objective")
    @classmethod
    def objective_ok(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("objective must be at least 3 characters")
        return v
