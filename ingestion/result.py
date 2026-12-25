"""Keep existing iterable clients compatible while preserving request outcomes."""
from typing import Literal
from pydantic import BaseModel


class Outcome(BaseModel):
    status: Literal["ok", "failed", "rate_limited", "partial", "disabled"]


class Batch(list):
    def __init__(self, rows=(), status="ok"):
        super().__init__(rows)
        self.status = Outcome(status=status).status
