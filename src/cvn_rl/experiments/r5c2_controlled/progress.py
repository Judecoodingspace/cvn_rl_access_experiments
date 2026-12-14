"""Atomic, read-only-monitorable progress; no Torch dependency."""
from datetime import datetime,timezone
import os
import time
from .protocol import write_json


class Progress:
    def __init__(self,ctx,stage):
        self.path=ctx["root"]/"progress.json";self.started=time.monotonic()
        self.state={"stage":stage,"status":"running","pid":os.getpid(),
                    "started_utc":datetime.now(timezone.utc).isoformat(),
                    "execution_signature":ctx["signature"],"predictor_signature":ctx["predictor_signature"],
                    "research_evidence":ctx["config"]["research_evidence"],"completed":0,"total":0}
        self.update()

    def update(self,**fields):
        self.state.update(fields)
        self.state["updated_utc"]=datetime.now(timezone.utc).isoformat()
        self.state["elapsed_seconds"]=time.monotonic()-self.started
        write_json(self.path,self.state)

    def finish(self,error=None):
        self.update(status="failed" if error else "completed",error=str(error) if error else None)
