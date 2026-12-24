from pydantic import BaseModel, Field


class ReportCandidateConfirmation(BaseModel):
    candidate_index: int = Field(ge=0, le=49)
