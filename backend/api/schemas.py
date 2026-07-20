from pydantic import BaseModel, Field

class EmailRequest(BaseModel):
    """Schema for the incoming request payload."""
    text: str = Field(..., title="Email Text", description="The raw content of the email to be classified.", min_length=5)

class PredictionResponse(BaseModel):
    """Schema for the outgoing response payload."""
    prediction: str
    confidence: float
    features_extracted: dict