from pydantic import BaseModel, Field
from typing import List

class TransactionInput(BaseModel):
    Time: float = Field(..., description="Number of seconds elapsed between this transaction and the first transaction in the dataset")
    V1: float = Field(..., description="PCA V1 component")
    V2: float = Field(..., description="PCA V2 component")
    V3: float = Field(..., description="PCA V3 component")
    V4: float = Field(..., description="PCA V4 component")
    V5: float = Field(..., description="PCA V5 component")
    V6: float = Field(..., description="PCA V6 component")
    V7: float = Field(..., description="PCA V7 component")
    V8: float = Field(..., description="PCA V8 component")
    V9: float = Field(..., description="PCA V9 component")
    V10: float = Field(..., description="PCA V10 component")
    V11: float = Field(..., description="PCA V11 component")
    V12: float = Field(..., description="PCA V12 component")
    V13: float = Field(..., description="PCA V13 component")
    V14: float = Field(..., description="PCA V14 component")
    V15: float = Field(..., description="PCA V15 component")
    V16: float = Field(..., description="PCA V16 component")
    V17: float = Field(..., description="PCA V17 component")
    V18: float = Field(..., description="PCA V18 component")
    V19: float = Field(..., description="PCA V19 component")
    V20: float = Field(..., description="PCA V20 component")
    V21: float = Field(..., description="PCA V21 component")
    V22: float = Field(..., description="PCA V22 component")
    V23: float = Field(..., description="PCA V23 component")
    V24: float = Field(..., description="PCA V24 component")
    V25: float = Field(..., description="PCA V25 component")
    V26: float = Field(..., description="PCA V26 component")
    V27: float = Field(..., description="PCA V27 component")
    V28: float = Field(..., description="PCA V28 component")
    Amount: float = Field(..., description="Transaction amount")

    class Config:
        json_schema_extra = {
            "example": {
                "Time": 406.0,
                "V1": -2.3122265423263,
                "V2": 1.95199201077798,
                "V3": -1.60985073223253,
                "V4": 3.99790558749458,
                "V5": -0.52218786469442,
                "V6": -1.42654531889816,
                "V7": -2.53738730616147,
                "V8": 1.39165744829395,
                "V9": -2.77008927719433,
                "V10": -2.77227214465915,
                "V11": 3.20203320743516,
                "V12": -2.89990738202931,
                "V13": -0.59522188126868,
                "V14": -4.28925378243178,
                "V15": 0.38972412030282,
                "V16": -1.14074717980649,
                "V17": -2.83005567450437,
                "V18": -0.01682246823397,
                "V19": 0.4169557050379,
                "V20": 0.12691055906147,
                "V21": 0.51723237084178,
                "V22": -0.03504936860529,
                "V23": -0.46521107618238,
                "V24": 0.32019819851452,
                "V25": 0.04451916747317,
                "V26": 0.1778397982844,
                "V27": 0.26114500256728,
                "V28": -0.14327587469899,
                "V29": 0.0, # Not in original but sometimes present
                "Amount": 239.93
            }
        }

class InferenceResponse(BaseModel):
    fraud_probability: float = Field(..., description="Calculated probability that the transaction is fraud")
    is_fraud: bool = Field(..., description="Binary prediction: True if probability >= threshold_used, otherwise False")
    threshold_used: float = Field(..., description="Decision threshold used for classification")
