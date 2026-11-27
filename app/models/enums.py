import enum


class DocumentStatus(str, enum.Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class DocumentType(str, enum.Enum):
    INVOICE = "INVOICE"
    RECEIPT = "RECEIPT"
    ID_CARD = "ID_CARD"
    RESUME = "RESUME"
    CONTRACT = "CONTRACT"
    GENERIC = "GENERIC"
