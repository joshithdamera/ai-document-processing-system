from typing import Tuple, Dict
from app.models.enums import DocumentType
import re


class DocumentClassifier:
    """
    Classifies incoming document text into categories:
    - INVOICE
    - RECEIPT
    - ID_CARD
    - RESUME
    - CONTRACT
    - GENERIC
    """

    KEYWORD_MAPPINGS: Dict[DocumentType, list] = {
        DocumentType.INVOICE: [
            "invoice", "invoice number", "amount due", "bill to", "tax invoice",
            "due date", "subtotal", "remit to", "balance due", "unit price"
        ],
        DocumentType.RECEIPT: [
            "receipt", "cashier", "subtotal", "change", "store #", "terminal #",
            "visa", "mastercard", "tendered", "thank you for shopping"
        ],
        DocumentType.ID_CARD: [
            "identification", "identity card", "driver license", "driving licence",
            "date of birth", "dob", "sex", "nationality", "passport", "expires"
        ],
        DocumentType.RESUME: [
            "curriculum vitae", "resume", "experience", "education", "skills",
            "projects", "certifications", "work experience", "bachelor", "master"
        ],
        DocumentType.CONTRACT: [
            "agreement", "contract", "parties hereto", "terms and conditions",
            "governing law", "confidentiality", "indemnification", "whereas"
        ],
    }

    @classmethod
    def classify(cls, text: str) -> Tuple[DocumentType, float]:
        if not text or len(text.strip()) == 0:
            return DocumentType.GENERIC, 0.0

        normalized_text = text.lower()
        scores: Dict[DocumentType, int] = {k: 0 for k in cls.KEYWORD_MAPPINGS}

        for doc_type, keywords in cls.KEYWORD_MAPPINGS.items():
            for kw in keywords:
                # Count keyword matches
                matches = len(re.findall(r"\b" + re.escape(kw) + r"\b", normalized_text))
                scores[doc_type] += matches * 2

        best_type = max(scores, key=scores.get)
        max_score = scores[best_type]

        if max_score < 2:
            return DocumentType.GENERIC, 0.40

        # Calculate a normalized confidence score
        confidence = min(0.95, 0.50 + (max_score * 0.05))
        return best_type, round(confidence, 2)
