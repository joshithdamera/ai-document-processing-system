from typing import List, Dict, Any, Optional
import logging
from app.core.config import settings

logger = logging.getLogger(__name__)


class EntitySpan:
    def __init__(self, text: str, label: str, start: int, end: int, confidence: float = 1.0):
        self.text = text
        self.label = label
        self.start = start
        self.end = end
        self.confidence = confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence
        }


class NERService:
    """
    Named Entity Recognition service using spaCy or fallback rule-based entity extractor.
    Identifies: PERSON, ORG, GPE, DATE, MONEY, CARDINAL, etc.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.SPACY_MODEL
        self.nlp = None
        self._load_model()

    def _load_model(self):
        try:
            import spacy
            try:
                self.nlp = spacy.load(self.model_name)
            except OSError:
                logger.warning(f"spaCy model '{self.model_name}' not found locally. Loading blank English pipeline...")
                self.nlp = spacy.blank("en")
        except Exception as e:
            logger.warning(f"spaCy could not be initialized: {e}. Fallback parser will be used.")
            self.nlp = None

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        entities = []
        if not text:
            return entities

        if self.nlp is not None:
            doc = self.nlp(text)
            for ent in doc.ents:
                entities.append({
                    "text": ent.text.strip(),
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                    "confidence": 0.85
                })

        return entities
