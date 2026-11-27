import re
from typing import Dict, List, Optional, Tuple


class PatternExtractor:
    """
    High-precision Regex patterns for common financial, commercial, and personal document fields.
    """

    PATTERNS = {
        "email": r"\b[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\b",
        "phone": r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
        "date": r"(?:\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b|\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b)",
        "invoice_number": r"(?i)\binvoice\s*(?:no|number|#)?[:.\s]+([a-z0-9\-_/]+)",
        "total_amount": r"(?i)\b(?:total(?:\s+amount)?|amount\s+due|grand\s+total|balance\s+due)[:\s]*([$€£₹]?\s*[\d,]+\.\d{2})",
        "subtotal": r"(?i)\b(?:subtotal|sub-total|sub\s+total)[:\s]*([$€£₹]?\s*[\d,]+\.\d{2})",
        "tax_amount": r"(?i)\b(?:tax|vat|gst)[:\s]*([$€£₹]?\s*[\d,]+\.\d{2})",
        "tax_id": r"(?i)\b(?:tax\s+id|vat\s+id|ein|gstin)[:\s]*([a-z0-9\-]+)",
        "purchase_order": r"(?i)\b(?:po\s*#?|p\.o\.\s*#?|purchase\s+order)[:\s]*([a-z0-9\-]+)",
    }

    @classmethod
    def extract_all(cls, text: str) -> Dict[str, List[str]]:
        results: Dict[str, List[str]] = {}
        for key, pattern in cls.PATTERNS.items():
            matches = re.findall(pattern, text)
            if matches:
                # Clean up matches if tuples were returned from groups
                clean_matches = []
                for m in matches:
                    val = m if isinstance(m, str) else m[0]
                    val = val.strip().strip(":").strip()
                    if val and val not in clean_matches:
                        clean_matches.append(val)
                if clean_matches:
                    results[key] = clean_matches
        return results

    @classmethod
    def extract_key_values(cls, text: str) -> Dict[str, str]:
        """
        Generic heuristic key-value extractor for lines with 'Key : Value' structure.
        """
        kv_pairs = {}
        lines = text.split("\n")
        kv_regex = re.compile(r"^([^:]{2,30}):\s*(.+)$")

        for line in lines:
            line_str = line.strip()
            match = kv_regex.match(line_str)
            if match:
                k = match.group(1).strip()
                v = match.group(2).strip()
                if len(v) > 0 and len(k) < 35:
                    kv_pairs[k] = v

        return kv_pairs
