from app.services.nlp.patterns import PatternExtractor
from app.services.nlp.classifier import DocumentClassifier
from app.models.enums import DocumentType


def test_pattern_extraction_invoice():
    sample_text = """
    TAX INVOICE
    Acme Corporation
    Invoice No: INV-2024-9981
    Date: 2024-03-15
    Customer Email: billing@example.com
    Phone: (555) 123-4567

    Subtotal: $1,250.00
    Tax: $125.00
    Total Amount: $1,375.00
    """

    patterns = PatternExtractor.extract_all(sample_text)
    assert "invoice_number" in patterns
    assert "INV-2024-9981" in patterns["invoice_number"]

    assert "total_amount" in patterns
    assert "$1,375.00" in patterns["total_amount"]

    assert "email" in patterns
    assert "billing@example.com" in patterns["email"]

    assert "phone" in patterns
    assert "(555) 123-4567" in patterns["phone"]


def test_document_classification():
    invoice_text = "INVOICE #9823 Bill To: Acme Inc. Amount Due: $450.00 Due Date: Nov 10"
    doc_type, conf = DocumentClassifier.classify(invoice_text)
    assert doc_type == DocumentType.INVOICE
    assert conf >= 0.5

    resume_text = "CURRICULUM VITAE Education: B.S. Computer Science Experience: Senior Engineer"
    doc_type, conf = DocumentClassifier.classify(resume_text)
    assert doc_type == DocumentType.RESUME

    receipt_text = "Store #402 Cashier: John Thank you for shopping! Total: $14.99 Tendered: Cash"
    doc_type, conf = DocumentClassifier.classify(receipt_text)
    assert doc_type == DocumentType.RECEIPT


def test_key_value_extraction():
    text = """
    Invoice Number: INV-1002
    Customer Name: Alice Johnson
    Payment Terms: Net 30
    """
    kv = PatternExtractor.extract_key_values(text)
    assert kv.get("Invoice Number") == "INV-1002"
    assert kv.get("Customer Name") == "Alice Johnson"
    assert kv.get("Payment Terms") == "Net 30"
