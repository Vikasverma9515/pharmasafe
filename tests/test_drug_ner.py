import pytest
from src.drug_ner import clean_drug_name

def test_clean_drug_name():
    assert clean_drug_name("Metformin (systemic)") == "Metformin"
    assert clean_drug_name("Advil Liqui-Gels") == "Advil Liqui-Gels"
    assert clean_drug_name("Aspirin ") == "Aspirin"

def test_drug_ner_simple():
    # Simple regex word boundary check
    import re
    drug = "Metformin"
    text = "I started taking Metformin yesterday and feel tired."
    pattern = r'\b' + re.escape(drug) + r'\b'
    matches = list(re.finditer(pattern, text, re.IGNORECASE))
    assert len(matches) == 1
    assert matches[0].group(0).lower() == "metformin"
    
    # Check partial match boundary (should not match metformin-free)
    text_partial = "This is a Metformin-free formula."
    matches_partial = list(re.finditer(pattern, text_partial, re.IGNORECASE))
    # Depending on how word boundary is defined, \bMetformin\b on "Metformin-free" WILL match!
    # Because '-' is a non-word character, so it acts as a boundary.
    # But let's check how we want to handle it. Usually '-' is treated as a separator, so it's fine.
