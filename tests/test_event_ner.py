import pytest

def test_event_ner_matching():
    import re
    # Test matching side effect terms with word boundaries
    event = "headache"
    pattern = r'\b' + re.escape(event) + r'\b'
    
    text = "The medicine gave me a severe headache."
    matches = list(re.finditer(pattern, text, re.IGNORECASE))
    assert len(matches) == 1
    assert matches[0].group(0).lower() == "headache"
    
    # Should not match "headaches" (plural) unless we have plural in lexicon
    text_plural = "I suffer from headaches."
    matches_plural = list(re.finditer(pattern, text_plural, re.IGNORECASE))
    assert len(matches_plural) == 0
