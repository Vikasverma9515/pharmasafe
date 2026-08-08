import pytest
from src.relation_linker import split_into_sentences, get_sentence_idx

def test_split_into_sentences():
    text = "First sentence. Second sentence! Third sentence? Fourth sentence."
    sentences = split_into_sentences(text)
    assert len(sentences) == 4
    # Check that sentences capture indices correctly
    s1_text = text[sentences[0][0]:sentences[0][1]]
    assert "First sentence." in s1_text

def test_relation_distance():
    # Drug span at [0, 9] (Metformin), Event span at [23, 29] (nausea)
    d_start, d_end = 0, 9
    e_start, e_end = 23, 29
    
    # Metformin is before nausea, so distance = e_start - d_end
    distance = e_start - d_end
    assert distance == 14
