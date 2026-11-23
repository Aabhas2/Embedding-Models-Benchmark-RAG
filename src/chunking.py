"""
Chunking module for splitting documents into smaller pieces. 

Two strategies: 
1. Fixed-size chunking: split by token count with configurable overlap. 
2. Sentence-based chunking: split at sentence boundaries up to a word limit. 

"""

from __future__ import annotations 

import nltk 

nltk.download("punkt_tab", quiet=True) 

# 1. Fixed-size chunking 

def fixed_size_chunk(
    text: str, 
    chunk_size: int = 256, 
    overlap: int = 50, 
) -> list[str]:
    """
    Split `text` into chunks of `chunk_size` tokens with `overlap` tokens shared between consecutive chunks. 

    Tokens are defined as whitespace-separated words (a simple but robust approach that avoids depending on a specific tokenizer). 

    Parameters: 
    -----------
    text : str 
        The document text to chunk. 
    chunk_size : int 
        Maximum number of tokens per chunk (default 256). 
    overlap : int 
        Number of tokens repeated at the start of each subsequent chunk (default 50). Must be less than `chunk_size`. 

    Returns 
    -----------
    list[str] 
        A list of text chunks. Returns the original text in a single-element list if it is shorted than `chunk_size` tokens.  
    """
    if overlap >= chunk_size: 
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})"
        )
    
    tokens = text.split() 

    if len(tokens) <= chunk_size: 
        return [text] 

    chunks: list[str] = [] 
    step = chunk_size - overlap 
    start = 0 

    while start < len(tokens): 
        end = start + chunk_size
        chunk_tokens = tokens[start:end] 
        chunks.append(" ".join(chunk_tokens))

        # If all tokens are consumed. Stop. 
        if end >= len(tokens): 
            break 
        
        start += step 

    return chunks 


# 2. Sentence-based chunking 

def sentence_based_chunk(
    text: str, 
    max_words: int = 256, 
) -> list[str]: 
    """
    Split `text` at sentence boundaries, grouping consecutive sentences until adding the next sentnece would exceed `max_words`. 

    Uses ``nltk.sent_tokenize`` for sentnece detection, which handles abbreivations and decimal numbers better than naive period-splitting. 

    Parameters 
    ----------
    text : str 
        The document text to chunk 
    max_words : int
        Soft upper limit on the number of words per chunk (default 256). A single sentence longer than `max_words` becomes its own chunk. 

    Returns 
    ----------
    list[str] 
        A list of text chunks, each composed of one or more complete sentences.
    """
    sentences = nltk.sent_tokenize(text) 

    if not sentences: 
        return [] 

    chunks: list[str] = [] 
    current_sentences: list[str] = [] 
    current_word_count = 0 

    for sentence in sentences: 
        sentence_word_count = len(sentence.split())

        if current_sentences and current_word_count + sentence_word_count > max_words: 
            chunks.append(" ".join(current_sentences)) 
            current_sentences = [] 
            current_word_count = 0 

        current_sentences.append(sentence) 
        current_word_count += sentence_word_count 

    if current_sentences: 
        chunks.append(" ".join(current_sentences))

    return chunks 