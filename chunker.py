from typing import List, Dict

def naive_sentence_chunker(text: str, max_tokens: int = 200) -> List[Dict]:
    """Very naive sentence-based chunker splitting on sentence punctuation and newlines."""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    cur = []
    cur_len = 0
    idx = 0
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        s_len = len(s.split())
        if cur_len + s_len <= max_tokens:
            cur.append(s)
            cur_len += s_len
        else:
            if cur:
                chunks.append({"chunk_id": idx, "text": " ".join(cur)})
                idx += 1
            cur = [s]
            cur_len = s_len
    if cur:
        chunks.append({"chunk_id": idx, "text": " ".join(cur)})
    return chunks

if __name__ == '__main__':
    sample = """This is a test. We will chunk sentences into pieces.\n\nHere is another paragraph. The chunker should keep sentences together where possible."""
    print(naive_sentence_chunker(sample))
