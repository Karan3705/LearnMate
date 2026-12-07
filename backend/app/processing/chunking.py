def _split_text(text, chunk_size=1400, chunk_overlap=200):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])

        if end >= len(text):
            break

        start = end - chunk_overlap

    return chunks


def chunk_documents(documents, chunk_size=1400):
    chunks = []

    for doc in documents:
        text = doc["text"]
        metadata = doc["metadata"]

        for split in _split_text(text, chunk_size=chunk_size, chunk_overlap=200):
            chunks.append({
                "text": split,
                "metadata": metadata,
            })

    return chunks