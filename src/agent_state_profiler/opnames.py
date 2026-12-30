"""Operation names that changed, so the analyses read runs traced before and after a rename.

    canon(op) -> the current name of a traced operation

Every analysis module passes the 'operation' field of a trace event through canon() before
matching it against operation names.

2026-12-21: Mem0's embedding function and the HTTP call inside it were named after the
library ('embedding.local' / 'embedding.openai'), which read as if they used OpenAI's
service; both go to the run's own embedding server. Now:
  mem0.embed       Mem0's OpenAIEmbedding.embed (its own code: prepares the text)
  embedding.http   the OpenAI-SDK embeddings.create HTTP request to the embedding server
"""
RENAMED = {'embedding.local': 'mem0.embed', 'embedding.openai': 'embedding.http'}


def canon(op):
    """The current name of operation `op` (unchanged when it was never renamed; None stays None)."""
    if not op:
        return op
    return RENAMED.get(op, op)
