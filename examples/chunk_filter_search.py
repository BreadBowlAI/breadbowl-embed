"""Chunk long documents like the hosted API, index the chunks with metadata, search with a filter.

Loads v1.3 in bfloat16, the hosted service's compute dtype, so the index has the hosted
representation and its vectors can be uploaded to a hosted index with the same representation id.
"""
import os

from breadbowl_embed import BreadBowl, ChunkingConfig

model = BreadBowl.from_pretrained(os.environ.get("BREADBOWL_MODEL", "dotproductx/breadbowl-embed-v1.3"),
                                  dtype="bfloat16")
documents = {
    "octopus": ("Octopuses have three hearts and blue blood. " * 30, {"source": "biology", "year": 2024}),
    "ocean": ("The Pacific is Earth's largest and deepest ocean. " * 30, {"source": "geography", "year": 2021}),
    "plants": ("Plants use sunlight during photosynthesis. " * 30, {"source": "biology", "year": 2019}),
}
config = ChunkingConfig(max_tokens=128, overlap_tokens=16)
ids, texts, metadata = [], [], []
for doc_id, (text, fields) in documents.items():
    for chunk in model.chunk([text], config)[0]:
        ids.append(f"{doc_id}#{chunk.chunk_index}")
        texts.append(chunk.text)
        metadata.append({**fields, "doc_id": doc_id, "char_start": chunk.char_start, "char_end": chunk.char_end})

index = model.index(model.encode_documents(texts), ids=ids, metadata=metadata, storage="float16")
print("representation", index.representation.id)
queries = model.encode_queries(["How many hearts does an octopus have?"])
recent_biology = {"and": [{"field": "source", "op": "eq", "value": "biology"},
                          {"field": "year", "op": "gte", "value": 2020}]}
for hit in index.search(queries, top_k=3, filter=recent_biology)[0]:
    print(hit.id, round(hit.score, 4), hit.metadata["year"])

# Replace one document's chunks and delete another document, as a hosted upsert/delete would.
replacement = "Octopuses have three hearts; two pump blood through the gills. " * 5
chunks = model.chunk([replacement], config)[0]
new_ids = [f"octopus#{c.chunk_index}" for c in chunks]
print(index.upsert(new_ids, model.encode_documents([c.text for c in chunks]),
                   [{"source": "biology", "year": 2026, "doc_id": "octopus"} for _ in chunks]))
stale = [i for i in index.ids_matching({"field": "doc_id", "op": "eq", "value": "octopus"}) if i not in new_ids]
print("removed", index.remove(stale + index.ids_matching({"field": "doc_id", "op": "eq", "value": "plants"})))
print(len(index), "chunks;", [hit.id for hit in index.search(queries, top_k=3)[0]])
