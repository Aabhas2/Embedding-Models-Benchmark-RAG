from beir.datasets.data_loader import GenericDataLoader 
import chromadb 
from sentence_transformers import SentenceTransformer 
from ollama import chat 

def main() -> None: 
    corpus, _, _ = GenericDataLoader(
        data_folder="data/beir/scifact" 
    ).load(split="test") 

    client = chromadb.PersistentClient(path="data/chroma_bge_base") 
    collection = client.get_or_create_collection(
        name="scifact_bge_base", 
        metadata={"hnsw:space": "cosine"}, 
    )

    existing_count = collection.count() 
    if existing_count not in (0, len(corpus)): 
        raise RuntimeError(
            f"Index has {existing_count} documents; expected 0 or {len(corpus)}"
        )
    model = SentenceTransformer("BAAI/bge-base-en-v1.5") 
    if existing_count == 0: 
        doc_ids = list(corpus) 
        batch_size = 64 

        for start in range(0, len(doc_ids), batch_size): 
            batch_ids = doc_ids[start : start + batch_size] 
            batch_docs = [
                f"{corpus[doc_id].get('title', '')} "
                f"{corpus[doc_id].get('text', '')}".strip() 
                for doc_id in batch_ids 
            ]
            batch_embeddings = model.encode(
                batch_docs, 
                batch_size=batch_size, 
                normalize_embeddings=True, 
                show_progress_bar=False, 
            ).tolist() 
            collection.add(
                ids=batch_ids, 
                documents=batch_docs, 
                metadatas=[
                    {"title": corpus[doc_id].get("title", "")} 
                    for doc_id in batch_ids 
                ], 
                embeddings=batch_embeddings, 
            )

    if collection.count() != len(corpus): 
        raise RuntimeError("Chroma index count does not match the SciFact corpus") 

    while True: 
        query_text = input("\nAsk a SciFact question (or type 'quit): ").strip() 

        if query_text.casefold() in {"quit", "exit"}: 
            break 
        if not query_text: 
            continue 

        query_embedding = model.encode(
            [
                "Represent this sentence for searching relevant passages: " 
                + query_text 
            ], 
            normalize_embeddings=True, 
        ).tolist() 

        matches = collection.query(
            query_embeddings=query_embedding,  
            n_results=3, 
            include=["documents", "metadatas", "distances"], 
        )

        retrieved = list(
            zip(
                matches["ids"][0], 
                matches["documents"][0], 
                matches["metadatas"][0], 
            )
        )

        context = "\n\n".join(
            f"[{doc_id}] {metadata.get('title', 'Untitled')}\n{document}" 
            for doc_id, document, metadata in retrieved 
        )

        response = chat(
            model="qwen2.5vl:7b", 
            messages=[
                {
                    "role": "system", 
                    "content": (
                        "Answer using only the supplied context. If the context contradicts the "
                        "question's premise, say so clearly and state what the context supports. "
                        "If it neither supports nor contradicts the claim, say the evidence is " 
                        "insufficient. Cite supporting document IDs in square brackets, like [123]. "
                        "Do not assume thequestion's claim is true."
                    ), 
                }, 
                {
                    "role": "user", 
                    "content": (
                        f"Question: {query_text}\n\n" 
                        f"Retrieved context:\n{context}"
                    ),
                },
            ],
        )

        print("\nAnswer:")
        print(response.message.content) 

        print("\nRetrieved sources:")
        for rank, (doc_id, _, metadata) in enumerate(retrieved, start=1): 
            print(f"{rank}. {metadata.get('title', 'Untitled')} [{doc_id}]")
    
    print(f"Chroma index ready: {collection.count()} documents") 
    

if __name__ == "__main__": 
    main() 