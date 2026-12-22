import asyncio
import os
from pydantic import BaseModel
from papertrail.llm import ModelConfig, get_chat_model, get_embedder


class ReplySchema(BaseModel):
    topic: str


def test_offline_chat():
    print("--- 1. Offline Fake Chat ---")
    fake = get_chat_model("fake:demo")
    print("Chat:", fake.chat("Hello").text)
    print("Stream:", "".join(c.delta for c in fake.chat_stream("Hi")))
    print("Batch:", [r.text for r in fake.chat_batch(["One", "Two"])])
    print("Async:", asyncio.run(fake.achat("Async hi")).text)

    json_fake = get_chat_model(
        "fake:json", extra={"responses": ['{"topic": "RAG"}']}
    )
    print("Structured:", json_fake.chat_structured("Give topic", ReplySchema))


def test_live_openrouter():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("\n--- 2. Skipped Live Test (set OPENROUTER_API_KEY to run) ---")
        return

    print("\n--- 2. Live OpenRouter Chat ---")
    chat = get_chat_model(
        ModelConfig(
            provider="openai_compat",
            model="openai/gpt-4o-mini",  # swap to any OpenRouter model
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
    )
    res = chat.chat("Reply with just: working", max_tokens=20)
    print("Chat:", res.text, "| Tokens:", res.usage.total_tokens)
    print("Stream:", "".join(c.delta for c in chat.chat_stream("Say hi", max_tokens=20)))

    print("\n--- 3. Live OpenRouter Embeddings ---")
    embedder = get_embedder(
        ModelConfig(
            provider="openai_compat",
            model="openai/text-embedding-3-small",
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
    )
    q_vec = embedder.embed_query("What is PaperTrail?")
    d_vecs = embedder.embed_documents(["Doc 1", "Doc 2"])
    print("Dimensions:", embedder.dimensions)
    print("Query vector length:", len(q_vec))
    print("Doc vectors count:", len(d_vecs))


if __name__ == "__main__":
    test_offline_chat()
    test_live_openrouter()