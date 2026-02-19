import json
import numpy as np
from openai import OpenAI
from pypdf import PdfReader
from dotenv import load_dotenv
import os
import hashlib
# -------------------------------
# Load API key from .env
# -------------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------------------
# Step 1: Extract PDF Text
# -------------------------------
def extract_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + " "
    return text

policy_text = extract_pdf_text("./policies/all_policy.pdf")
policy_text = policy_text.replace("\n", " ").replace("\r", " ").strip()

# -------------------------------
# Step 2: Chunk Text
# -------------------------------
def chunk_text(text, max_length=800):
    words = text.split(" ")
    chunks = []
    current_chunk = ""
    for word in words:
        if len(current_chunk.split(" ")) + len(word.split(" ")) < max_length:
            current_chunk += word + " "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = word + " "
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

chunks = chunk_text(policy_text)


# -------------------------------
# Step 3: Create Embeddings (with auto-refresh)
# -------------------------------
def get_pdf_hash(pdf_path):
    """Generate a hash of the PDF file to detect changes."""
    with open(pdf_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def create_embeddings(chunks):
    embeddings = []
    for chunk in chunks:
        resp = client.embeddings.create(
            model="text-embedding-3-small",
            input=chunk
        )
        embeddings.append(resp.data[0].embedding)
    return embeddings

def load_or_refresh_embeddings(pdf_path, chunks):
    """Load embeddings from cache, or regenerate if PDF has changed."""
    current_hash = get_pdf_hash(pdf_path)

    if os.path.exists("embeddings.json"):
        with open("embeddings.json", "r") as f:
            stored = json.load(f)

        # If hash matches, use cached embeddings
        if stored.get("pdf_hash") == current_hash:
            print("✅ Embeddings are up to date.")
            return stored["chunks"], stored["embeddings"]
        else:
            print("🔄 PDF has changed — refreshing embeddings...")
    else:
        print("📄 No cache found — generating embeddings for the first time...")

    # Regenerate
    embeddings = create_embeddings(chunks)
    with open("embeddings.json", "w") as f:
        json.dump({
            "pdf_hash": current_hash,
            "chunks": chunks,
            "embeddings": embeddings
        }, f)

    print("✅ Embeddings saved.")
    return chunks, embeddings

PDF_PATH = "./policies/all_policy.pdf"
policy_text = extract_pdf_text(PDF_PATH)
policy_text = policy_text.replace("\n", " ").replace("\r", " ").strip()
chunks = chunk_text(policy_text)
chunks, embeddings = load_or_refresh_embeddings(PDF_PATH, chunks)

# -------------------------------
# Step 4: Similarity Function
# -------------------------------
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# -------------------------------
# Step 5: Retrieve Top Chunks
# -------------------------------
def retrieve_chunks(question, chunks, embeddings, top_k=5):
    q_embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=question
    ).data[0].embedding

    similarities = [cosine_similarity(q_embedding, emb) for emb in embeddings]
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    top_chunks = [chunks[i] for i in top_indices]

    # Optional debug: print retrieved chunks
    # for i, c in enumerate(top_chunks):
    #     print(f"Chunk {i+1}:\n{c}\n{'-'*40}")

    return top_chunks

# -------------------------------
# Step 6: Generate Answer from GPT
# -------------------------------
def answer_question(question):
    # Retrieve top chunks (currently optional for 3-page PDF)
    top_chunks = retrieve_chunks(question, chunks, embeddings)
    
    # For small PDFs, use all chunks as context to ensure GPT sees everything
    context = "\n\n".join(chunks)

    messages = [
        {"role": "system", "content": (
           "You are an HR policy assistant. Answer strictly using the provided HR policy. "
           "Do not use outside knowledge. If the question is casual conversation (e.g., 'hello'), respond politely and conversationally."
           "If the question is about the policy and the information is not explicitly stated or logically derivable, reply: 'This information is not specified in the policy'. Be clear, professional, and concise."

        )},
        {"role": "user", "content": f"Policy:\n{context}\n\nQuestion: {question}"}
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        presence_penalty=0.0,
        temperature=0.2,
           frequency_penalty=0.0 
    )

    return response.choices[0].message.content.strip()

# -------------------------------
# Step 7: Demo Interactive Loop
# -------------------------------
if __name__ == "__main__":
    print("HR Policy Assistant (type 'exit' to quit)")
    while True:
        question = input("\nAsk a question: ")
        if question.lower() in ["exit", "quit"]:
            break
        answer = answer_question(question)
        print("\nAnswer:", answer)
