from langchain_mistralai import ChatMistralAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
import chromadb
import os

from dotenv import load_dotenv
load_dotenv()

def ask_question(question):

    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    client = chromadb.PersistentClient(path="StudyHelper")

    vector_db = Chroma(
        client=client,
        collection_name="study_helper",
        embedding_function=embedding_model
    )

    retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    docs = retriever.invoke(question)

    if os.getenv("DEBUG", "false").lower() == "true":
        with open("debug.txt", "w", encoding="utf-8") as f:
            f.write("\n===== RETRIEVED CHUNKS =====\n")
            for i, doc in enumerate(docs, start=1):
                f.write(f"\nChunk {i}\n")
                f.write(str(doc.metadata))
                f.write("\n\n")
                f.write(doc.page_content[:1000])
                f.write("\n" + "=" * 50 + "\n")

    context = "\n\n".join(
        [
            f"Page {doc.metadata.get('page', 0)+1}\n{doc.page_content}"
            for doc in docs
        ]
    )

    

    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are StudyHelper AI, an intelligent study assistant.

Rules:
1. Answer only from the provided context.
2. Do not hallucinate.
3. If the answer is not available in the context, say:
   "I could not find the answer in the uploaded study materials."
4. Explain in simple student-friendly language.
5. Use bullet points when appropriate.
"""
        ),
        (
            "human",
            """
Context:
{context}

Question:
{question}

Answer:
"""
        )
    ])

    messages = prompt_template.format_messages(
        context=context,
        question=question
    )

    llm = ChatMistralAI(
        model="mistral-small-latest"
    )

    response = llm.invoke(messages)

    return response.content, docs

