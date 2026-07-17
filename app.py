import os
import shutil
import streamlit as st

from DataBase import create_vectorDB
from RAG import ask_question


# PAGE CONFIG


st.set_page_config(
    page_title="StudyHelper.AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 StudyHelper.AI")
st.caption("Upload study materials and ask questions")


# SESSION STATE


if "messages" not in st.session_state:
    st.session_state.messages = []

if "sources" not in st.session_state:
    st.session_state.sources = []


# LAYOUT


left_col, right_col = st.columns([1, 3])


# LEFT PANEL


with left_col:

    st.subheader("📄 Documents")

    # Reset Project
    if st.button("🔄 Reset Project"):

        if os.path.exists("StudyHelper"):
            shutil.rmtree("StudyHelper")

        if os.path.exists("uploads"):
            shutil.rmtree("uploads")

        st.session_state.messages = []
        st.session_state.sources = []

        st.success("Project Reset Successfully")

        st.rerun()

   

    # Show Uploaded PDFs
    if os.path.exists("uploads"):

        pdf_files = [
            file for file in os.listdir("uploads")
            if file.endswith(".pdf")
        ]

        if pdf_files:

            st.markdown("### Uploaded PDFs")

            for pdf in pdf_files:
                st.write(f"📄 {pdf}")

    # Clear Chat
    if st.button("🗑 Clear Chat"):

        st.session_state.messages = []
        st.session_state.sources = []

        st.rerun()

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file:

        os.makedirs("uploads", exist_ok=True)

        pdf_path = os.path.join(
            "uploads",
            uploaded_file.name
        )

        # Save PDF
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success("PDF Uploaded")

        # Create Vector DB
        if st.button("Create Vector Database"):

            with st.spinner("Creating Embeddings..."):

                if os.path.exists("StudyHelper"):
                    shutil.rmtree("StudyHelper")

                create_vectorDB(pdf_path)

            st.success("✅ Vector Database Created")

            st.rerun()


# RIGHT PANEL


with right_col:

    st.subheader("💬 Chat")

    # Previous Messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if (
                message["role"] == "assistant"
                and message.get("sources")
            ):

                with st.expander("📄 View Source Chunks"):

                    for i, chunk in enumerate(
                        message["sources"],
                        start=1
                    ):

                        source_file = os.path.basename(
                            chunk["source"]
                        )

                        page = chunk["page"]

                        content = chunk["content"]

                        st.markdown(
                            f"**Source {i} — 📄 {source_file} | Page {page}**"
                        )

                        st.code(
                            content,
                            language=None
                        )

                        st.divider()

    question = st.chat_input(
        "Ask a question from your notes..."
    )

    if question:

        if not os.path.exists("StudyHelper"):

            st.error(
                "Please upload a PDF and create a Vector Database first."
            )

        else:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.write(question)

            with st.spinner("Thinking..."):

                try:

                    answer, docs = ask_question(
                        question
                    )

                except Exception as e:

                    answer = (
                        f"⚠️ Something went wrong: {str(e)}"
                    )

                    docs = []

            serialized_sources = []

            seen = set()

            for doc in docs:

                source = doc.metadata.get(
                    "source",
                    "Unknown"
                )

                page = (
                    int(
                        doc.metadata.get(
                            "page",
                            0
                        )
                    ) + 1
                )

                key = f"{source}-{page}"

                if key not in seen:

                    seen.add(key)

                    serialized_sources.append({

                        "source": source,
                        "page": page,
                        "content": doc.page_content.strip()

                    })

            st.session_state.messages.append({

                "role": "assistant",
                "content": answer,
                "sources": serialized_sources

            })

            st.session_state.sources = serialized_sources

            with st.chat_message("assistant"):

                st.write(answer)

                st.info(
                    f"Retrieved {len(serialized_sources)} source chunks"
                )

                if serialized_sources:

                    with st.expander(
                        "📄 View Source Chunks"
                    ):

                        for i, chunk in enumerate(
                            serialized_sources,
                            start=1
                        ):

                            source_file = os.path.basename(
                                chunk["source"]
                            )

                            page = chunk["page"]

                            content = chunk["content"]

                            st.markdown(
                                f"**Source {i} — 📄 {source_file} | Page {page}**"
                            )

                            st.code(
                                content,
                                language=None
                            )

                            st.divider()


# FOOTER


if st.session_state.sources:

    with st.expander(
        "📄 All Source Pages Used"
    ):

        unique_pages = set()

        for chunk in st.session_state.sources:

            source_file = os.path.basename(
                chunk["source"]
            )

            unique_pages.add(
                f"{source_file} — Page {chunk['page']}"
            )

        for page in sorted(unique_pages):

            st.write(
                f"• {page}"
            )