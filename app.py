import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("CV ↔ Job Matching Tool")

def extract_text_from_pdf(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def compute_similarity(jd, cvs):
    vectorizer = TfidfVectorizer(stop_words="english")
    docs = [jd] + cvs
    tfidf_matrix = vectorizer.fit_transform(docs)
    scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    return scores

jd_file = st.file_uploader("Upload Job Description (PDF)", type=["pdf"])
cv_files = st.file_uploader("Upload CVs (PDF)", type=["pdf"], accept_multiple_files=True)

if jd_file and cv_files:
    jd_text = extract_text_from_pdf(jd_file)

    cv_texts = []
    filenames = []

    for file in cv_files:
        text = extract_text_from_pdf(file)
        cv_texts.append(text)
        filenames.append(file.name)

    scores = compute_similarity(jd_text, cv_texts)

    results = pd.DataFrame({
        "CV": filenames,
        "Score": scores
    }).sort_values(by="Score", ascending=False)

    st.write("### Ranking")
    st.dataframe(results)

    csv = results.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, "results.csv", "text/csv")