import streamlit as st
import pandas as pd
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)

st.title("AI Resume Screening System")
st.write("Smart Resume Analysis using Python and Machine Learning")

st.subheader("1. Job Description")

job_description = st.text_area(
    "Enter job requirements",
    height=150
)

st.subheader("2. Upload Resumes")

uploaded_files = st.file_uploader(
    "Upload PDF resumes",
    type=["pdf"],
    accept_multiple_files=True
)

skills_list = [
    "Python", "Java", "Machine Learning",
    "Deep Learning", "SQL", "HTML", "CSS",
    "JavaScript", "Communication", "Data Analysis",
    "C++", "Django", "Flask", "Excel",
    "Artificial Intelligence", "NLP"
]

def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text

def extract_skills(text):
    found_skills = []

    for skill in skills_list:
        if skill.lower() in text.lower():
            found_skills.append(skill)

    return found_skills

if st.button("Screen Resumes"):

    if not job_description.strip():
        st.warning("Enter job description.")

    elif not uploaded_files:
        st.warning("Upload at least one resume.")

    else:
        results = []

        for file in uploaded_files:

            try:
                resume_text = extract_text(file)

                if not resume_text.strip():
                    st.warning(f"No readable text in {file.name}")
                    continue

                documents = [
                    job_description,
                    resume_text
                ]

                vectorizer = TfidfVectorizer(
                    stop_words="english"
                )

                matrix = vectorizer.fit_transform(documents)

                score = cosine_similarity(
                    matrix[0:1],
                    matrix[1:2]
                )[0][0] * 100

                resume_skills = extract_skills(resume_text)
                job_skills = extract_skills(job_description)

                matched_skills = [
                    skill for skill in job_skills
                    if skill in resume_skills
                ]
                missing_skills=[
                    skill for skill in job_skills
                    if skill not in resume_skills
                ]

                results.append({
                    "Candidate": file.name,
                    "Matching Score (%)": round(score, 2),
                    "Resume Skills": ", ".join(resume_skills),
                    "Matched Skills": ", ".join(matched_skills),
                    "Missing Skills":",".join(missing_skills)
                })

            except Exception as e:
                st.error(f"Error: {file.name} - {e}")

        if results:

            df = pd.DataFrame(results)

            df = df.sort_values(
                by="Matching Score (%)",
                ascending=False
            ).reset_index(drop=True)

            df.insert(0, "Rank", range(1, len(df) + 1))

            st.subheader("3. Candidate Ranking")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("4. Screening Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Resumes", len(df))

            col2.metric(
                "Highest Score",
                f"{df['Matching Score (%)'].max()}%"
            )

            col3.metric(
                "Average Score",
                f"{df['Matching Score (%)'].mean():.2f}%"
            )

            st.subheader("5. Download Report")

            st.download_button(
                label="Download CSV Report",
                data=df.to_csv(index=False),
                file_name="resume_screening_report.csv",
                mime="text/csv"
            )

            st.success("Resume screening completed!")

            st.info(
                "Scores indicate text similarity only. "
                "They should not be used as the sole basis "
                "for hiring decisions."
            )
