Ryze is an SWE resume analysis app that checks a resume against a job description, then suggests improvements based on other SWE resumes.
  

Run `streamlit run app.py` to get started.
  

ResumeData.csv is [from here](https://github.com/noran-mohamed/Resume-Classification-Dataset/) (Preprocessed_Data.csv). I removed resumes with non-SWE categories, but the remaining count still amounts to ~4K. You can add to this or replace with your own, but ensure the columns are "Category" and "Text" in the new CSV.