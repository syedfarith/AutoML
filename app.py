import streamlit as st
import pandas as pd
import joblib
import os
from groq import Groq
import re
import traceback

# ----------------------------
# Initialize LLM Client
# ----------------------------
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ----------------------------
# Utility Functions
# ----------------------------
def clean_llm_code(code: str) -> str:
    """Remove Markdown-style code fences"""
    code = re.sub(r"^```python\s*", "", code)
    code = re.sub(r"```$", "", code)
    return code.strip()

def exec_llm_pipeline(code: str):
    """Safely execute LLM-generated Python code with sklearn fixes"""
    # Fix deprecated OneHotEncoder parameter
    code = re.sub(r"sparse\s*=\s*\w+", "sparse_output=False", code)
    # Remove any unsupported args like 'squared=False' for metrics
    code = re.sub(r"squared\s*=\s*\w+", "", code)
    
    try:
        exec(code, globals())
    except TypeError as te:
        st.warning(f"TypeError during execution: {te}\nTrying fallback...")
        # Remove all arguments in function calls as a last resort
        code_fixed = re.sub(r"\([\w\s=,]*\)", "()", code)
        try:
            exec(code_fixed, globals())
        except Exception as e:
            st.error("Failed even after fallback.")
            traceback.print_exc()
    except Exception as e:
        st.error("Execution failed.")
        traceback.print_exc()

def generate_pipeline_with_csv(user_query: str) -> str:
    """Generate synthetic dataset + ML pipeline using LLM"""
    prompt = f"""
You are an expert AutoML Python engineer.
The user said: "{user_query}".
Write complete Python code that:
1. Generates a synthetic dataset appropriate for the task and saves it as 'synthetic_dataset.csv'.
2. Reads the CSV into a pandas DataFrame.
3. Preprocesses the data.
4. Trains multiple ML models.
5. Evaluates models and prints metrics.
6. Saves the best model as 'best_model.pkl'.
7. Prints sample predictions.
Only return Python code — do not add explanations or Markdown.
"""
    response = client.chat.completions.create(
        model="groq/compound-mini",
        messages=[
            {"role": "system", "content": "You are an expert AutoML Python engineer."},
            {"role": "user", "content": prompt}
        ]
    )
    raw_code = response.choices[0].message.content
    reasoning = response.choices[0].message.reasoning
    st.info(f"🧠 LLM Reasoning:\n{reasoning}")
    return clean_llm_code(raw_code)

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("AutoML Web App")

user_query = st.text_input("💬 Enter your ML task (e.g., 'Build ML model for house price prediction')")

dataset_option = st.radio(
    "Do you want to provide your own dataset or use synthetic dataset?",
    ("Synthetic (LLM-generated)", "Upload CSV")
)

uploaded_file = None
if dataset_option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])

if st.button("Run AutoML") and user_query:
    st.info("🔹 Running AutoML pipeline... this may take a while")

    if dataset_option == "Synthetic (LLM-generated)":
        code = generate_pipeline_with_csv(user_query)
        exec_llm_pipeline(code)
        dataset_file = "synthetic_dataset.csv"
        model_file = "best_model.pkl"
    else:
        # If user provides CSV, we use a generic training script
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write("📄 Uploaded dataset preview:")
            st.dataframe(df.head())

            # Save uploaded CSV
            df.to_csv("user_dataset.csv", index=False)
            dataset_file = "user_dataset.csv"

            # Use LLM to generate training + ML code for uploaded dataset
            prompt = f"""
You are an expert AutoML Python engineer.
The user uploaded a dataset '{dataset_file}'.
Write Python code that:
1. Reads this CSV.
2. Preprocesses the data (numeric scaling + categorical encoding if needed).
3. Trains multiple ML models (regression/classification based on target).
4. Evaluates them.
5. Saves the best model as 'best_model.pkl'.
6. Shows sample predictions.
Only return Python code.
"""
            response = client.chat.completions.create(
                model="groq/compound-mini",
                messages=[
                    {"role": "system", "content": "You are an expert AutoML Python engineer."},
                    {"role": "user", "content": prompt}
                ]
            )
            code = clean_llm_code(response.choices[0].message.content)
            st.info(f"🧠 LLM Reasoning:\n{response.choices[0].message.reasoning}")
            exec_llm_pipeline(code)
            model_file = "best_model.pkl"
        else:
            st.warning("⚠️ Please upload a CSV file.")
            st.stop()

    # ----------------------------
    # Allow user to download trained model
    # ----------------------------
    if os.path.exists(model_file):
        with open(model_file, "rb") as f:
            st.download_button(
                label="📥 Download trained model (.pkl)",
                data=f,
                file_name=model_file
            )

    # Show dataset preview
    if os.path.exists(dataset_file):
        df_preview = pd.read_csv(dataset_file)
        st.write("📄 Dataset preview:")
        st.dataframe(df_preview.head())
