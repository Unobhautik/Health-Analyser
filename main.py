import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json

# Import custom modules
from config import Config
from utils.rag_pipeline import MedicalRAGPipeline

# Page configuration
st.set_page_config(
    page_title="Healthcare Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .query-box {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .response-box {
        background-color: #f9f9f9;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #1f77b4;
    }
    .source-box {
        background-color: #fffacd;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .disclaimer {
        background-color: #ffe4e1;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #ff6b6b;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_rag_pipeline():
    """Initialize RAG pipeline with caching"""
    try:
        Config.validate_config()
        return MedicalRAGPipeline(Config)
    except Exception as e:
        st.error(f"Configuration Error: {e}")
        st.info("Please check your .env file and ensure all required API keys are set.")
        return None


def display_disclaimer():
    """Display medical disclaimer"""
    st.markdown("""
    <div class="disclaimer">
        <h4>⚠️ Medical Disclaimer</h4>
        <p>This healthcare assistant is for informational purposes only and should not replace professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical decisions. The information provided may not be complete or up-to-date.</p>
    </div>
    """, unsafe_allow_html=True)


def main():
    # Header
    st.markdown('<h1 class="main-header">🏥 Healthcare Assistant</h1>', unsafe_allow_html=True)

    # Display disclaimer
    display_disclaimer()

    # Initialize RAG pipeline
    rag_pipeline = initialize_rag_pipeline()

    if not rag_pipeline:
        st.stop()

    # Sidebar
    with st.sidebar:
        st.header("🔧 Settings")

        # Query type selection
        query_type = st.selectbox(
            "Query Type",
            ["general", "drug_interaction", "disease_info"],
            format_func=lambda x: {
                "general": "General Medical Query",
                "drug_interaction": "Drug Interactions",
                "disease_info": "Disease Information"
            }[x]
        )

        st.markdown("---")

        # Knowledge base stats
        st.header("📊 Knowledge Base")
        if st.button("Update Stats"):
            stats = rag_pipeline.get_vector_store_stats()
            st.json(stats)

        st.markdown("---")

        # Admin functions
        st.header("⚙️ Admin")
        if st.button("Clear Knowledge Base", type="secondary"):
            if st.confirm("Are you sure? This will delete all stored data."):
                rag_pipeline.clear_knowledge_base()
                st.success("Knowledge base cleared!")

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("💬 Ask Your Medical Question")

        # Query input
        query = st.text_area(
            "Enter your medical question:",
            height=100,
            placeholder="e.g., What are the side effects of aspirin? or Explain diabetes type 2"
        )

        # Process query button
        if st.button("🔍 Get Answer", type="primary", disabled=not query):
            with st.spinner("Searching medical literature and generating response..."):
                try:
                    # Process the query
                    result = rag_pipeline.process_query(query, query_type)

                    # Store in session state
                    st.session_state.last_result = result
                    st.session_state.last_query = query

                except Exception as e:
                    st.error(f"An error occurred: {e}")

        # Display results
        if hasattr(st.session_state, 'last_result') and st.session_state.last_result:
            st.markdown("---")

            # Display query
            st.markdown(f'<div class="query-box"><strong>Query:</strong> {st.session_state.last_query}</div>',
                        unsafe_allow_html=True)

            # Display response
            st.markdown('<div class="response-box">', unsafe_allow_html=True)
            st.markdown("### 📋 Response")
            st.markdown(st.session_state.last_result['response'])
            st.markdown('</div>', unsafe_allow_html=True)

            # Display sources
            if st.session_state.last_result.get('sources'):
                with st.expander("📚 Sources Used", expanded=False):
                    for i, source in enumerate(st.session_state.last_result['sources'], 1):
                        st.markdown(f'<div class="source-box">', unsafe_allow_html=True)
                        st.markdown(f"**Source {i}:**")
                        st.markdown(f"*Content:* {source['content'][:300]}...")

                        metadata = source.get('metadata', {})
                        if metadata.get('title'):
                            st.markdown(f"*Title:* {metadata['title']}")
                        if metadata.get('journal'):
                            st.markdown(f"*Journal:* {metadata['journal']}")
                        if metadata.get('pmid'):
                            st.markdown(f"*PMID:* {metadata['pmid']}")
                        if metadata.get('url'):
                            st.markdown(f"[Read Full Article]({metadata['url']})")

                        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.header("📈 Quick Actions")

        # Quick search examples
        st.subheader("🔍 Example Queries")

        example_queries = {
            "General": [
                "What are the symptoms of hypertension?",
                "How is diabetes diagnosed?",
                "What is the normal heart rate?"
            ],
            "Drug Interactions": [
                "Aspirin drug interactions",
                "Warfarin contraindications",
                "Metformin side effects"
            ],
            "Disease Info": [
                "Explain coronary artery disease",
                "What causes pneumonia?",
                "Types of cancer treatment"
            ]
        }

        for category, queries in example_queries.items():
            st.markdown(f"**{category}:**")
            for query_example in queries:
                if st.button(query_example, key=f"example_{query_example}"):
                    st.session_state.example_query = query_example
                    st.rerun()

        # Handle example query selection
        if hasattr(st.session_state, 'example_query'):
            st.info(f"Selected: {st.session_state.example_query}")
            st.markdown("👆 Copy this to the query box above")

        st.markdown("---")

        # Recent searches (if implemented)
        st.subheader("🕒 Recent Searches")
        if 'search_history' not in st.session_state:
            st.session_state.search_history = []

        if st.session_state.search_history:
            for i, search in enumerate(st.session_state.search_history[-5:], 1):
                st.text(f"{i}. {search[:50]}...")
        else:
            st.text("No recent searches")

    # Add current search to history
    if hasattr(st.session_state, 'last_query') and st.session_state.last_query:
        if st.session_state.last_query not in st.session_state.search_history:
            st.session_state.search_history.append(st.session_state.last_query)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        Healthcare Assistant v1.0 | Powered by PubMed API, Pinecone, LangChain & Gemini AI<br>
        Always consult healthcare professionals for medical advice
    </div>
    """, unsafe_allow_html=True)


# Additional pages/tabs
def patient_records_page():
    """Page for managing patient records"""
    st.header("👤 Patient Records Management")

    st.warning(
        "⚠️ This section is for authorized healthcare professionals only. Ensure proper patient consent and data privacy compliance.")

    # Authentication check (implement proper auth in production)
    if not st.checkbox("I am an authorized healthcare professional"):
        st.stop()

    # Patient record form
    with st.form("patient_record_form"):
        st.subheader("Add Patient Record")

        patient_id = st.text_input("Patient ID (Anonymized)")
        age = st.number_input("Age", min_value=0, max_value=150, value=30)
        gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"])
        chief_complaint = st.text_area("Chief Complaint")
        history = st.text_area("Medical History")
        diagnosis = st.text_area("Diagnosis")
        treatment = st.text_area("Treatment Plan")

        submitted = st.form_submit_button("Add Record")

        if submitted and patient_id and chief_complaint:
            rag_pipeline = initialize_rag_pipeline()
            if rag_pipeline:
                record_data = {
                    'id': patient_id,
                    'age': age,
                    'gender': gender,
                    'chief_complaint': chief_complaint,
                    'history': history,
                    'diagnosis': diagnosis,
                    'treatment': treatment,
                    'date': datetime.now().isoformat()
                }

                if rag_pipeline.add_patient_record(record_data):
                    st.success("Patient record added successfully!")
                else:
                    st.error("Failed to add patient record.")


def analytics_page():
    """Analytics and insights page"""
    st.header("📊 Healthcare Analytics")

    # Sample analytics (implement with real data)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Queries", "1,234", "12%")

    with col2:
        st.metric("Knowledge Base Size", "5,678", "23")

    with col3:
        st.metric("Response Accuracy", "94.2%", "1.2%")

    # Sample charts
    st.subheader("Query Distribution")

    # Mock data for demonstration
    query_data = pd.DataFrame({
        'Query Type': ['General Medical', 'Drug Interactions', 'Disease Info', 'Symptoms', 'Treatment'],
        'Count': [45, 32, 28, 38, 25]
    })

    fig = px.pie(query_data, values='Count', names='Query Type', title="Distribution of Query Types")
    st.plotly_chart(fig, use_container_width=True)

    # Time series chart
    dates = pd.date_range(start='2024-01-01', end='2024-01-31', freq='D')
    queries_per_day = pd.DataFrame({
        'Date': dates,
        'Queries': [20 + i % 10 + (i % 3) * 5 for i in range(len(dates))]
    })

    fig2 = px.line(queries_per_day, x='Date', y='Queries', title='Daily Query Volume')
    st.plotly_chart(fig2, use_container_width=True)


# Navigation
def run_app():
    """Main app runner with navigation"""

    # Navigation in sidebar
    with st.sidebar:
        st.markdown("## 🧭 Navigation")
        page = st.radio(
            "Select Page:",
            ["Healthcare Assistant", "Patient Records", "Analytics"],
            key="navigation"
        )

    # Route to appropriate page
    if page == "Healthcare Assistant":
        main()
    elif page == "Patient Records":
        patient_records_page()
    elif page == "Analytics":
        analytics_page()


if __name__ == "__main__":
    run_app()