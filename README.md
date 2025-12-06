# Healthcare Assistant for Medical Queries

A comprehensive healthcare assistant that retrieves information from medical research papers, patient records, and drug databases to assist doctors and patients with medical queries.

## Features

- **Medical Query Processing**: Natural language processing for medical questions
- **PubMed Integration**: Real-time access to medical research papers
- **Vector Database**: Efficient storage and retrieval using Pinecone
- **RAG Pipeline**: Retrieval-Augmented Generation with LangChain
- **AI-Powered Responses**: Gemini API for intelligent medical responses
- **Interactive UI**: User-friendly Streamlit interface
- **Patient Records**: Secure patient data management (with proper authentication)
- **Analytics Dashboard**: Query insights and usage statistics

## Tech Stack

- **Frontend**: Streamlit
- **AI Models**: Google Gemini API
- **Vector Database**: Pinecone
- **RAG Framework**: LangChain
- **Medical Data**: PubMed API
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly

## Prerequisites

Before running the application, ensure you have:

1. Python 3.8 or higher
2. API keys for:
   - Google Gemini AI
   - Pinecone
   - PubMed (optional but recommended)

## Installation

### 1. Clone or Create Project Directory

```bash
mkdir healthcare_assistant
cd healthcare_assistant
```

### 2. Create Virtual Environment

```bash
python -m venv healthcare_env
source healthcare_env/bin/activate  # On Windows: healthcare_env\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# Gemini AI API Key
GEMINI_API_KEY=your_gemini_api_key_here

# Pinecone API Configuration
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=us-west1-gcp-free

# PubMed API Configuration
PUBMED_EMAIL=your_email@example.com
PUBMED_API_KEY=your_pubmed_api_key_here
```

### 5. Create Directory Structure

```bash
mkdir -p utils data/patient_records data/drug_database
touch utils/__init__.py
```

## Getting API Keys

### Gemini API Key
1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create a new API key
3. Copy the key to your `.env` file

### Pinecone API Key
1. Sign up at [Pinecone](https://www.pinecone.io/)
2. Create a new project
3. Get your API key from the dashboard
4. Note your environment (usually `us-west1-gcp-free` for free tier)

### PubMed API Key (Optional)
1. Visit [NCBI API Key](https://ncbiinsights.ncbi.nlm.nih.gov/2017/11/02/new-api-keys-for-the-e-utilities/)
2. Request an API key (increases rate limits)
3. Use your email address for basic access

## Running the Application

### PyCharm Setup

1. **Open PyCharm**
2. **Open Project**: File → Open → Select your `healthcare_assistant` folder
3. **Configure Interpreter**: 
   - File → Settings → Project → Python Interpreter
   - Add → Existing Environment → Select your virtual environment
4. **Install Dependencies**: PyCharm should auto-detect requirements.txt
5. **Set Environment Variables**:
   - Run → Edit Configurations
   - Add environment variables from your `.env` file
6. **Run Configuration**:
   - Create new Python configuration
   - Script path: `main.py`
   - Add parameters: (none needed)

### Command Line

```bash
# Activate virtual environment
source healthcare_env/bin/activate  # Windows: healthcare_env\Scripts\activate

# Run the application
streamlit run main.py
```

### Alternative Run Method

```bash
# Direct Python execution
python -m streamlit run main.py
```

## Usage

1. **Start the Application**: The app will open in your browser at `http://localhost:8501`

2. **Ask Medical Questions**: 
   - Enter your medical query in the text area
   - Select query type (General, Drug Interactions, Disease Info)
   - Click "Get Answer"

3. **View Results**: 
   - Get AI-generated responses based on medical literature
   - Review sources and citations
   - Access PubMed articles directly

4. **Explore Features**:
   - Check knowledge base statistics
   - Use example queries
   - View recent searches

## Project Structure

```
healthcare_assistant/
├── main.py                 # Streamlit app
├── config.py              # Configuration management
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables
├── README.md             # This file
├── utils/
│   ├── __init__.py
│   ├── pubmed_client.py   # PubMed API integration
│   ├── vector_store.py    # Pinecone vector database
│   ├── rag_pipeline.py    # RAG implementation
│   └── gemini_client.py   # Gemini API client
└── data/
    ├── patient_records/   # Patient data (with proper security)
    └── drug_database/     # Drug information
```

## Key Components

### 1. PubMed Client (`utils/pubmed_client.py`)
- Searches medical literature
- Fetches article abstracts and metadata
- Handles rate limiting and error management

### 2. Vector Store (`utils/vector_store.py`)
- Manages Pinecone vector database
- Stores and retrieves document embeddings
- Handles document chunking and indexing

### 3. Gemini Client (`utils/gemini_client.py`)
- Generates text embeddings
- Creates AI responses
- Handles medical query processing

### 4. RAG Pipeline (`utils/rag_pipeline.py`)
- Orchestrates the entire RAG workflow
- Combines retrieval and generation
- Manages different query types

## Features in Detail

### Medical Query Processing
- Natural language understanding for medical questions
- Context-aware responses with citations
- Support for different query types

### Knowledge Base Management
- Automatic indexing of PubMed articles
- Persistent storage in vector database
- Real-time knowledge expansion

### Safety Features
- Medical disclaimers on all responses
- Source citations for transparency
- Professional guidance recommendations

## Security Considerations

- **Patient Data**: Implement proper authentication and encryption
- **API Keys**: Never commit API keys to version control
- **Compliance**: Ensure HIPAA compliance for patient records
- **Data Privacy**: Anonymize patient information

## Troubleshooting

### Common Issues

1. **API Key Errors**:
   - Verify all API keys in `.env` file
   - Check API key permissions and quotas

2. **Pinecone Connection Issues**:
   - Verify environment name
   - Check Pinecone dashboard for service status

3. **PubMed Rate Limiting**:
   - Use API key to increase limits
   - Implement delays between requests

4. **Memory Issues**:
   - Monitor vector database size
   - Implement data cleanup routines

### Debug Mode

```bash
# Run with debug logging
streamlit run main.py --logger.level=debug
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is for educational and research purposes. Ensure compliance with medical data regulations in your jurisdiction.

## Disclaimer

This healthcare assistant is for informational purposes only and should not replace professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical decisions.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review API documentation
3. Create an issue in the project repository

## Future Enhancements

- [ ] Multi-language support
- [ ] Voice interface
- [ ] Mobile app development
- [ ] Advanced NLP for medical entities
- [ ] Integration with electronic health records
- [ ] Clinical decision support tools