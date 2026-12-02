# MachineGuard AI
### Generative AI-Powered Industrial Defect Detection and Maintenance Troubleshooting Assistant

MachineGuard AI is an AI-powered industrial maintenance assistant designed to support defect identification and maintenance troubleshooting. It combines Deep Learning and Generative AI to help users detect industrial surface defects and obtain maintenance-related information from technical documents.

The system integrates a custom-trained Convolutional Neural Network (CNN) for industrial defect classification with a Retrieval-Augmented Generation (RAG) pipeline powered by Google's Gemini API.

## Key Features

- **Industrial Defect Detection:** Uses a custom-trained CNN model to classify industrial surface defects from input images.
- **Generative AI Assistant:** Uses Google's Gemini API to generate natural-language answers to maintenance-related questions.
- **Document-Based Question Answering:** Retrieves relevant information from uploaded technical PDF documents using RAG.
- **Semantic Search:** Uses vector embeddings and cosine similarity to retrieve relevant document content.
- **Interactive Dashboard:** Provides a Streamlit-based interface for defect detection and maintenance assistance.
- **Maintenance Support:** Helps users understand potential defects and access relevant troubleshooting information.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, CNN |
| Generative AI | Google Gemini API |
| RAG Framework | Custom RAG Pipeline |
| Vector Database | ChromaDB |
| Similarity Search | Cosine Similarity |
| PDF Processing | PyMuPDF |
| Data Processing | NumPy, Pandas |
| Frontend / Dashboard | Streamlit |
| Environment Management | Python Virtual Environment |

## System Architecture

The project consists of two main AI components:

### 1. Industrial Defect Detection

1. User uploads an industrial surface image.
2. The image undergoes preprocessing.
3. The processed image is passed to the trained CNN model.
4. The model predicts the defect category.
5. The prediction is displayed on the dashboard.

### 2. Generative AI and RAG-Based Maintenance Assistant

1. Technical maintenance PDF documents are uploaded.
2. PDF text is extracted using PyMuPDF.
3. Extracted text is divided into smaller chunks.
4. Text chunks are converted into vector embeddings.
5. Embeddings are stored in ChromaDB.
6. User submits a maintenance-related question.
7. Relevant document chunks are retrieved using semantic similarity search.
8. Retrieved context is passed to the Gemini API.
9. Gemini generates a context-aware response.

## Project Structure

```text
MachineGuard-AI/
│
├── app.py
│
├── src/
│   ├── rag_engine.py
│   └── [Other project Python modules]
│
├── models/
│   └── custom_cnn_best.pth
│
├── data/
│   └── [Sample test images]
│
├── assets/
│   └── [Project screenshots and evaluation graphs]
│
├── requirements.txt
├── README.md
├── .gitignore
└── .env.example
```

*Note: The structure above is illustrative. Update it to match the actual files in your repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/avishka19-web/MachineGuard-AI.git
cd MachineGuard-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get an API key from Google AI Studio:

https://aistudio.google.com/apikey

Never upload your actual `.env` file or API key to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the dashboard.

## Model and Evaluation

The industrial defect detection component uses a custom CNN trained on industrial surface defect images.

The model evaluation includes:

- Training and validation performance
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-Score
- Accuracy

Evaluation graphs and results are included in the project assets where available.

## Applications

- Industrial surface defect identification
- Manufacturing quality inspection support
- Maintenance troubleshooting assistance
- Technical document-based information retrieval
- Industrial maintenance knowledge support

## Future Enhancements

- Support for additional industrial defect datasets.
- Integration of more advanced defect detection architectures.
- Real-time camera-based defect inspection.
- Improved maintenance recommendations.
- Deployment through a cloud-based platform.
- Expansion to multiple industrial domains.

## Project Information

**Project Name:** MachineGuard AI

**Project Domain:** Artificial Intelligence, Deep Learning and Generative AI

**Primary Components:** Custom CNN, Retrieval-Augmented Generation (RAG), Gemini API and Streamlit.
