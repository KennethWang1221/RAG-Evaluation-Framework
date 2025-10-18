# RAG Evaluation Framework

A comprehensive evaluation framework for Retrieval-Augmented Generation (RAG) systems that combines LLM-as-a-Judge with traditional NLP metrics (Perplexity, BLEU, ROUGE).

## 📋 Overview

This project implements an end-to-end RAG evaluation pipeline that:
- Automatically generates question-answer pairs from a knowledge base
- Retrieves relevant context using semantic search (FAISS + Sentence Transformers)
- Generates answers using a RAG reader model
- Evaluates responses using multiple metrics:
  - **LLM Judge**: Qualitative evaluation with reasoning (1-5 score)
  - **Perplexity**: Language model confidence metric
  - **BLEU**: N-gram precision with brevity penalty
  - **ROUGE**: Recall-oriented overlap metrics (ROUGE-1, ROUGE-2, ROUGE-L)

## 🏗️ Architecture

The framework consists of four main components:

### 1. **Generator** (Question-Answer Generation)
- **Model**: `microsoft/Phi-3-mini-4k-instruct`
- **Purpose**: Generates diverse QA pairs from the knowledge base
- **Features**: Retry logic, filtering of placeholder text, quality validation

### 2. **Retriever** (Semantic Search)
- **Embedder**: `SentenceTransformer` with `all-MiniLM-L6-v2`
- **Index**: FAISS `IndexFlatIP` (cosine similarity)
- **Corpus**: Hugging Face documentation (`m-ric/huggingface_doc`)
- **Purpose**: Finds most relevant context for each question

### 3. **Reader** (RAG Response Generation)
- **Model**: `google/flan-t5-base`
- **Purpose**: Generates answers based on retrieved context
- **Input**: Question + Retrieved context
- **Output**: Generated answer

### 4. **Judge** (Quality Evaluation)
- **Model**: `mistralai/Mistral-7B-Instruct-v0.1` (4-bit quantized)
- **Purpose**: Evaluates generated answers vs reference answers
- **Output**: Score (1-5) + reasoning

## 🤖 Models Used

| Component | Model | Size | Quantization | Purpose |
|-----------|-------|------|--------------|---------|
| Generator | Phi-3-mini-4k-instruct | ~3.8B | FP16 | QA pair generation |
| Judge | Mistral-7B-Instruct-v0.1 | ~7B | 4-bit (NF4) | Answer evaluation |
| Reader | FLAN-T5-base | ~250M | FP32 | RAG answer generation |
| Perplexity | Llama-3.2-1B-Instruct | ~1B | BF16 | Perplexity calculation |
| Embedder | all-MiniLM-L6-v2 | ~22M | - | Semantic embeddings |

## 📊 Evaluation Metrics

### 1. **LLM Judge Score** (1-5)
- Uses Mistral-7B to evaluate answer quality
- Provides numerical score and reasoning
- Captures semantic similarity and correctness

### 2. **Perplexity**
- Measures language model confidence
- Lower values indicate more fluent/expected text
- Implemented with manual cross-entropy calculation

### 3. **BLEU Score** (0-1)
- Modified n-gram precision with clipping
- Geometric mean of 1-4 gram precisions
- Includes brevity penalty
- Higher is better

### 4. **ROUGE Scores** (0-1)
- **ROUGE-1**: Unigram overlap
- **ROUGE-2**: Bigram overlap
- **ROUGE-L**: Longest Common Subsequence
- Reports precision, recall, and F-measure

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended: 16GB+ VRAM)
- Hugging Face account and token

### Setup

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd rag-evaluation-framework
```

2. **Install dependencies**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets sentence-transformers faiss-gpu pandas numpy bitsandbytes accelerate
```

Or use requirements.txt:
```bash
pip install -r requirements.txt
```

3. **Set up Hugging Face token**
- Get your token from https://huggingface.co/settings/tokens
- Update line 20 in `rag_evaluator.py`:
```python
os.environ['HUGGINGFACE_HUB_TOKEN'] = 'your_token_here'
```

## 💻 Usage

### Basic Usage

Run the complete evaluation pipeline:
```bash
python rag_evaluator.py
```

### What Happens

1. **Initialization**: Loads all models (Generator, Judge, Reader, Embedder, Perplexity model)
2. **Corpus Building**: Loads 500 documents from Hugging Face docs and builds FAISS index
3. **QA Generation**: Generates 4 question-answer pairs
4. **Retrieval**: For each question, retrieves most relevant context
5. **Response Generation**: Generates RAG responses using retrieved context
6. **Evaluation**: Evaluates each response with all metrics
7. **Report**: Displays detailed results and summary statistics

### Sample Output

```
Question: What is the purpose of the Transformers library?
Reference: The Transformers library provides state-of-the-art NLP models...
Response: The library is used for natural language processing tasks...
Retrieved Context: Transformers is a library by Hugging Face that...

LLM Judge Score: 4/5
LLM Judge Reasoning: The response captures the main purpose accurately...
Perplexity: 12.45
BLEU: 0.328
ROUGE-1: Precision: 0.556, Recall: 0.625, F-measure: 0.588
ROUGE-2: Precision: 0.267, Recall: 0.308, F-measure: 0.286
ROUGE-L: Precision: 0.444, Recall: 0.500, F-measure: 0.471
```

### Configuration

Modify parameters in the `__main__` section:

```python
# Number of QA pairs to generate
qa_pairs = evaluator.generate_qa_pairs(num_pairs=4, max_retries=5)

# Number of retrieved contexts
context = evaluator.retrieve_context(question, top_k=1)

# Generation parameters
max_new_tokens=150
temperature=0.7
```

## 📁 Project Structure

```
rag-evaluation-framework/
├── README.md                          # This file
├── rag_evaluator.py                   # Main evaluation script
├── requirements.txt                   # Python dependencies
└── results/                           # (Optional) Output directory
    └── evaluation_results.csv         # Exported results
```

## 🔧 Key Features

### Perplexity Calculation
- **Manual Mode**: Implements perplexity from scratch with:
  - Token-level cross-entropy loss
  - Manual softmax computation
  - Proper handling of padding/ignore tokens
- **Automatic Mode**: Uses model's built-in loss function

### BLEU Implementation
- From-scratch implementation following standard definition
- Modified precision with clipping
- Brevity penalty for short candidates
- Supports multiple reference answers
- Optional smoothing for zero n-gram matches

### ROUGE Implementation  
- ROUGE-1, ROUGE-2, ROUGE-L
- Longest Common Subsequence (LCS) using dynamic programming
- Multiple reference support (selects best F-measure)
- Returns precision, recall, and F-measure for each metric

### Retrieval System
- Dense retrieval using sentence embeddings
- FAISS IndexFlatIP for fast cosine similarity search
- Normalized embeddings for accurate similarity
- Customizable corpus (default: Hugging Face documentation)

## ⚙️ System Requirements

### Minimum
- GPU: 16GB VRAM (e.g., RTX 4080, A4000)
- RAM: 32GB
- Storage: 20GB free space

### Recommended
- GPU: 24GB+ VRAM (e.g., RTX 4090, A5000, A6000)
- RAM: 64GB
- Storage: 50GB SSD

### GPU Memory Usage
- Phi-3 (Generator): ~8GB
- Mistral-7B (Judge, 4-bit): ~4GB
- FLAN-T5 (Reader): ~1GB
- Llama-3.2-1B (Perplexity): ~2GB
- **Total**: ~15GB peak usage

## 🎯 Use Cases

1. **RAG System Benchmarking**: Evaluate different RAG configurations
2. **Model Comparison**: Compare different reader/generator models
3. **Retrieval Evaluation**: Test different retrieval strategies
4. **Metric Analysis**: Analyze correlation between different metrics
5. **Research**: Study RAG system behavior and performance

## 📈 Evaluation Report

The script generates a comprehensive pandas DataFrame with:
- Question, reference answer, generated response
- LLM Judge score and reasoning
- Perplexity value
- BLEU score
- ROUGE-1, ROUGE-2, ROUGE-L (precision, recall, F-measure)

Summary statistics include:
- Average LLM Judge Score
- Average Perplexity
- Average BLEU
- Average ROUGE-1 F-measure

## 🔍 Customization

### Use Custom Dataset

Set `use_customized_dataset = True` in line 52 and modify the corpus:

```python
custom_data = [
    {"text": "Your custom knowledge base document 1..."},
    {"text": "Your custom knowledge base document 2..."},
]
```

### Change Models

Replace model names in the `__init__` method:

```python
# Use different generator
self.generator_tokenizer = AutoTokenizer.from_pretrained("your-model")
self.generator_model = AutoModelForCausalLM.from_pretrained("your-model")
```

### Adjust Evaluation Criteria

Modify the judge prompt in the `evaluate_response` method (line 418).

## 🐛 Troubleshooting

### CUDA Out of Memory
- Reduce batch size or sequence length
- Enable gradient checkpointing
- Use smaller models
- Close other GPU applications

### Model Download Issues
- Ensure stable internet connection
- Check Hugging Face token permissions
- Try manual model download and load from local path

### Generation Quality Issues
- Adjust temperature (lower = more deterministic)
- Increase max_retries for QA generation
- Modify prompts for better quality
- Filter generated pairs with stricter criteria

## 📝 Citation

If you use this framework in your research, please cite:

```bibtex
@software{rag_evaluation_framework,
  author = {Kenneth Wang},
  title = {RAG Evaluation Framework: Multi-Metric Assessment for Retrieval-Augmented Generation},
  year = {2025},
  url = {https://github.com/yourusername/rag-evaluation-framework}
}
```

## 📄 License

[MIT License](LICENSE)

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Note**: This framework requires significant computational resources. Consider using cloud GPU services (Google Colab, AWS, Lambda Labs) if local resources are insufficient.

