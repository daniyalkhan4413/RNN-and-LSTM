# RNN-and-LSTM: Sentiment Analysis Using Basic RNN and LSTM

A deep learning project that compares a Basic Recurrent Neural Network (RNN) and a Long Short-Term Memory (LSTM) network for binary sentiment classification of movie reviews. Both models were implemented and trained from scratch using PyTorch on the IMDb Large Movie Review Dataset.

The project also includes a web application built with Next.js and ONNX Runtime Web, allowing users to enter movie reviews and test sentiment predictions directly in their browser.

## 1. Dataset

**Dataset:** IMDb Large Movie Review Dataset

- Official source: https://ai.stanford.edu/~amaas/data/sentiment/
- Direct download: https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
- Total reviews: 50,000
- Training reviews: 25,000
- Testing reviews: 25,000
- Classes: Positive and Negative

### Download and Extract Dataset

Run the following commands in Google Colab:

```python
!wget -q https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz -O /content/aclImdb_v1.tar.gz
!tar -xzf /content/aclImdb_v1.tar.gz -C /content
```

### Dataset Splitting

The original training dataset was divided into:

| Split | Samples |
|---|---:|
| Training | 20,000 |
| Validation | 5,000 |
| Testing | 25,000 |
| **Total** | **50,000** |

The official test set was kept separate for final evaluation. Both models used identical data splits.

## 2. Project Structure

```text
RNN-and-LSTM/
│
├── app/
│   ├── page.tsx
│   ├── layout.tsx
│   └── globals.css
│
├── public/
│   └── models/
│       ├── rnn_model.onnx
│       ├── lstm_model.onnx
│       └── vocab.json
│
├── artifacts/
│   ├── rnn_model.pth
│   ├── lstm_model.pth
│   ├── test_metrics.csv
│   ├── training_history.json
│   └── training_curves.png
│
├── training/
│   └── sentiment_rnn_lstm.ipynb
│
├── package.json
└── README.md
```

## 3. Model Architecture

Two recurrent neural network architectures were implemented using PyTorch.

### Basic RNN
- Embedding dimension: 128
- Hidden dimension: 128
- Recurrent layer: `nn.RNN`
- Dropout: 0.3
- Output classes: 2

### LSTM
- Embedding dimension: 128
- Hidden dimension: 128
- Recurrent layer: `nn.LSTM`
- Dropout: 0.3
- Output classes: 2

Both models were initialized and trained from scratch without pretrained weights.

## 4. Data Preprocessing

The following preprocessing steps were applied:

- Converted text to lowercase.
- Tokenized reviews using the regular expression `[a-z0-9']+`.
- Built a vocabulary containing up to 30,000 words using training data only.
- Assigned `<PAD>` token ID 0.
- Assigned `<UNK>` token ID 1.
- Limited sequences to 200 tokens.
- Applied padding to create fixed-length input sequences.

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Hardware | Google Colab Tesla T4 GPU |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Batch Size | 128 |
| Epochs | 5 |
| Embedding Dimension | 128 |
| Hidden Dimension | 128 |
| Dropout | 0.3 |
| Gradient Clipping | 1.0 |

Both models were trained using the same training and validation datasets. The best model checkpoint was selected based on validation loss.

## 6. Model Evaluation

Both models were evaluated on the same held-out test dataset of 25,000 reviews.

### Final Test Results

| Metric | Basic RNN | LSTM |
|---|---:|---:|
| Accuracy | 50.48% | 68.50% |
| Macro Precision | 50.66% | 69.71% |
| Macro Recall | 50.48% | 68.50% |
| Macro F1-Score | 46.74% | 68.01% |

### Results and Observations

The LSTM achieved better performance than the Basic RNN across all reported evaluation metrics.

The Basic RNN struggled to capture sentiment patterns and achieved accuracy close to random classification.

The LSTM performed considerably better, demonstrating the advantage of its gating mechanism in learning sequential information.

Training and validation curves, confusion matrices, and example predictions are included in the project artifacts.

## 7. Model Weights and ONNX Export

The trained models were saved in PyTorch and exported to ONNX format.

| File | Description |
|---|---|
| `rnn_model.pth` | Basic RNN trained weights |
| `lstm_model.pth` | LSTM trained weights |
| `rnn_model.onnx` | Basic RNN ONNX model |
| `lstm_model.onnx` | LSTM ONNX model |
| `vocab.json` | Vocabulary used for tokenization |

The ONNX models were validated using the ONNX checker.

The web application uses the ONNX files and vocabulary to perform browser-based sentiment predictions without requiring a Python backend.

## 8. Run the Web Application Locally

### Requirements

- Node.js 20 or later
- npm

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/RNN-and-LSTM.git
cd RNN-and-LSTM
```

### Step 2: Add Model Files

Ensure the following files are inside `public/models/`:

```text
rnn_model.onnx
lstm_model.onnx
vocab.json
```

These files must come from the same training run.

### Step 3: Install Dependencies

```bash
npm install
```

### Step 4: Start the Application

```bash
npm run dev
```

Open the following address in your browser:

http://localhost:3000

## 9. Vercel Deployment

The application can be deployed using Vercel.

1. Push the project to a public GitHub repository.
2. Make sure all required model files are included.
3. Visit https://vercel.com/new.
4. Import the GitHub repository.
5. Use the default Next.js configuration.
6. Click Deploy.

Once deployment is complete, the application will be accessible through its Vercel URL.

If GitHub file-size limits prevent committing model files, use Git LFS or an appropriate static file host and update the application model URLs.

## 10. Technologies Used

- Python
- PyTorch
- Google Colab
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- ONNX
- ONNX Runtime Web
- React.js
- Next.js
- TypeScript
- Vercel

## 11. Limitations

- The Basic RNN achieved relatively low test accuracy.
- The LSTM performed better but still misclassified some reviews.
- The models were trained on movie reviews and may not generalize to other text domains.
- IMDb is a publicly available benchmark dataset, not a self-collected dataset.

## 12. Conclusion

This project demonstrates the implementation, training, and evaluation of two recurrent neural network architectures for sentiment analysis.

The experimental results show that the LSTM outperformed the Basic RNN on the IMDb test dataset. The project also demonstrates how trained deep learning models can be exported to ONNX and integrated into a browser-based application.

**Project:** RNN-and-LSTM  
**Task:** Binary Sentiment Classification  
**Dataset:** IMDb Large Movie Review Dataset  
**Deployment:** Next.js + ONNX Runtime Web + Vercel
