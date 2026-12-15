# Sentiment Studio — Basic RNN vs LSTM

A Next.js sentiment-analysis demo that runs two exported PyTorch ONNX models directly in the browser with ONNX Runtime Web.

## 1. Add your trained files

Copy these three files into `public/models/`:

- `rnn_model.onnx`
- `lstm_model.onnx`
- `vocab.json`

The expected structure is:

```text
public/
  models/
    rnn_model.onnx
    lstm_model.onnx
    vocab.json
```

The two ONNX files must be the files exported from the same training run as `vocab.json`.

## 2. Run locally

Install Node.js 20 or later, then:

```bash
npm install
npm run dev
```

Open http://localhost:3000.

## 3. Deploy to Vercel

1. Push the project to a public GitHub repository.
2. Ensure the three model files are committed under `public/models/`.
3. Import the repository at https://vercel.com/new.
4. Use the default Next.js settings and deploy.

If GitHub rejects large model files, use Git LFS for the `.onnx` files or host the model files on a static file host and update the model URLs in `app/page.tsx`.

## Model input contract

- Tokenizer: lowercase regex `[a-z0-9']+`
- Vocabulary: `vocab.json` from training
- Unknown token ID: `1`
- Padding token ID: `0`
- Sequence length: 200
- Input tensor: `int64`, shape `[1, 200]`
- Output: two logits, index 0 = Negative and index 1 = Positive

The app runs one review at a time (batch size 1), which is compatible with the recurrent ONNX export warnings shown during export.

## Important project note

The displayed benchmark metrics are the results reported by the training run: Basic RNN accuracy 50.48%, LSTM accuracy 68.50%. Do not present these as guarantees for every user-entered review. The IMDb dataset is a public benchmark dataset; if the assignment requires self-collected data, get instructor approval or collect and document your own data.
"# RNN-and-LSTM" 
