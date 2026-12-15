 "use client";

import { useEffect, useMemo, useState } from "react";

type Prediction = {
  sentiment: "Positive" | "Negative";
  confidence: number;
  positive: number;
  negative: number;
};

const MAX_LENGTH = 200;
const SAMPLE_REVIEWS = [
  "This movie was absolutely fantastic. Great acting and an amazing story.",
  "Terrible movie. The acting was boring and the story was disappointing.",
  "I really enjoyed this film. It was entertaining from beginning to end."
];

function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9']+/g) ?? [];
}

function softmax(values: number[]): number[] {
  const max = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export default function Home() {
  const [review, setReview] = useState(SAMPLE_REVIEWS[0]);
  const [modelChoice, setModelChoice] = useState<"lstm" | "rnn">("lstm");
  const [vocab, setVocab] = useState<Record<string, number> | null>(null);
  const [sessions, setSessions] = useState<Record<string, any>>({});
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Prediction | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function initialize() {
      try {
        const ort = await import("onnxruntime-web");
        ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
        const [vocabResponse, lstmSession, rnnSession] = await Promise.all([
          fetch("/models/vocab.json"),
          ort.InferenceSession.create("/models/lstm_model.onnx", { executionProviders: ["wasm"] }),
          ort.InferenceSession.create("/models/rnn_model.onnx", { executionProviders: ["wasm"] })
        ]);
        if (!vocabResponse.ok) throw new Error("Could not load vocab.json from public/models.");
        const loadedVocab = await vocabResponse.json();
        if (!cancelled) {
          setVocab(loadedVocab);
          setSessions({ lstm: lstmSession, rnn: rnnSession });
          setLoading(false);
        }
      } catch (e) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : "Failed to load model files.");
          setLoading(false);
        }
      }
    }
    initialize();
    return () => { cancelled = true; };
  }, []);

  const wordCount = useMemo(() => tokenize(review).length, [review]);

  async function predict() {
    setError("");
    setResult(null);
    if (!review.trim()) {
      setError("Enter a movie review first.");
      return;
    }
    if (!vocab || !sessions[modelChoice]) {
      setError("Model files are not ready. Check the files in public/models.");
      return;
    }

    setBusy(true);
    try {
      const ort = await import("onnxruntime-web");
      const tokens = tokenize(review).slice(0, MAX_LENGTH);
      const ids = new BigInt64Array(MAX_LENGTH);
      for (let i = 0; i < MAX_LENGTH; i++) {
        const id = i < tokens.length ? (vocab[tokens[i]] ?? 1) : 0;
        ids[i] = BigInt(id);
      }

      const inputName = sessions[modelChoice].inputNames[0];
      const outputName = sessions[modelChoice].outputNames[0];
      const tensor = new ort.Tensor("int64", ids, [1, MAX_LENGTH]);
      const outputs = await sessions[modelChoice].run({ [inputName]: tensor });
      const raw = outputs[outputName].data as Float32Array;
      const probabilities = softmax([Number(raw[0]), Number(raw[1])]);
      const positive = probabilities[1];
      const negative = probabilities[0];

      setResult({
        sentiment: positive >= negative ? "Positive" : "Negative",
        confidence: Math.max(positive, negative) * 100,
        positive: positive * 100,
        negative: negative * 100
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="page">
      <nav className="topbar">
        <div className="brand"><span className="brandMark">S</span><span>Sentiment<span className="mutedBrand">Studio</span></span></div>
        <span className="topPill">DEEP LEARNING PROJECT</span>
      </nav>

      <section className="hero">
        <div className="eyebrow"><span className="pulse" /> BROWSER-BASED AI DEMO</div>
        <h1>Understand the feeling<br /><span>behind every review.</span></h1>
        <p className="intro">Explore how recurrent neural networks interpret movie reviews. Compare a Basic RNN with an LSTM, running locally in your browser with ONNX Runtime Web.</p>
      </section>

      <section className="workspace">
        <div className="panel inputPanel">
          <div className="panelHeader">
            <div><div className="sectionLabel">01 / INPUT</div><h2>Movie review</h2></div>
            <span className="counter">{wordCount} words</span>
          </div>
          <textarea value={review} onChange={(e) => setReview(e.target.value)} maxLength={5000} placeholder="Write or paste a movie review..." />
          <div className="sampleRow">
            <span className="hint">Try an example</span>
            {SAMPLE_REVIEWS.map((sample, i) => <button className="sampleBtn" key={i} onClick={() => {setReview(sample); setResult(null);}}>{`Example ${i + 1}`}</button>)}
          </div>
          <div className="modelSelect">
            <div><div className="sectionLabel">02 / MODEL</div><h3>Choose architecture</h3></div>
            <div className="segmented">
              <button className={modelChoice === "lstm" ? "selected" : ""} onClick={() => {setModelChoice("lstm"); setResult(null);}}>LSTM</button>
              <button className={modelChoice === "rnn" ? "selected" : ""} onClick={() => {setModelChoice("rnn"); setResult(null);}}>Basic RNN</button>
            </div>
          </div>
          <button className="predictBtn" onClick={predict} disabled={loading || busy}>
            {loading ? "Loading models..." : busy ? "Analyzing review..." : "Analyze sentiment"} <span>→</span>
          </button>
          {error && <p className="error">{error}</p>}
          <p className="privacyNote">Inference runs in your browser. Review text is not sent to an application server.</p>
        </div>

        <div className="panel resultPanel">
          <div className="sectionLabel">03 / PREDICTION</div>
          <h2>Analysis result</h2>
          {!result ? (
            <div className="emptyState">
              <div className="orb"><span>✳</span></div>
              <h3>Ready when you are</h3>
              <p>Enter a review, select a model, and run an analysis to see its predicted sentiment.</p>
              <div className="miniStats"><div><strong>2</strong><span>Models</span></div><div><strong>200</strong><span>Max tokens</span></div><div><strong>ONNX</strong><span>Runtime</span></div></div>
            </div>
          ) : (
            <div className="resultContent">
              <div className={`sentimentBadge ${result.sentiment.toLowerCase()}`}>{result.sentiment === "Positive" ? "↗" : "↘"} {result.sentiment} sentiment</div>
              <div className="confidence"><strong>{result.confidence.toFixed(1)}<small>%</small></strong><span>Model confidence</span></div>
              <div className="barGroup">
                <div className="barLabel"><span>Positive</span><strong>{result.positive.toFixed(1)}%</strong></div>
                <div className="barTrack"><div className="barFill positiveFill" style={{width: `${result.positive}%`}} /></div>
                <div className="barLabel"><span>Negative</span><strong>{result.negative.toFixed(1)}%</strong></div>
                <div className="barTrack"><div className="barFill negativeFill" style={{width: `${result.negative}%`}} /></div>
              </div>
              <div className="modelUsed">Evaluated with <strong>{modelChoice === "lstm" ? "LSTM" : "Basic RNN"}</strong> · IMDb-trained model</div>
            </div>
          )}
        </div>
      </section>

      <section className="comparison">
        <div><div className="sectionLabel">THE EXPERIMENT</div><h2>Two architectures. One task.</h2><p>Both models were trained from scratch using the IMDb movie-review dataset and evaluated on the same held-out test set.</p></div>
        <div className="metricCards">
          <div className="metricCard"><span>Basic RNN</span><strong>50.48%</strong><small>Test accuracy</small></div>
          <div className="metricCard featured"><span>LSTM</span><strong>68.50%</strong><small>Test accuracy</small></div>
        </div>
      </section>
      <footer><span>Sentiment Studio · RNN vs LSTM</span><span>Built with PyTorch · ONNX Runtime Web</span></footer>
    </main>
  );
}
