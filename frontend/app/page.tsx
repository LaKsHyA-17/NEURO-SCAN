"use client";

import { useRef, useState } from "react";
import { Activity, Brain, CheckCircle2, FileImage, Loader2, ScanLine, ShieldAlert, UploadCloud, X } from "lucide-react";

type Prediction = {
  class_name: string;
  confidence: number;
  probabilities: Record<string, number>;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL;

export default function Home() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  function selectFile(selected?: File) {
    if (!selected) return;
    if (!["image/jpeg", "image/png"].includes(selected.type)) {
      setError("Please select a JPG or PNG image.");
      return;
    }
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  }

  async function analyse() {
    if (!file) return;
    if (!API_URL) {
      setError("API URL is not configured. Add NEXT_PUBLIC_API_URL to the Vercel environment variables.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch(`${API_URL.replace(/\/$/, "")}/predict`, { method: "POST", body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediction request failed.");
      setResult(data as Prediction);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not connect to the prediction service.");
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    setFile(null); setPreview(null); setResult(null); setError("");
    if (inputRef.current) inputRef.current.value = "";
  }

  return (
    <main className="shell">
      <nav className="nav">
        <a className="brand" href="#"><span className="brand-icon"><Brain size={21} /></span><span>NEURO<span className="brand-light">SCAN</span></span></a>
        <div className="nav-status"><span className="status-dot" /> RESEARCH DEMO</div>
      </nav>

      <section className="hero">
        <div className="eyebrow"><ScanLine size={14} /> AI-ASSISTED MRI ANALYSIS</div>
        <h1>Understand the scan.<br /><span>Explore the patterns.</span></h1>
        <p className="hero-copy">An educational deep-learning demonstration that classifies brain MRI images into four research categories using a fine-tuned ResNet18 model.</p>
      </section>

      <section className="workspace">
        <div className="panel upload-panel">
          <div className="panel-heading"><div><span className="step">01</span><h2>Upload MRI image</h2></div><span className="format">JPG · PNG</span></div>
          {!preview ? (
            <button className="dropzone" onClick={() => inputRef.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); selectFile(e.dataTransfer.files[0]); }}>
              <span className="upload-icon"><UploadCloud size={25} /></span>
              <strong>Drop your image here</strong>
              <span>or <u>browse files</u> from your device</span>
              <small>Supported formats: JPG and PNG</small>
            </button>
          ) : (
            <div className="preview-wrap">
              <img src={preview} alt="Selected MRI scan preview" className="preview-image" />
              <div className="file-row"><FileImage size={17} /><span>{file?.name}</span><button onClick={reset} aria-label="Remove image"><X size={17} /></button></div>
            </div>
          )}
          <input ref={inputRef} type="file" accept="image/png,image/jpeg" hidden onChange={e => selectFile(e.target.files?.[0])} />
          <button className="primary-button" disabled={!file || loading} onClick={analyse}>{loading ? <><Loader2 className="spin" size={17} /> Analysing image...</> : <><Activity size={17} /> Analyse MRI image</>}</button>
          {error && <p className="error-message">{error}</p>}
        </div>

        <div className="panel result-panel">
          <div className="panel-heading"><div><span className="step">02</span><h2>Analysis result</h2></div><span className="live-tag">MODEL OUTPUT</span></div>
          {!result ? (
            <div className="empty-result"><div className="empty-art"><Brain size={38} /></div><strong>Waiting for an image</strong><p>Your model prediction and class probabilities will appear here after analysis.</p></div>
          ) : (
            <div className="result-content">
              <div className="result-success"><CheckCircle2 size={17} /> Prediction generated</div>
              <span className="result-label">PREDICTED CATEGORY</span>
              <h3>{result.class_name}</h3>
              <div className="confidence"><span>Model confidence</span><strong>{(result.confidence * 100).toFixed(2)}%</strong></div>
              <div className="meter"><span style={{ width: `${result.confidence * 100}%` }} /></div>
              <div className="prob-title">CLASS PROBABILITIES</div>
              {Object.entries(result.probabilities).map(([name, value]) => (
                <div className="prob-row" key={name}><div><span>{name}</span><strong>{(value * 100).toFixed(1)}%</strong></div><div className="meter thin"><span style={{ width: `${value * 100}%` }} /></div></div>
              ))}
              <button className="secondary-button" onClick={reset}>Analyse another image</button>
            </div>
          )}
        </div>
      </section>

      <section className="class-strip">
        <div><span className="strip-label">MODEL CLASSES</span><strong>Four classification categories</strong></div>
        {["Glioma", "Meningioma", "No Tumor", "Pituitary"].map((label, i) => <span className="class-chip" key={label}><i>{String(i + 1).padStart(2, "0")}</i>{label}</span>)}
      </section>

      <footer><span>NEUROSCAN <i>·</i> DEEP LEARNING RESEARCH</span><span>Built with PyTorch &amp; ResNet18</span></footer>
      <div className="disclaimer"><ShieldAlert size={16} /><p><strong>Research disclaimer:</strong> This is an academic demonstration, not a medical device. It is not clinically validated and must not be used for diagnosis or treatment decisions. Predictions require review by qualified medical professionals.</p></div>
    </main>
  );
}
