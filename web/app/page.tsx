"use client";

import { useState } from "react";

type Prediction = { class_name: string; confidence: number; probabilities?: Record<string, number>; gradcam_url?: string };

const labels: Record<string, string> = {
  glioma: "Glioma", meningioma: "Meningioma", notumor: "No tumor", no_tumor: "No tumor", pituitary: "Pituitary tumor",
};

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const apiUrl = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");

  function chooseFile(next: File | null) {
    setFile(next); setResult(null); setError("");
    if (preview) URL.revokeObjectURL(preview);
    setPreview(next ? URL.createObjectURL(next) : "");
  }

  async function predict() {
    if (!file) return;
    if (!apiUrl) { setError("Prediction service is not configured yet. Set NEXT_PUBLIC_API_URL after the Python inference API is deployed."); return; }
    setBusy(true); setError(""); setResult(null);
    try {
      const body = new FormData(); body.append("file", file);
      const response = await fetch(`${apiUrl}/predict`, { method: "POST", body });
      if (!response.ok) throw new Error(`Prediction service returned ${response.status}. Check that the API is running and allows requests from this site.`);
      const data = await response.json();
      if (!data.class_name || typeof data.confidence !== "number") throw new Error("Unexpected API response. Expected class_name and confidence fields.");
      setResult(data as Prediction);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not reach the prediction service.");
    } finally { setBusy(false); }
  }

  return (
    <main>
      <nav className="nav wrap"><a className="brand" href="#"><span className="brand-mark">N</span> NEURO<span className="brand-light">SCAN</span></a><a className="nav-link" href="#about">About the project ↗</a></nav>
      <section className="hero wrap">
        <div className="eyebrow"><span className="pulse" /> DEEP LEARNING · RESEARCH PROJECT</div>
        <h1>Brain MRI.<br /><span>Made more</span> understandable.</h1>
        <p className="hero-copy">An educational interface for exploring how a deep learning model classifies brain MRI slices. Upload an image to try the model when the prediction service is connected.</p>
        <div className="hero-tags"><span>ResNet18</span><span>4 image classes</span><span>Grad-CAM research</span></div>
      </section>
      <section className="workspace wrap">
        <div className="section-heading"><div><p className="kicker">MODEL EXPLORER / 01</p><h2>Explore an MRI image</h2></div><span className={apiUrl ? "status ready" : "status"}><i />{apiUrl ? "API configured" : "API not connected"}</span></div>
        <div className="explorer">
          <div className="upload-panel">
            <div className="panel-top"><span>01 / IMAGE INPUT</span><span>JPG · PNG</span></div>
            <label className="dropzone">
              {preview ? <img src={preview} alt="Selected MRI preview" /> : <div className="upload-placeholder"><span className="upload-icon">＋</span><strong>Choose an MRI image</strong><span>Browse your device · JPG or PNG</span></div>}
              <input type="file" accept="image/png,image/jpeg,.jpg,.jpeg" onChange={e => chooseFile(e.target.files?.[0] ?? null)} />
            </label>
            <p className="privacy-note">Use only sample or non-identifiable images. Do not upload real patient data.</p>
            <button className="primary" disabled={!file || busy} onClick={predict}>{busy ? "Running model…" : "Run classification"} <span>↗</span></button>
            {error && <p className="error" role="alert">{error}</p>}
          </div>
          <div className="result-panel">
            <div className="panel-top"><span>02 / MODEL OUTPUT</span><span>INFERENCE</span></div>
            {result ? <div className="result-content"><p className="kicker">PREDICTED CLASS</p><h3>{labels[result.class_name.toLowerCase()] ?? result.class_name}</h3><div className="confidence"><span>Model confidence</span><strong>{(result.confidence * 100).toFixed(1)}%</strong></div>{result.probabilities && <div className="probabilities">{Object.entries(result.probabilities).map(([name,value])=><div className="prob-row" key={name}><span>{labels[name.toLowerCase()] ?? name}</span><div className="bar"><i style={{width:`${Math.max(0,Math.min(100,value*100))}%`}} /></div><b>{(value*100).toFixed(1)}%</b></div>)}</div>}{result.gradcam_url && <img className="cam" src={result.gradcam_url} alt="Grad-CAM visualization returned by the model" />}</div> : <div className="empty-result"><div className="orbit"><span>?</span></div><strong>Results will appear here</strong><p>Choose an image and run classification to view the model output.</p><small>NO IMAGE ANALYZED YET</small></div>}
          </div>
        </div>
        <p className="api-note">This interface needs a separately deployed Python inference API. It sends the selected file to <code>/predict</code>; no prediction is simulated in this frontend.</p>
      </section>
      <section className="about wrap" id="about"><div><p className="kicker">ABOUT NEURO SCAN</p><h2>A learning project,<br/>not a medical device.</h2></div><div className="about-copy"><p>Neuro Scan explores brain MRI image classification with deep learning. The research workflow includes dataset auditing, image preprocessing, model evaluation, and visual explanations.</p><p className="disclaimer">This project is for education and research only. It is not clinically validated and must not be used for diagnosis or medical decisions. Model confidence is not a calibrated probability.</p><a href="https://github.com/LaKsHyA-17/NEURO-SCAN" target="_blank" rel="noreferrer">View source on GitHub ↗</a></div></section>
      <footer className="wrap footer"><span>NEURO SCAN <span className="brand-light">/ BRAIN MRI CLASSIFICATION</span></span><span>Built for learning · Not for diagnosis</span></footer>
    </main>
  );
}
