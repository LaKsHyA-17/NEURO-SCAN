"use client";

import { useState } from "react";

type Prediction = {
  class_name: string;
  confidence: number;
  probabilities: Record<string, number>;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "");

const CLASS_LABELS: Record<string, string> = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No Tumor",
  "no tumor": "No Tumor",
  pituitary: "Pituitary",
};

function formatClassName(value: string) {
  return CLASS_LABELS[value.toLowerCase()] ?? value;
}

function formatPercent(value: number) {
  // The API returns confidence/probabilities as values from 0 to 1.
  return `${(value * 100).toFixed(2)}%`;
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const selectedFile = event.target.files?.[0];

    setResult(null);
    setError("");

    if (!selectedFile) {
      setFile(null);
      setPreview("");
      return;
    }

    if (!selectedFile.type.startsWith("image/")) {
      setFile(null);
      setPreview("");
      setError("Please select an image file.");
      return;
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
  }

  async function handlePredict() {
    if (!file) {
      setError("Choose an MRI image first.");
      return;
    }

    if (!API_URL) {
      setError(
        "The API URL is not configured. Add NEXT_PUBLIC_API_URL in Vercel Environment Variables, then redeploy."
      );
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || data.message || `Request failed (${response.status})`
        );
      }

      // The API response uses "prediction" and "class_probabilities".
      const className = data.class_name ?? data.prediction;
      const confidence = data.confidence;
      const probabilities =
        data.probabilities ?? data.class_probabilities ?? {};

      if (
        typeof className !== "string" ||
        typeof confidence !== "number"
      ) {
        throw new Error("The API returned an unexpected response format.");
      }

      setResult({
        class_name: className,
        confidence,
        probabilities,
      });
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not connect to the prediction API."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen bg-slate-950 px-4 py-10 text-slate-100">
      <div className="mx-auto max-w-5xl">
        <header className="mb-10 text-center">
          <p className="mb-3 text-sm font-semibold uppercase tracking-[0.25em] text-cyan-400">
            Deep Learning Research Project
          </p>

          <h1 className="text-4xl font-bold tracking-tight sm:text-5xl">
            Neuro Scan
          </h1>

          <p className="mx-auto mt-4 max-w-2xl text-slate-300">
            Brain MRI tumor classification using a ResNet-18 deep learning
            model.
          </p>
        </header>

        <section className="grid gap-6 md:grid-cols-2">
          <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
            <h2 className="text-xl font-semibold">Upload MRI image</h2>
            <p className="mt-2 text-sm text-slate-400">
              Select an image in JPG, JPEG, or PNG format.
            </p>

            <label className="mt-6 flex min-h-56 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950 p-4 text-center transition hover:border-cyan-500">
              {preview ? (
                // The selected image is displayed locally in the browser.
                <img
                  src={preview}
                  alt="Selected MRI preview"
                  className="max-h-64 max-w-full rounded-lg object-contain"
                />
              ) : (
                <>
                  <span className="text-4xl text-cyan-400">＋</span>
                  <span className="mt-3 font-medium">
                    Choose an MRI image
                  </span>
                  <span className="mt-1 text-sm text-slate-500">
                    Click here to browse your files
                  </span>
                </>
              )}

              <input
                type="file"
                accept="image/png,image/jpeg,image/jpg"
                onChange={handleFileChange}
                className="sr-only"
              />
            </label>

            {file && (
              <p className="mt-3 break-all text-sm text-slate-400">
                Selected: {file.name}
              </p>
            )}

            <button
              type="button"
              onClick={handlePredict}
              disabled={!file || loading}
              className="mt-5 w-full rounded-xl bg-cyan-500 px-5 py-3 font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? "Analyzing image..." : "Run classification"}
            </button>

            {error && (
              <p
                role="alert"
                className="mt-4 rounded-lg border border-red-900 bg-red-950/50 p-3 text-sm text-red-300"
              >
                {error}
              </p>
            )}
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
            <h2 className="text-xl font-semibold">Prediction result</h2>

            {!result && !loading && (
              <div className="mt-6 flex min-h-56 items-center justify-center rounded-xl bg-slate-950 p-6 text-center text-slate-500">
                Your classification result will appear here.
              </div>
            )}

            {loading && (
              <div className="mt-6 flex min-h-56 items-center justify-center rounded-xl bg-slate-950 p-6 text-center text-cyan-300">
                Sending image to the prediction API…
              </div>
            )}

            {result && (
              <div className="mt-6 rounded-xl bg-slate-950 p-5">
                <p className="text-sm uppercase tracking-wider text-slate-400">
                  Predicted class
                </p>

                <p className="mt-2 text-3xl font-bold text-cyan-300">
                  {formatClassName(result.class_name)}
                </p>

                <div className="mt-5 flex items-center justify-between gap-4">
                  <span className="text-slate-400">Model confidence</span>
                  <span className="font-semibold">
                    {formatPercent(result.confidence)}
                  </span>
                </div>

                <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-cyan-400"
                    style={{
                      width: `${Math.max(
                        0,
                        Math.min(100, result.confidence * 100)
                      )}%`,
                    }}
                  />
                </div>

                {Object.keys(result.probabilities).length > 0 && (
                  <div className="mt-6">
                    <h3 className="mb-3 font-semibold">
                      Class probabilities
                    </h3>

                    <div className="space-y-3">
                      {Object.entries(result.probabilities).map(
                        ([name, probability]) => (
                          <div key={name}>
                            <div className="mb-1 flex justify-between gap-3 text-sm">
                              <span className="text-slate-300">
                                {formatClassName(name)}
                              </span>
                              <span className="text-slate-400">
                                {formatPercent(probability)}
                              </span>
                            </div>

                            <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                              <div
                                className="h-full rounded-full bg-cyan-600"
                                style={{
                                  width: `${Math.max(
                                    0,
                                    Math.min(100, probability * 100)
                                  )}%`,
                                }}
                              />
                            </div>
                          </div>
                        )
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        <footer className="mt-8 rounded-xl border border-amber-900/60 bg-amber-950/30 p-4 text-sm leading-6 text-amber-200">
          <strong>Research and education only.</strong> This model is not a
          medical device and cannot diagnose or rule out a tumor. Do not use
          its output for medical decisions or upload real patient data.
        </footer>
      </div>
    </main>
  );
}
