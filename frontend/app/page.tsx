

import { useRef, useState, useEffect } from "react";

import {
  Activity,
  Brain,
  CheckCircle2,
  FileImage,
  Loader2,
  ScanLine,
  ShieldAlert,
  UploadCloud,
  X,
} from "lucide-react";


// ============================================================
// 1. API CONFIGURATION
// ============================================================

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ||
  "https://neuro-scan-api-756o.onrender.com"
).replace(/\/+$/, "");

const MAX_FILE_SIZE = 10 * 1024 * 1024;


// ============================================================
// 2. TYPES
// ============================================================

type Prediction = {
  success?: boolean;
  filename?: string;
  class_name: string;
  confidence: number;
  probabilities: Record<string, number>;
  model?: string;
  disclaimer?: string;
};


// ============================================================
// 3. MAIN COMPONENT
// ============================================================

export default function Home() {

  const inputRef = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);

  const [preview, setPreview] = useState<string | null>(null);

  const [result, setResult] = useState<Prediction | null>(null);

  const [error, setError] = useState("");

  const [loading, setLoading] = useState(false);


  // ==========================================================
  // 4. CLEANUP IMAGE PREVIEW
  // ==========================================================

  useEffect(() => {

    return () => {

      if (preview) {
        URL.revokeObjectURL(preview);
      }

    };

  }, [preview]);


  // ==========================================================
  // 5. SELECT IMAGE
  // ==========================================================

  function selectFile(selected?: File) {

    if (!selected) return;

    setError("");

    setResult(null);

    if (!["image/jpeg", "image/png"].includes(selected.type)) {

      setError("Please select a JPG or PNG image.");

      return;

    }

    if (selected.size > MAX_FILE_SIZE) {

      setError("Image size must be less than 10 MB.");

      return;

    }

    setFile(selected);

    const imageURL = URL.createObjectURL(selected);

    setPreview(imageURL);

  }


  // ==========================================================
  // 6. ANALYSE MRI IMAGE
  // ==========================================================

  async function analyse() {

    if (!file) {

      setError("Please select an MRI image first.");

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

      const responseText = await response.text();

      let data: any;

      try {

        data = JSON.parse(responseText);

      } catch {

        throw new Error(
          `Server returned an invalid response. HTTP ${response.status}`
        );

      }

      if (!response.ok) {

        throw new Error(
          data.detail || `Prediction failed. HTTP ${response.status}`
        );

      }

      if (
        typeof data.confidence !== "number" ||
        !data.class_name ||
        !data.probabilities
      ) {

        throw new Error(
          "The server returned an unexpected prediction format."
        );

      }

      setResult(data as Prediction);

    } catch (err) {

      console.error("Neuro Scan API Error:", err);

      if (err instanceof TypeError) {

        setError(
          "Unable to connect to the prediction server. Please check the API URL, CORS settings, and Render service status."
        );

      } else {

        setError(
          err instanceof Error
            ? err.message
            : "Something went wrong. Please try again."
        );

      }

    } finally {

      setLoading(false);

    }

  }


  // ==========================================================
  // 7. RESET APPLICATION
  // ==========================================================

  function reset() {

    setFile(null);

    setPreview(null);

    setResult(null);

    setError("");

    if (inputRef.current) {

      inputRef.current.value = "";

    }

  }


  // ==========================================================
  // 8. PERCENTAGE FORMATTER
  // ==========================================================

  function formatPercentage(value: number) {

    return `${Math.min(100, Math.max(0, value)).toFixed(2)}%`;

  }


  // ==========================================================
  // 9. APPLICATION UI
  // ==========================================================

  return (

    <main className="shell">

      {/* NAVIGATION */}

      <nav className="nav">

        <a className="brand" href="#">

          <span className="brand-icon">

            <Brain size={21} />

          </span>

          <span>

            NEURO

            <span className="brand-light">SCAN</span>

          </span>

        </a>

        <div className="nav-status">

          <span className="status-dot" />

          RESEARCH DEMO

        </div>

      </nav>


      {/* HERO SECTION */}

      <section className="hero">

        <div className="eyebrow">

          <ScanLine size={14} />

          AI-ASSISTED MRI ANALYSIS

        </div>

        <h1>

          Understand the scan.

          <br />

          <span>Explore the patterns.</span>

        </h1>

        <p className="hero-copy">

          An educational deep-learning demonstration that classifies
          brain MRI images into four research categories using a
          fine-tuned ResNet18 model.

        </p>

      </section>


      {/* MAIN WORKSPACE */}

      <section className="workspace">


        {/* IMAGE UPLOAD PANEL */}

        <div className="panel upload-panel">

          <div className="panel-heading">

            <div>

              <span className="step">01</span>

              <h2>Upload MRI image</h2>

            </div>

            <span className="format">

              JPG · PNG

            </span>

          </div>


          {!preview ? (

            <button

              className="dropzone"

              onClick={() => inputRef.current?.click()}

              onDragOver={(e) => e.preventDefault()}

              onDrop={(e) => {

                e.preventDefault();

                selectFile(e.dataTransfer.files[0]);

              }}

            >

              <span className="upload-icon">

                <UploadCloud size={25} />

              </span>

              <strong>

                Drop your image here

              </strong>

              <span>

                or <u>browse files</u> from your device

              </span>

              <small>

                Supported formats: JPG and PNG

              </small>

            </button>

          ) : (

            <div className="preview-wrap">

              <img

                src={preview}

                alt="Selected MRI scan preview"

                className="preview-image"

              />

              <div className="file-row">

                <FileImage size={17} />

                <span>{file?.name}</span>

                <button

                  onClick={reset}

                  aria-label="Remove image"

                >

                  <X size={17} />

                </button>

              </div>

            </div>

          )}


          <input

            ref={inputRef}

            type="file"

            accept="image/png,image/jpeg"

            hidden

            onChange={(e) => selectFile(e.target.files?.[0])}

          />


          <button

            className="primary-button"

            disabled={!file || loading}

            onClick={analyse}

          >

            {loading ? (

              <>

                <Loader2 className="spin" size={17} />

                Analysing image...

              </>

            ) : (

              <>

                <Activity size={17} />

                Analyse MRI image

              </>

            )}

          </button>


          {error && (

            <p className="error-message">

              {error}

            </p>

          )}

        </div>



        {/* RESULTS PANEL */}

        <div className="panel result-panel">

          <div className="panel-heading">

            <div>

              <span className="step">02</span>

              <h2>Analysis result</h2>

            </div>

            <span className="live-tag">

              MODEL OUTPUT

            </span>

          </div>


          {!result ? (

            <div className="empty-result">

              <div className="empty-art">

                <Brain size={38} />

              </div>

              <strong>

                Waiting for an image

              </strong>

              <p>

                Your model prediction and class probabilities
                will appear here after analysis.

              </p>

            </div>

          ) : (

            <div className="result-content">

              <div className="result-success">

                <CheckCircle2 size={17} />

                Prediction generated

              </div>


              <span className="result-label">

                PREDICTED CATEGORY

              </span>


              <h3>

                {result.class_name}

              </h3>


              {/* CONFIDENCE */}

              <div className="confidence">

                <span>

                  Model confidence

                </span>

                <strong>

                  {formatPercentage(result.confidence)}

                </strong>

              </div>


              <div className="meter">

                <span

                  style={{

                    width: `${Math.min(
                      100,
                      Math.max(0, result.confidence)
                    )}%`,

                  }}

                />

              </div>


              {/* CLASS PROBABILITIES */}

              <div className="prob-title">

                CLASS PROBABILITIES

              </div>


              {Object.entries(result.probabilities).map(

                ([name, value]) => (

                  <div className="prob-row" key={name}>

                    <div>

                      <span>{name}</span>

                      <strong>

                        {formatPercentage(value)}

                      </strong>

                    </div>


                    <div className="meter thin">

                      <span

                        style={{

                          width: `${Math.min(
                            100,
                            Math.max(0, value)
                          )}%`,

                        }}

                      />

                    </div>

                  </div>

                )

              )}


              <button

                className="secondary-button"

                onClick={reset}

              >

                Analyse another image

              </button>


              {result.disclaimer && (

                <p className="result-disclaimer">

                  {result.disclaimer}

                </p>

              )}

            </div>

          )}

        </div>

      </section>



      {/* MODEL CLASSES */}

      <section className="class-strip">

        <div>

          <span className="strip-label">

            MODEL CLASSES

          </span>

          <strong>

            Four classification categories

          </strong>

        </div>


        {[

          "Glioma",

          "Meningioma",

          "No Tumor",

          "Pituitary",

        ].map((label, i) => (

          <span className="class-chip" key={label}>

            <i>

              {String(i + 1).padStart(2, "0")}

            </i>

            {label}

          </span>

        ))}

      </section>



      {/* FOOTER */}

      <footer>

        <span>

          NEUROSCAN <i>·</i> DEEP LEARNING RESEARCH

        </span>

        <span>

          Built with PyTorch &amp; ResNet18

        </span>

      </footer>



      {/* DISCLAIMER */}

      <div className="disclaimer">

        <ShieldAlert size={16} />

        <p>

          <strong>Research disclaimer:</strong>{" "}

          This is an academic demonstration, not a medical device.
          It is not clinically validated and must not be used for
          diagnosis or treatment decisions. Predictions require
          review by qualified medical professionals.

        </p>

      </div>

    </main>

  );

}