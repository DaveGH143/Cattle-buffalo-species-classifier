

import { useState } from "react";
import {
  Upload, ScanLine, Leaf, ArrowRight, ShieldCheck,
  Image as ImageIcon, LoaderCircle, RotateCcw,
  Clock3, Sparkles, Eye
} from "lucide-react";
import "./App.css";

const API_URL = "http://localhost:8000";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleFile = (selectedFile) => {
    if (!selectedFile) return;

    if (!["image/jpeg", "image/png"].includes(selectedFile.type)) {
      setError("Please upload a JPG or PNG image.");
      return;
    }

    if (selectedFile.size > 10 * 1024 * 1024) {
      setError("Image must be smaller than 10 MB.");
      return;
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
  };

  const predict = async () => {
    if (!file) return;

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
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);

    } catch (err) {
      setError(
        err.message || "Unable to connect to the prediction server."
      );
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(null);
    setPreview(null);
    setResult(null);
    setError("");
  };

  return (
    <div className="app">

      {/* NAVIGATION */}

      <nav className="navbar">
        <a className="brand" href="#">
          <div className="brand-icon">
            <Leaf size={22} />
          </div>
          <span>
            Breed<span className="brand-light">Sense</span>
          </span>
        </a>

        <div className="nav-links">
          <a href="#classifier">Classifier</a>
          <a href="#about">About</a>
          <span className="model-tag">
            <span className="live-dot" />
            ResNet50 Active
          </span>
        </div>
      </nav>

      <main>

        {/* HERO SECTION */}

        <section className="hero">
          <div className="hero-content">

            <div className="eyebrow">
              <Sparkles size={14} />
              AI-POWERED BREED IDENTIFICATION
            </div>

            <h1>
              Every breed has
              <br />
              <span>a story.</span> Discover it.
            </h1>

            <p className="hero-description">
              Identify Indian cattle and buffalo breeds using
              deep learning. Simply upload a photograph and
              let AI do the recognition.
            </p>

            <a href="#classifier" className="hero-button">
              Identify a breed
              <ArrowRight size={17} />
            </a>

            <div className="hero-stats">
              <div>
                <strong>26</strong>
                <span>Breeds supported</span>
              </div>

              <div className="stat-divider" />

              <div>
                <strong>ResNet50</strong>
                <span>Deep learning model</span>
              </div>

              <div className="stat-divider" />

              <div>
                <strong>AI</strong>
                <span>Image recognition</span>
              </div>
            </div>
          </div>

          <div className="hero-art">
            <div className="art-circle circle-one" />
            <div className="art-circle circle-two" />

            <div className="art-label">
              <Leaf size={16} />
              Built for Indian livestock
            </div>

            <div className="art-card">
              <img
                src="https://images.unsplash.com/photo-1516467508483-a7212febe31a?w=900"
                alt="Cattle in a green pasture"
              />

              <div className="art-caption">
                <div>
                  <span>INTELLIGENT CLASSIFICATION</span>
                  <strong>Know your breed.</strong>
                </div>
                <ScanLine size={25} />
              </div>
            </div>
          </div>
        </section>

        {/* CLASSIFIER SECTION */}

        <section className="classifier-section" id="classifier">

          <div className="section-heading">
            <div>
              <div className="eyebrow">THE CLASSIFIER</div>
              <h2>Discover your breed</h2>
              <p>
                Upload a clear cattle or buffalo photograph to begin.
              </p>
            </div>

            <div className="secure-tag">
              <ShieldCheck size={16} />
              AI-powered analysis
            </div>
          </div>

          <div className="workspace">

            {/* UPLOAD PANEL */}

            <div className="upload-panel">

              <div className="panel-heading">
                <span className="step-number">01</span>

                <div>
                  <h3>Upload an image</h3>
                  <p>Choose a photograph for identification</p>
                </div>
              </div>

              {!preview ? (

                <label
                  className="dropzone"
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    handleFile(e.dataTransfer.files[0]);
                  }}
                >
                  <input
                    type="file"
                    accept="image/png,image/jpeg"
                    onChange={(e) => handleFile(e.target.files[0])}
                    hidden
                  />

                  <div className="upload-icon">
                    <Upload size={26} />
                  </div>

                  <h3>Drop your image here</h3>

                  <p>
                    or <span>browse files</span> from your device
                  </p>

                  <div className="file-info">
                    <ImageIcon size={14} />
                    JPG or PNG · Maximum 10 MB
                  </div>
                </label>

              ) : (

                <div className="preview-container">
                  <img src={preview} alt="Uploaded cattle" />

                  <button
                    className="remove-image"
                    onClick={reset}
                  >
                    <RotateCcw size={15} />
                    Change image
                  </button>
                </div>

              )}

              {error && (
                <div className="error-message">
                  {error}
                </div>
              )}

              <button
                className="predict-button"
                disabled={!file || loading}
                onClick={predict}
              >
                {loading ? (
                  <>
                    <LoaderCircle className="spin" size={19} />
                    Analyzing image...
                  </>
                ) : (
                  <>
                    Identify breed
                    <ArrowRight size={18} />
                  </>
                )}
              </button>

              <div className="privacy-note">
                <ShieldCheck size={15} />
                Your image is processed for prediction and is not stored by this app.
              </div>

            </div>

            {/* RESULTS PANEL */}

            <div className="results-panel">

              <div className="panel-heading">
                <span className="step-number">02</span>

                <div>
                  <h3>Identification results</h3>
                  <p>Your AI-generated breed analysis</p>
                </div>
              </div>

              {!result ? (

                <div className="empty-results">

                  <div className="result-placeholder-icon">
                    <ScanLine size={36} />
                  </div>

                  <h3>Results will appear here</h3>

                  <p>
                    Upload an image and run the classifier
                    to discover the breed.
                  </p>

                  <div className="waiting-label">
                    <span />
                    WAITING FOR IMAGE
                  </div>

                </div>

              ) : (

                <div className="result-content">

                  <div className="result-success">
                    <ShieldCheck size={16} />
                    ANALYSIS COMPLETE
                  </div>

                  {/* PREDICTED BREED */}

                  <div className="prediction-label">
                    PREDICTED BREED
                  </div>

                  <h2 className="predicted-breed">
                    {result.predicted_breed}
                  </h2>

                  {/* CONFIDENCE */}

                  <div className="confidence-box">
                    <div>
                      <span>Model confidence</span>

                      <strong>
                        {(result.confidence * 100).toFixed(2)}%
                      </strong>
                    </div>

                    <div className="confidence-track">
                      <div
                        className="confidence-fill"
                        style={{
                          width: `${result.confidence * 100}%`
                        }}
                      />
                    </div>
                  </div>

                  {/* TOP PREDICTIONS */}

                  <div className="top-predictions">

                    <h4>TOP 3 PREDICTIONS</h4>

                    {result.top_k.map((item, index) => (
                      <div
                        className="prediction-row"
                        key={item.breed}
                      >
                        <span className="prediction-rank">
                          0{index + 1}
                        </span>

                        <span className="prediction-name">
                          {item.breed}
                        </span>

                        <strong>
                          {(item.confidence * 100).toFixed(2)}%
                        </strong>
                      </div>
                    ))}

                  </div>

                  {/* INFERENCE TIME */}

                  <div className="inference-time">
                    <Clock3 size={15} />
                    Inference time

                    <strong>
                      {result.inference_time_ms.toFixed(2)} ms
                    </strong>
                  </div>

                  {/* GRAD-CAM EXPLANATION */}

                  <div className="gradcam-section">

                    <div className="gradcam-heading">

                      <div>
                        <div className="prediction-label">
                          EXPLAINABLE AI
                        </div>

                        <h3>
                          Why this prediction?
                        </h3>
                      </div>

                      <span className="gradcam-tag">
                        GRAD-CAM
                      </span>

                    </div>

                    <p className="gradcam-description">
                      Grad-CAM highlights image regions that
                      contributed to the model's prediction.
                      Brighter regions indicate stronger
                      positive influence.
                    </p>

                    {result.gradcam_image ? (

                      <div className="gradcam-image-container">
                        <img
                          src={`data:image/png;base64,${result.gradcam_image}`}
                          alt="Grad-CAM heatmap showing image regions influencing the breed prediction"
                        />
                      </div>

                    ) : (

                      <div className="gradcam-unavailable">
                        <Eye size={22} />

                        <p>
                          Grad-CAM visualization is not available
                          for this prediction.
                        </p>

                      </div>

                    )}

                    {result.gradcam_image && (
                      <div className="gradcam-legend">
                        <span className="legend-hot" />
                        Higher influence

                        <span className="legend-cool" />
                        Lower influence
                      </div>
                    )}

                    <p className="gradcam-disclaimer">
                      This visualization indicates influential
                      image regions. It does not establish
                      biological breed characteristics.
                    </p>

                  </div>

                </div>

              )}

            </div>
          </div>
        </section>

        {/* ABOUT SECTION */}

        <section className="about-section" id="about">

          <div className="about-heading">

            <div className="eyebrow">
              BEHIND THE TECHNOLOGY
            </div>

            <h2>Powered by deep learning.</h2>

            <p>
              A computer vision approach to identifying
              India's diverse livestock breeds.
            </p>

          </div>

          <div className="feature-grid">

            <div className="feature-card">
              <div className="feature-icon">
                <ScanLine />
              </div>

              <h3>ResNet50 Architecture</h3>

              <p>
                A pretrained deep convolutional neural network
                fine-tuned for cattle and buffalo breed classification.
              </p>
            </div>

            <div className="feature-card">
              <div className="feature-icon">
                <ImageIcon />
              </div>

              <h3>26 Breed Categories</h3>

              <p>
                Classification across a collection of Indian
                cattle and buffalo breeds.
              </p>
            </div>

            <div className="feature-card">
              <div className="feature-icon">
                <Eye />
              </div>

              <h3>Explainable AI</h3>

              <p>
                Grad-CAM visualizations help inspect the image
                regions that influence the model's predictions.
              </p>
            </div>

          </div>
        </section>

      </main>

      {/* FOOTER */}

      <footer>

        <a className="brand footer-brand" href="#">
          <div className="brand-icon">
            <Leaf size={19} />
          </div>

          <span>
            Breed<span className="brand-light">Sense</span>
          </span>
        </a>

        <span>
          AI-powered livestock breed identification
        </span>

        <span>
          Built with ResNet50
        </span>

      </footer>

    </div>
  );
}

export default App;
