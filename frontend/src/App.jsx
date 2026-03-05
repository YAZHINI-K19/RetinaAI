import { useState, useRef } from 'react';
import axios from 'axios';
import {
  Upload, FileImage, FileBarChart, Crosshair, Map, Activity,
  Droplet, Eye, Focus, Download, Microscope, Info
} from 'lucide-react';

const API_URL = 'http://localhost:8000';

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [activeTab, setActiveTab] = useState('overview');
  const [patientInfo, setPatientInfo] = useState({
    name: 'John Doe',
    age: 45,
    id: `PT-${Math.floor(Math.random() * 9000) + 1000}`
  });

  const fileInputRef = useRef(null);

  const handleFile = (selectedFile) => {
    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResults(null);
    setActiveTab('overview');
  };

  const analyzeImage = async () => {
    if (!file) return;
    setLoading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post(`${API_URL}/analyze`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setResults(response.data);
    } catch (error) {
      console.error("Error analyzing image:", error);
      alert("Failed to analyze image. Ensure backend is running.");
    } finally {
      setLoading(false);
    }
  };

  const downloadReport = async () => {
    if (!results) return;
    setLoading(true);
    const formData = new FormData();
    formData.append('patient_name', patientInfo.name);
    formData.append('patient_age', patientInfo.age);
    formData.append('patient_id', patientInfo.id);
    formData.append('original_b64', results.images.original);
    formData.append('mask_b64', results.images.mask);
    formData.append('overlay_b64', results.images.overlay);
    formData.append('density', results.metrics.density);
    formData.append('thickness', results.metrics.thickness);
    formData.append('fractal_dim', results.metrics.fractal_dim);
    formData.append('tortuosity', results.metrics.tortuosity);

    try {
      const response = await axios.post(`${API_URL}/report`, formData, { responseType: 'blob' });
      const url = window.URL.createObjectURL(new Blob([response.data]));
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', `Report_${patientInfo.id}.pdf`);
      document.body.appendChild(link);
      link.click();
      link.remove();
    } catch (error) {
      console.error("Error downloading report:", error);
    } finally {
      setLoading(false);
    }
  };


  const renderBadge = (density) => {
    if (density < 5) return <span className="badge badge-danger">Low Density Warning</span>;
    if (density > 15) return <span className="badge badge-warning">High Density Warning</span>;
    return <span className="badge badge-success">Normal Ranges</span>;
  };

  return (
    <div className="app-layout" style={{ display: 'block', padding: '2rem', background: 'var(--bg-color)', minHeight: '100vh', color: 'var(--text-primary)' }}>
      <main className="main-content" style={{ maxWidth: '1200px', margin: '0 auto', width: '100%' }}>
        <header className="header" style={{ textAlign: 'left', border: 'none', marginBottom: '2rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '0.5rem' }}>
            <Eye size={38} color="var(--accent-color)" />
            <h1 style={{ fontSize: '2.5rem', margin: 0 }}>RetinaAI <span style={{ fontWeight: 300, color: 'var(--text-secondary)' }}>Analysis Tool</span></h1>
          </div>
          <p style={{ fontSize: '1.1rem', color: 'var(--text-secondary)' }}>Clinical U-Net Segmentation & Morphological Diagnostics Platform</p>
        </header>

        {!results && !loading ? (
          <div className="glass-panel" onDragOver={(e) => e.preventDefault()} onDrop={(e) => {
            e.preventDefault();
            if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
          }}>
            <div className="upload-area" onClick={() => fileInputRef.current.click()} style={{ padding: '6rem 2rem' }}>
              <Upload className="upload-icon" size={48} />
              <div className="upload-text" style={{ fontSize: '1.5rem', marginTop: '1rem' }}>Drag & Drop Retinal Scan</div>
              <div className="upload-subtext">or click to browse files (JPEG, PNG, TIFF)</div>
              <input type="file" ref={fileInputRef} className="file-input" accept="image/*"
                onChange={(e) => e.target.files[0] && handleFile(e.target.files[0])} />
            </div>

            {preview && (
              <div style={{ marginTop: '2rem', textAlign: 'center', padding: '2rem', borderTop: '1px solid var(--panel-border)' }}>
                <img src={preview} alt="Preview" style={{ maxWidth: '400px', borderRadius: '12px', marginBottom: '1.5rem', boxShadow: '0 8px 32px rgba(0,0,0,0.3)' }} />
                <div>
                  <button className="btn" onClick={analyzeImage} style={{ padding: '1rem 2.5rem', fontSize: '1.1rem' }}>
                    <Activity size={20} /> Run Clinical Diagnostics
                  </button>
                </div>
              </div>
            )}
          </div>
        ) : loading ? (
          <div className="glass-panel loader-container" style={{ padding: '8rem 2rem', textAlign: 'center' }}>
            <div className="spinner" style={{ margin: '0 auto' }}></div>
            <h2 style={{ marginTop: '2rem' }}>Processing Retinal Data...</h2>
            <p style={{ color: 'var(--text-secondary)' }}>Running U-Net Segmentation & Morphological Algorithms</p>
          </div>
        ) : (
          <div className="dashboard-grid">
            <div className="results-section">
              <div className="glass-panel" style={{ padding: '1rem 2rem' }}>
                <div className="tabs" style={{ marginBottom: '1.5rem' }}>
                  <button className={`tab ${activeTab === 'overview' ? 'active' : ''}`} onClick={() => setActiveTab('overview')}><Eye size={16} /> Overview</button>
                  <button className={`tab ${activeTab === 'av' ? 'active' : ''}`} onClick={() => setActiveTab('av')}><Droplet size={16} /> A/V Split</button>
                  <button className={`tab ${activeTab === 'anomalies' ? 'active' : ''}`} onClick={() => setActiveTab('anomalies')}><Crosshair size={16} /> Anomalies</button>
                  <button className={`tab ${activeTab === 'optic_disc' ? 'active' : ''}`} onClick={() => setActiveTab('optic_disc')}><Focus size={16} /> Optic Disc</button>
                  <button className={`tab ${activeTab === 'skeleton' ? 'active' : ''}`} onClick={() => setActiveTab('skeleton')}><Map size={16} /> Topology</button>
                </div>

                <div className="image-grid">
                  {activeTab === 'overview' && (
                    <>
                      <div className="image-card"><div className="image-card-header">Original</div><div className="image-container"><img src={`data:image/jpeg;base64,${results.images.original}`} alt="Original" /></div></div>
                      <div className="image-card"><div className="image-card-header">U-Net Mask</div><div className="image-container"><img src={`data:image/jpeg;base64,${results.images.mask}`} alt="Mask" /></div></div>
                      <div className="image-card"><div className="image-card-header">Overlay</div><div className="image-container"><img src={`data:image/jpeg;base64,${results.images.overlay}`} alt="Overlay" /></div></div>
                    </>
                  )}
                  {activeTab === 'av' && <div className="image-card" style={{ gridColumn: '1/-1' }}><div className="image-card-header">A/V Classification</div><div className="image-container"><img src={`data:image/jpeg;base64,${results.images.av_overlay}`} alt="AV" style={{ maxHeight: '500px' }} /></div></div>}
                  {activeTab === 'anomalies' && <div className="image-card" style={{ gridColumn: '1/-1' }}><div className="image-card-header">Anomalies <span className="badge">{results.metrics.anomaly_count} Found</span></div><div className="image-container"><img src={`data:image/jpeg;base64,${results.images.anomaly}`} alt="Anomalies" style={{ maxHeight: '500px' }} /></div></div>}
                  {activeTab === 'optic_disc' && <div className="image-card" style={{ gridColumn: '1/-1' }}><div className="image-card-header">Optic Disc Center <span className="badge">[{results.metrics.optic_disc_loc[0]}, {results.metrics.optic_disc_loc[1]}]</span></div><div className="image-container"><img src={`data:image/jpeg;base64,${results.images.optic_disc}`} alt="OD" style={{ maxHeight: '500px' }} /></div></div>}
                  {activeTab === 'skeleton' && <div className="image-card" style={{ gridColumn: '1/-1' }}><div className="image-card-header">Skeletonization</div><div className="image-container"><img src={`data:image/jpeg;base64,${results.images.skeleton}`} alt="Skeleton" style={{ maxHeight: '500px' }} /></div></div>}
                </div>
              </div>

              <div className="glass-panel" style={{ marginTop: '2rem' }}>
                <h3>Report & Distribution</h3>
                <div className="patient-form">
                  <div className="form-group"><label>Patient ID</label><input type="text" value={patientInfo.id} onChange={(e) => setPatientInfo({ ...patientInfo, id: e.target.value })} /></div>
                  <div className="form-group"><label>Patient Name</label><input type="text" value={patientInfo.name} onChange={(e) => setPatientInfo({ ...patientInfo, name: e.target.value })} /></div>
                  <div className="form-group"><label>Age</label><input type="number" value={patientInfo.age} onChange={(e) => setPatientInfo({ ...patientInfo, age: parseInt(e.target.value) || 0 })} /></div>
                </div>
                <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', marginTop: '1.5rem' }}>
                  <button className="btn" onClick={downloadReport}><Download size={18} /> Download PDF Report</button>
                  <button className="btn btn-secondary" onClick={() => { setResults(null); setFile(null); }}>Reset System</button>
                </div>
              </div>
            </div>

            <div className="metrics-panel">
              <div className="glass-panel">
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '1.5rem' }}>
                  <h3>Diagnostic Metrics</h3>
                  {renderBadge(results.metrics.density)}
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                  <div className={`metric-card ${results.metrics.density < 5 ? 'danger' : 'success'}`}>
                    <div className="metric-info"><span className="metric-title">Vascular Density</span><span className="metric-value">{results.metrics.density.toFixed(2)}%</span></div>
                    <div className="metric-icon"><Activity /></div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-info"><span className="metric-title">Avg. Thickness</span><span className="metric-value">{results.metrics.thickness.toFixed(2)} px</span></div>
                    <div className="metric-icon"><Map /></div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-info"><span className="metric-title">Complexity</span><span className="metric-value">{results.metrics.fractal_dim.toFixed(3)}</span></div>
                    <div className="metric-icon"><Crosshair /></div>
                  </div>
                  <div className={`metric-card ${results.metrics.tortuosity > 0.15 ? 'warning' : ''}`}>
                    <div className="metric-info"><span className="metric-title">Tortuosity Index</span><span className="metric-value">{results.metrics.tortuosity.toFixed(3)}</span></div>
                    <div className="metric-icon"><Droplet /></div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
