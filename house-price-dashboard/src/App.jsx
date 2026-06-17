import { useState } from 'react';
import { LineChart, BarChart2, TrendingUp, Cpu, X, Maximize2, Zap } from 'lucide-react';
import './App.css';
import data from './data.json';

function App() {
  const [selectedImage, setSelectedImage] = useState(null);

  const formatMoney = (val) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }).format(val);
  const formatPct = (val) => `${val.toFixed(2)}%`;

  return (
    <div className="app-container">
      
      {/* Hero Section */}
      <section className="hero glass animate-fade-in">
        <h1 className="text-gradient">House Price Prediction ML</h1>
        <p>A comprehensive analysis comparing baseline Linear Regression to a high-level Stacking Ensemble model utilizing 229 engineered features.</p>
      </section>

      {/* Model Comparison Panels */}
      <section className="comparison-section animate-fade-in" style={{ animationDelay: '0.1s' }}>
        
        {/* Basic Model Panel */}
        <div className="model-panel glass">
          <h2><LineChart className="text-gradient" size={28} /> Baseline Model</h2>
          <p style={{ color: 'var(--text-secondary)' }}>Standard Linear Regression using 8 basic features.</p>
          
          <div className="metrics-grid">
            <div className="metric-card glass">
              <div className="metric-header">R² Score</div>
              <div className="metric-value">{data.basic.r2.toFixed(4)}</div>
            </div>
            <div className="metric-card glass">
              <div className="metric-header">Mean Abs Error</div>
              <div className="metric-value">{formatMoney(data.basic.mae)}</div>
            </div>
            <div className="metric-card glass">
              <div className="metric-header">Features Used</div>
              <div className="metric-value">{data.basic.features}</div>
            </div>
          </div>
        </div>

        {/* Advanced Model Panel */}
        <div className="model-panel glass" style={{ borderColor: 'rgba(139, 92, 246, 0.4)', boxShadow: '0 0 30px rgba(139, 92, 246, 0.1)' }}>
          <h2><Zap color="#8b5cf6" size={28} /> Advanced Ensemble</h2>
          <p style={{ color: 'var(--text-secondary)' }}>Stacking Regressor combining 8 tuned algorithms.</p>
          
          <div className="metrics-grid">
            <div className="metric-card glass" style={{ borderTop: '2px solid var(--accent-purple)' }}>
              <div className="metric-header">R² Score</div>
              <div className="metric-value text-gradient">{data.advanced.r2.toFixed(4)}</div>
              <div className="metric-trend"><TrendingUp size={16}/> +24.8% improvement</div>
            </div>
            <div className="metric-card glass" style={{ borderTop: '2px solid var(--accent-green)' }}>
              <div className="metric-header">Mean Abs Error</div>
              <div className="metric-value" style={{ color: 'var(--accent-green)' }}>{formatMoney(data.advanced.mae)}</div>
              <div className="metric-trend"><TrendingUp size={16}/> -50.1% error reduction</div>
            </div>
            <div className="metric-card glass" style={{ borderTop: '2px solid var(--accent-blue)' }}>
              <div className="metric-header">Features Engineered</div>
              <div className="metric-value" style={{ color: 'var(--accent-blue)' }}>{data.advanced.features}</div>
            </div>
          </div>
        </div>

      </section>

      {/* Leaderboard Section */}
      <section className="leaderboard-container glass animate-fade-in" style={{ animationDelay: '0.2s' }}>
        <h2><Cpu className="text-gradient" size={28} /> Model Leaderboard (Advanced Pipeline)</h2>
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th>Algorithm</th>
              <th>Validation R²</th>
              <th>RMSLE</th>
              <th>MAE ($)</th>
            </tr>
          </thead>
          <tbody>
            {data.advanced.leaderboard.map((model, idx) => (
              <tr key={idx} className={model.rank === 1 ? 'rank-1' : ''}>
                <td>{model.rank} {model.rank === 1 && <span className="crown">👑</span>}</td>
                <td>{model.name}</td>
                <td>{model.r2.toFixed(4)}</td>
                <td>{model.rmsle.toFixed(5)}</td>
                <td>{formatMoney(model.mae)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {/* Gallery Section */}
      <section className="gallery-section glass animate-fade-in" style={{ animationDelay: '0.3s' }}>
        <h2><BarChart2 className="text-gradient" size={28} /> Visual Insights</h2>
        <p style={{ color: 'var(--text-secondary)', marginTop: '0.5rem' }}>Click any plot to enlarge</p>
        
        <div className="gallery-grid">
          {data.images.map((img, idx) => (
            <div key={idx} className="gallery-item" onClick={() => setSelectedImage(img)}>
              <img src={img.src} alt={img.title} loading="lazy" />
              <div className="gallery-item-title">{img.title}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Lightbox Modal */}
      {selectedImage && (
        <div className="modal-overlay" onClick={() => setSelectedImage(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <button className="close-btn" onClick={() => setSelectedImage(null)}>
              <X size={32} />
            </button>
            <img src={selectedImage.src} alt={selectedImage.title} />
          </div>
        </div>
      )}

      {/* Footer */}
      <footer className="footer-section animate-fade-in" style={{ animationDelay: '0.4s' }}>
        <p>© 2026 House Price ML Analysis. Crafted with precision.</p>
      </footer>

    </div>
  );
}

export default App;
