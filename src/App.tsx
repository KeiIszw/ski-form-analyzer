/**
 * EdgeTrace ルートアプリケーションコンポーネント。
 *
 * 2つの主要タブ（解析 / 比較）を常時マウント状態で切り替え、
 * タブ移動で比較動画・マークアップ・再生位置が失われないようにする。
 */

import React, { useEffect, useState } from 'react';
import type { AnalyzedRun } from './types';
import { AnalyzeTab } from './components/AnalyzeTab';
import { CompareTab } from './components/CompareTab';

type TabKey = 'analyze' | 'compare';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabKey>('analyze');
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoFileName, setVideoFileName] = useState('');
  const [currentRun, setCurrentRun] = useState<AnalyzedRun | null>(null);

  // Blob URL は旧 <video> のアンマウント完了後に遅延解放し、動画切替直後のデコーダ競合を防ぐ
  useEffect(() => {
    if (!videoUrl) return;
    const urlToRevoke = videoUrl;
    return () => {
      window.setTimeout(() => URL.revokeObjectURL(urlToRevoke), 1000);
    };
  }, [videoUrl]);

  const handleSelectVideo = (file: File) => {
    const nextUrl = URL.createObjectURL(file);
    setVideoUrl(nextUrl);
    setVideoFileName(file.name);
    setCurrentRun(null);
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <img src="/icon.svg" alt="" className="brand-icon" />
          <div>
            <div className="brand-title">EdgeTrace</div>
            <div className="brand-sub">Ski Video AI Analyzer</div>
          </div>
        </div>
      </header>

      <nav className="tab-nav" aria-label="メインナビゲーション">
        <button
          type="button"
          className={`tab-btn ${activeTab === 'analyze' ? 'active' : ''}`}
          onClick={() => setActiveTab('analyze')}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M3 17l6-6 4 4 8-8" />
            <path d="M17 7h4v4" />
          </svg>
          <span>解析</span>
        </button>

        <button
          type="button"
          className={`tab-btn ${activeTab === 'compare' ? 'active' : ''}`}
          onClick={() => setActiveTab('compare')}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="3" y="4" width="8" height="16" rx="1.5" />
            <rect x="13" y="4" width="8" height="16" rx="1.5" />
          </svg>
          <span>比較</span>
        </button>
      </nav>

      <main className="app-main">
        <div
          style={{
            display: activeTab === 'analyze' ? 'flex' : 'none',
            flexDirection: 'column',
            gap: 14,
          }}
        >
          <AnalyzeTab
            isActive={activeTab === 'analyze'}
            videoUrl={videoUrl}
            videoFileName={videoFileName}
            currentRun={currentRun}
            onSelectVideo={handleSelectVideo}
            onRunAnalyzed={setCurrentRun}
          />
        </div>

        <div
          style={{
            display: activeTab === 'compare' ? 'flex' : 'none',
            flexDirection: 'column',
            gap: 14,
          }}
        >
          <CompareTab isActive={activeTab === 'compare'} primaryVideoUrl={videoUrl} />
        </div>
      </main>
    </div>
  );
};
