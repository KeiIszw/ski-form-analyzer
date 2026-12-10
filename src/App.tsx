/**
 * EdgeTrace ルートアプリケーションコンポーネント。
 *
 * 4つの主要タブ（解析 / Motion Photo / 並列比較 / 履歴）を統合し、
 * 選択中の動画 URL と IndexedDB の解析履歴をタブ間で共有する。
 */

import React, { useEffect, useState } from 'react';
import type { AnalyzedRun } from './types';
import { AnalyzeTab } from './components/AnalyzeTab';
import { MotionPhotoTab } from './components/MotionPhotoTab';
import { CompareTab } from './components/CompareTab';
import { HistoryTab } from './components/HistoryTab';
import { deleteRunFromHistory, loadRunHistory, saveRunToHistory } from './lib/storage';

type TabKey = 'analyze' | 'motion' | 'compare' | 'history';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabKey>('analyze');
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoFileName, setVideoFileName] = useState('');
  const [currentRun, setCurrentRun] = useState<AnalyzedRun | null>(null);
  const [historyRuns, setHistoryRuns] = useState<AnalyzedRun[]>([]);
  const [motionPresetRange, setMotionPresetRange] = useState<{
    startSec: number;
    endSec: number;
  } | null>(null);

  // 起動時に IndexedDB から過去の解析履歴を読み込む
  useEffect(() => {
    loadRunHistory()
      .then((runs) => setHistoryRuns(runs))
      .catch(() => {
        // プライベートブラウジング等で IndexedDB が使えない場合は空のまま継続する
      });
  }, []);

  // Blob URL のメモリリークを防ぐため差し替え・アンマウント時に解放する
  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handleSelectVideo = (file: File) => {
    const nextUrl = URL.createObjectURL(file);
    setVideoUrl(nextUrl);
    setVideoFileName(file.name);
    setCurrentRun(null);
    setMotionPresetRange(null);
  };

  const handleRunAnalyzed = async (run: AnalyzedRun) => {
    setCurrentRun(run);
    setHistoryRuns((prev) => [run, ...prev.filter((r) => r.id !== run.id)]);
    try {
      await saveRunToHistory(run);
    } catch {
      // 保存失敗時も画面上の解析結果閲覧は継続させる
    }
  };

  const handleDeleteRun = async (id: string) => {
    setHistoryRuns((prev) => prev.filter((r) => r.id !== id));
    if (currentRun?.id === id) setCurrentRun(null);
    try {
      await deleteRunFromHistory(id);
    } catch {
      // 削除エラーは無視
    }
  };

  const handleJumpToMotionPhoto = (startSec: number, endSec: number) => {
    setMotionPresetRange({ startSec, endSec });
    setActiveTab('motion');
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
        <span className="privacy-badge">100% 端末内処理</span>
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
          className={`tab-btn ${activeTab === 'motion' ? 'active' : ''}`}
          onClick={() => setActiveTab('motion')}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="3" y="4" width="18" height="16" rx="2" />
            <circle cx="9" cy="10" r="2" />
            <path d="M21 15l-5-5-6 6-3-3-4 4" />
          </svg>
          <span>分解写真</span>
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

        <button
          type="button"
          className={`tab-btn ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="9" />
            <path d="M12 7v5l3 2" />
          </svg>
          <span>履歴</span>
        </button>
      </nav>

      <main className="app-main">
        {activeTab === 'analyze' && (
          <AnalyzeTab
            videoUrl={videoUrl}
            videoFileName={videoFileName}
            onSelectVideo={handleSelectVideo}
            currentRun={currentRun}
            onRunAnalyzed={handleRunAnalyzed}
            onJumpToMotionPhoto={handleJumpToMotionPhoto}
          />
        )}
        {activeTab === 'motion' && (
          <MotionPhotoTab
            videoUrl={videoUrl}
            currentRun={currentRun}
            presetRange={motionPresetRange}
          />
        )}
        {activeTab === 'compare' && <CompareTab primaryVideoUrl={videoUrl} />}
        {activeTab === 'history' && (
          <HistoryTab
            runs={historyRuns}
            onOpenRun={(run) => {
              setCurrentRun(run);
              setActiveTab('analyze');
            }}
            onDeleteRun={handleDeleteRun}
          />
        )}
      </main>
    </div>
  );
};
