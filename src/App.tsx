/**
 * EdgeTrace ルートアプリケーションコンポーネント。
 *
 * 3つの主要タブ（解析 / 3D / 比較）を常時マウント状態で切り替え、
 * タブ移動で比較動画・マークアップ・再生位置が失われないようにする。
 * 3D タブは解析タブの解析結果と再生位置を受け取り、そのコマの姿勢を表示する。
 */

import React, { Suspense, lazy, memo, useCallback, useEffect, useState } from 'react';
import type { AnalyzedRun } from './types';
import { AnalyzeTab } from './components/AnalyzeTab';
import { CompareTab } from './components/CompareTab';

type TabKey = 'analyze' | 'compare' | 'pose3d';

/**
 * 解析タブの再生位置を App の state に持つため、再生中は App が頻繁に再描画される。
 * 大きな解析・比較タブが巻き添えで再描画されないよう memo 化する（props は安定した値だけを渡す）。
 */
const MemoAnalyzeTab = memo(AnalyzeTab);
const MemoCompareTab = memo(CompareTab);

/**
 * 3D タブは three.js（約 600 kB）を含むため、初めて開いた時に読み込む。
 * 解析・比較だけを使う場合の初回表示を重くしないため。
 */
const Pose3DTab = lazy(() => import('./components/Pose3DTab').then((m) => ({ default: m.Pose3DTab })));

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabKey>('analyze');
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoFileName, setVideoFileName] = useState('');
  const [currentRun, setCurrentRun] = useState<AnalyzedRun | null>(null);
  /** 解析タブの再生位置（秒）。3D タブの表示コマに使う。 */
  const [analyzeTimeSec, setAnalyzeTimeSec] = useState(0);
  /** 3D タブから解析タブへのシーク要求。同じ時刻への再要求も届くよう id を毎回変える。 */
  const [analyzeSeekRequest, setAnalyzeSeekRequest] = useState<{ timeSec: number; id: number } | null>(null);
  const handlePose3DSeek = useCallback((timeSec: number) => {
    setAnalyzeSeekRequest((prev) => ({ timeSec, id: (prev?.id ?? 0) + 1 }));
  }, []);
  /** 3D タブを一度でも開いたか。開いた後はタブ切替でも状態（3D 化結果・編集）を保つためマウントし続ける。 */
  const [pose3dOpened, setPose3dOpened] = useState(false);
  useEffect(() => {
    if (activeTab === 'pose3d') setPose3dOpened(true);
  }, [activeTab]);

  // Blob URL は旧 <video> のアンマウント完了後に遅延解放し、動画切替直後のデコーダ競合を防ぐ
  useEffect(() => {
    if (!videoUrl) return;
    const urlToRevoke = videoUrl;
    return () => {
      window.setTimeout(() => URL.revokeObjectURL(urlToRevoke), 1000);
    };
  }, [videoUrl]);

  const handleSelectVideo = useCallback((file: File) => {
    const nextUrl = URL.createObjectURL(file);
    setVideoUrl(nextUrl);
    setVideoFileName(file.name);
    setCurrentRun(null);
  }, []);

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
          className={`tab-btn ${activeTab === 'pose3d' ? 'active' : ''}`}
          onClick={() => setActiveTab('pose3d')}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" />
            <path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" />
          </svg>
          <span>3D</span>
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

      {/* 比較タブは2つのウィンドウを並べるので、PC の広い画面では横幅の上限を広げて大きく表示する */}
      <main className={`app-main ${activeTab === 'compare' ? 'is-wide' : ''}`}>
        <div
          style={{
            display: activeTab === 'analyze' ? 'flex' : 'none',
            flexDirection: 'column',
            gap: 14,
          }}
        >
          <MemoAnalyzeTab
            isActive={activeTab === 'analyze'}
            videoUrl={videoUrl}
            videoFileName={videoFileName}
            currentRun={currentRun}
            onSelectVideo={handleSelectVideo}
            onRunAnalyzed={setCurrentRun}
            onTimeChange={setAnalyzeTimeSec}
            seekRequest={analyzeSeekRequest}
          />
        </div>

        <div
          style={{
            display: activeTab === 'compare' ? 'flex' : 'none',
            flexDirection: 'column',
            gap: 14,
          }}
        >
          <MemoCompareTab
            isActive={activeTab === 'compare'}
            primaryVideoUrl={videoUrl}
            currentRun={currentRun}
          />
        </div>

        <div
          style={{
            display: activeTab === 'pose3d' ? 'flex' : 'none',
            flexDirection: 'column',
            gap: 14,
          }}
        >
          {pose3dOpened && (
            <Suspense fallback={<div className="card muted">3D 表示を読み込み中…</div>}>
              <Pose3DTab
                isActive={activeTab === 'pose3d'}
                run={currentRun}
                timeSec={analyzeTimeSec}
                onSeek={handlePose3DSeek}
              />
            </Suspense>
          )}
        </div>
      </main>
    </div>
  );
};
