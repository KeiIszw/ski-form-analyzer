/**
 * 「Motion Photo（連続分解写真）」タブコンポーネント。
 *
 * 1ターン分の区間から複数コマのスキーヤーを切り抜いて1枚の画像へ合成し、
 * 重心軌跡・骨格ラインの可視化と PNG 保存を提供する。
 */

import React, { useEffect, useRef, useState } from 'react';
import type { AnalyzedRun, MotionPhotoOptions } from '../types';
import { generateMotionPhoto, type MotionPhotoResult } from '../lib/motionPhoto';

interface MotionPhotoTabProps {
  /** 解析タブと共有中の動画 URL。 */
  videoUrl: string | null;
  /** 解析タブでデコード済みの `<video>` 参照（多重デコーダ衝突を避けるため再利用する）。 */
  sharedVideoRef: React.RefObject<HTMLVideoElement | null>;
  /** 現在の解析結果（検出済みターンからワンタップ選択するために使用）。 */
  currentRun: AnalyzedRun | null;
  /** 外部（ターン一覧）から渡された初期区間。 */
  presetRange: { startSec: number; endSec: number } | null;
}

export const MotionPhotoTab: React.FC<MotionPhotoTabProps> = ({
  videoUrl,
  sharedVideoRef,
  currentRun,
  presetRange,
}) => {
  const [startSec, setStartSec] = useState(0);
  const [endSec, setEndSec] = useState(2.5);
  const [frameCount, setFrameCount] = useState(6);
  const [layoutMode, setLayoutMode] = useState<'fixed' | 'panSpread'>('fixed');
  const [showTrajectory, setShowTrajectory] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressMsg, setProgressMsg] = useState('');
  const [result, setResult] = useState<MotionPhotoResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // 動画切り替え時に実行中の生成を安全に中断し結果をリセットする
  useEffect(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsGenerating(false);
    setResult(null);
    setErrorMsg(null);
  }, [videoUrl]);

  useEffect(() => {
    if (presetRange) {
      setStartSec(presetRange.startSec);
      setEndSec(presetRange.endSec);
    } else if (currentRun && currentRun.turns.length > 0) {
      setStartSec(currentRun.turns[0].startSec);
      setEndSec(currentRun.turns[0].endSec);
    } else if (currentRun) {
      setStartSec(currentRun.rangeSec.start);
      setEndSec(Math.min(currentRun.rangeSec.end, currentRun.rangeSec.start + 2.5));
    }
  }, [presetRange, currentRun]);

  const handleGenerate = async () => {
    if (!videoUrl) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setErrorMsg(null);
    setIsGenerating(true);
    setProgressPct(5);
    setProgressMsg('準備中…');

    const options: MotionPhotoOptions = {
      startSec,
      endSec: Math.max(startSec + 0.3, endSec),
      frameCount,
      layoutMode,
      showTrajectory,
      showSkeleton,
    };

    try {
      const output = await generateMotionPhoto(
        videoUrl,
        options,
        (pct, msg) => {
          if (!controller.signal.aborted) {
            setProgressPct(pct);
            setProgressMsg(msg);
          }
        },
        controller.signal,
        sharedVideoRef.current,
        currentRun?.frames,
      );
      if (!controller.signal.aborted) {
        setResult(output);
      }
    } catch (err) {
      if (!controller.signal.aborted && (err as Error).name !== 'AbortError') {
        setErrorMsg(
          err instanceof Error ? err.message : 'Motion Photo の生成中にエラーが発生しました。',
        );
      }
    } finally {
      if (abortRef.current === controller) {
        setIsGenerating(false);
        abortRef.current = null;
      }
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
  };

  if (!videoUrl) {
    return (
      <div className="card">
        <div className="card-title">Motion Photo（多重露光・連続分解写真）</div>
        <p className="muted">
          先に「解析」タブでスキー動画を選択してください。選択した動画の任意のターンを1枚の連続写真に合成できます。
        </p>
      </div>
    );
  }

  return (
    <>
      <div className="card">
        <div className="card-title">Motion Photo 設定</div>

        {currentRun && currentRun.turns.length > 0 && (
          <div style={{ marginBottom: 10 }}>
            <div className="muted" style={{ marginBottom: 6 }}>
              検出ターンから区間をセット:
            </div>
            <div className="row">
              {currentRun.turns.map((turn) => (
                <button
                  key={turn.id}
                  type="button"
                  className="btn btn-chip"
                  onClick={() => {
                    setStartSec(turn.startSec);
                    setEndSec(turn.endSec);
                  }}
                >
                  #{turn.id} {turn.direction === 'left' ? '左' : '右'} ({turn.startSec}s–
                  {turn.endSec}s)
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="range-row">
          <span>開始 (秒)</span>
          <input
            type="number"
            className="select-input"
            step={0.1}
            min={0}
            value={startSec}
            onChange={(e) => setStartSec(Math.max(0, Number(e.target.value)))}
          />
          <span>{startSec.toFixed(1)}s</span>
        </div>
        <div className="range-row">
          <span>終了 (秒)</span>
          <input
            type="number"
            className="select-input"
            step={0.1}
            min={startSec + 0.3}
            value={endSec}
            onChange={(e) => setEndSec(Math.max(startSec + 0.3, Number(e.target.value)))}
          />
          <span>{endSec.toFixed(1)}s</span>
        </div>
        <div className="range-row">
          <span>コマ数</span>
          <input
            type="range"
            min={4}
            max={10}
            step={1}
            value={frameCount}
            onChange={(e) => setFrameCount(Number(e.target.value))}
          />
          <span>{frameCount} 枚</span>
        </div>

        <div className="row" style={{ marginTop: 10 }}>
          <select
            className="select-input"
            value={layoutMode}
            onChange={(e) => setLayoutMode(e.target.value as 'fixed' | 'panSpread')}
            aria-label="カメラ撮影モード"
          >
            <option value="fixed">固定カメラ合成（元座標に重ねる）</option>
            <option value="panSpread">追尾カメラ展開（左→右へ等間隔配置）</option>
          </select>

          <label className="row muted" style={{ cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={showTrajectory}
              onChange={(e) => setShowTrajectory(e.target.checked)}
            />
            重心軌跡
          </label>
          <label className="row muted" style={{ cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={showSkeleton}
              onChange={(e) => setShowSkeleton(e.target.checked)}
            />
            骨格ライン
          </label>
        </div>

        <div className="row" style={{ marginTop: 12 }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={isGenerating}
            onClick={handleGenerate}
          >
            {isGenerating ? '合成中…' : 'Motion Photo を生成'}
          </button>
          {isGenerating && (
            <button type="button" className="btn btn-danger" onClick={handleCancel}>
              中止
            </button>
          )}
        </div>

        {isGenerating && (
          <div style={{ marginTop: 10 }}>
            <div className="row-between muted" style={{ marginBottom: 4 }}>
              <span>{progressMsg}</span>
              <span>{progressPct}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${progressPct}%` }} />
            </div>
          </div>
        )}

        {errorMsg && (
          <div className="error-banner" style={{ marginTop: 10 }}>
            {errorMsg}
          </div>
        )}
      </div>

      {result && (
        <div className="card">
          <div className="card-title">
            <span>生成結果（{result.compositedCount} コマ合成）</span>
            <a
              className="btn btn-sm btn-primary"
              href={result.dataUrl}
              download={`edgetrace-motion-${startSec.toFixed(1)}s.png`}
              style={{ textDecoration: 'none' }}
            >
              PNG 保存
            </a>
          </div>
          <img
            src={result.dataUrl}
            alt="生成されたスキー Motion Photo"
            className="motion-preview"
          />
        </div>
      )}
    </>
  );
};
