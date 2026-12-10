/**
 * 「履歴・進捗（History）」タブコンポーネント。
 *
 * IndexedDB に保存された過去の解析ラン一覧、総合スコア・対称性スコアの推移グラフ、
 * 過去データの再表示および削除を提供する。
 */

import React from 'react';
import type { AnalyzedRun } from '../types';

interface HistoryTabProps {
  /** 保存済みの解析ラン一覧（新しい順）。 */
  runs: AnalyzedRun[];
  /** 選択したランを解析タブで開くコールバック。 */
  onOpenRun: (run: AnalyzedRun) => void;
  /** 指定ランを削除するコールバック。 */
  onDeleteRun: (id: string) => void;
}

export const HistoryTab: React.FC<HistoryTabProps> = ({ runs, onOpenRun, onDeleteRun }) => {
  if (runs.length === 0) {
    return (
      <div className="card">
        <div className="card-title">解析履歴・シーズン進捗</div>
        <p className="muted">
          まだ保存された解析履歴がありません。「解析」タブで動画を解析すると自動的にこの端末の
          IndexedDB に保存されます。
        </p>
      </div>
    );
  }

  // 推移グラフ用に古い順へ並べる
  const chronological = [...runs].reverse();

  return (
    <>
      {chronological.length >= 2 && (
        <div className="card">
          <div className="card-title">
            <span>スコア推移（直近 {chronological.length} ラン）</span>
            <span className="muted">青: 総合 / 緑: 左右対称性</span>
          </div>
          <ProgressTrendChart runs={chronological} />
        </div>
      )}

      <div className="card">
        <div className="card-title">
          <span>保存済みラン一覧（{runs.length} 件）</span>
          <span className="muted">端末ローカル保存</span>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {runs.map((run) => (
            <div key={run.id} className="history-item">
              {run.thumbnailDataUrl ? (
                <img src={run.thumbnailDataUrl} alt={run.fileName} className="history-thumb" />
              ) : (
                <div className="history-thumb" />
              )}
              <div>
                <div className="row-between">
                  <strong style={{ fontSize: '0.88rem', wordBreak: 'break-all' }}>
                    {run.fileName}
                  </strong>
                  <span className="muted" style={{ fontSize: '0.74rem' }}>
                    {new Date(run.createdAt).toLocaleString('ja-JP', {
                      month: 'numeric',
                      day: 'numeric',
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </span>
                </div>
                <div className="muted" style={{ margin: '3px 0 6px' }}>
                  総合 <strong>{run.summary.overallScore}</strong>点 / 対称性{' '}
                  <strong>{run.summary.symmetryScore}%</strong> / {run.summary.turnCount}ターン /
                  外向傾 {run.summary.avgAngulationDeg}°
                </div>
                <div className="row">
                  <button type="button" className="btn btn-sm" onClick={() => onOpenRun(run)}>
                    結果を表示
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    onClick={() => onDeleteRun(run.id)}
                  >
                    削除
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </>
  );
};

/** 総合スコアと左右対称性スコアの推移を描く SVG 折れ線グラフ。 */
const ProgressTrendChart: React.FC<{ runs: AnalyzedRun[] }> = ({ runs }) => {
  const width = 600;
  const height = 140;
  const padX = 20;
  const padY = 16;

  const toX = (i: number) =>
    padX + (i / Math.max(1, runs.length - 1)) * (width - padX * 2);
  const toY = (score: number) =>
    height - padY - (Math.max(0, Math.min(100, score)) / 100) * (height - padY * 2);

  const overallPath = runs
    .map((r, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(r.summary.overallScore).toFixed(1)}`)
    .join(' ');
  const symmetryPath = runs
    .map((r, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(r.summary.symmetryScore).toFixed(1)}`)
    .join(' ');

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      style={{ width: '100%', height: 'auto', display: 'block' }}
      role="img"
      aria-label="スコア推移グラフ"
    >
      {[25, 50, 75].map((lv) => (
        <line
          key={lv}
          x1={padX}
          y1={toY(lv)}
          x2={width - padX}
          y2={toY(lv)}
          stroke="rgba(148, 163, 184, 0.16)"
        />
      ))}
      <path d={overallPath} fill="none" stroke="#38bdf8" strokeWidth={2.5} />
      <path d={symmetryPath} fill="none" stroke="#34d399" strokeWidth={2} strokeDasharray="5 3" />
      {runs.map((r, i) => (
        <circle key={r.id} cx={toX(i)} cy={toY(r.summary.overallScore)} r={4} fill="#38bdf8" />
      ))}
    </svg>
  );
};
