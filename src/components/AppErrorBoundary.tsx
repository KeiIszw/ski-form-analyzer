/**
 * アプリ全体の描画エラーを受け止め、真っ黒な画面のまま止まらないようにするエラー境界。
 *
 * React は描画中の例外でツリー全体を外すため、暗い背景だけが残り「画面が黒くなった」ように見える。
 * ここでエラー内容と端末情報を表示し、再読み込みできるようにする（不具合報告の手がかりにもなる）。
 */

import React from 'react';

interface AppErrorBoundaryState {
  error: Error | null;
}

export class AppErrorBoundary extends React.Component<{ children: React.ReactNode }, AppErrorBoundaryState> {
  state: AppErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): AppErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    // 開発者ツールで原因箇所を追えるよう、コンポーネントの位置も残す
    console.error('[AppErrorBoundary]', error, info.componentStack);
  }

  render(): React.ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div className="app-shell" style={{ padding: 16 }}>
        <div className="card">
          <div className="card-title">
            <span>エラーが発生しました</span>
          </div>
          <div className="error-banner" style={{ wordBreak: 'break-word' }}>
            {error.name}: {error.message}
          </div>
          <div className="muted" style={{ marginTop: 8, wordBreak: 'break-word' }}>
            {typeof navigator !== 'undefined' ? navigator.userAgent : ''}
          </div>
          <button
            type="button"
            className="btn btn-primary"
            style={{ marginTop: 12 }}
            onClick={() => window.location.reload()}
          >
            再読み込み
          </button>
        </div>
      </div>
    );
  }
}
