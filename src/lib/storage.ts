/**
 * IndexedDB を用いた解析履歴のローカル永続化モジュール。
 *
 * 動画バイナリ本体はブラウザ容量を圧迫するため保存せず、
 * 解析済み指標・ターン一覧・コーチング結果・軽量サムネイルのみを保存する。
 * 外部サーバーとの通信は一切発生しない。
 */

import type { AnalyzedRun } from '../types';

const DB_NAME = 'edgetrace_ski_analyzer_v1';
const DB_VERSION = 1;
const STORE_NAME = 'runs';

/** IndexedDB を開く（初回はオブジェクトストアを自動作成する）。 */
function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        store.createIndex('createdAt', 'createdAt', { unique: false });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('IndexedDB を開けませんでした。'));
  });
}

/** 解析結果を1件保存（同一 ID があれば上書き）する。 */
export async function saveRunToHistory(run: AnalyzedRun): Promise<void> {
  const db = await openDatabase();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(run);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('履歴の保存に失敗しました。'));
      tx.onabort = () => reject(tx.error ?? new Error('履歴の保存が中断されました。'));
    });
  } finally {
    db.close();
  }
}

/** 保存済みの全解析履歴を新しい順で取得する。 */
export async function loadRunHistory(): Promise<AnalyzedRun[]> {
  const db = await openDatabase();
  try {
    const runs = await new Promise<AnalyzedRun[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve((req.result as AnalyzedRun[]) ?? []);
      req.onerror = () => reject(req.error ?? new Error('履歴の読み込みに失敗しました。'));
    });
    return runs.sort((a, b) => (a.createdAt < b.createdAt ? 1 : -1));
  } finally {
    db.close();
  }
}

/** 指定 ID の解析履歴を1件削除する。 */
export async function deleteRunFromHistory(id: string): Promise<void> {
  const db = await openDatabase();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('履歴の削除に失敗しました。'));
      tx.onabort = () => reject(tx.error ?? new Error('履歴の削除が中断されました。'));
    });
  } finally {
    db.close();
  }
}
