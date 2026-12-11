/**
 * 3D 姿勢タブ。解析タブで選んでいるコマの姿勢を 3D の人形（マネキン）で表示し、関節をドラッグして動かせる。
 *
 * - 初めて表示した時に、解析結果の 2D 骨格列を `liftRunTo3D`（MotionAGFormer-XS）で 3D 化する。
 *   結果はラン ID ごとにこのコンポーネント内でキャッシュする（数秒〜十数秒かかるため）。
 * - 表示時刻は解析タブの再生位置（`timeSec`）に追従する。タブ内のスライダー・コマ送り・再生でも動かせ、
 *   スライダー・コマ送り・一時停止で決めた時刻は `onSeek` で解析タブへ返す（再生中の毎フレームは送らない）。
 * - 関節をドラッグすると、親関節を中心に骨の長さを保ったまま回転し、子孫の関節も一緒に動く。
 *   編集した姿勢はコマごとに保持するが、解析結果や保存データには書き戻さない（表示上の試し用）。
 *
 * three.js のシーンはマウント時に1回だけ作り、姿勢の変化はメッシュの位置・回転の更新で反映する。
 * ポインタ操作のハンドラもマウント時に登録するため、最新の姿勢やコマ番号は ref 経由で参照する。
 */

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { AnalyzedRun } from '../types';
import {
  H36M,
  H36M_JOINT_COUNT,
  H36M_JOINT_LABELS,
  H36M_PARENTS,
  computePose3DMetrics,
  frameIndexAtTime,
  getPoseAt,
  rotateSubtree,
  type PoseTrack,
  type Vec3,
} from '../lib/pose3d';
import { liftRunTo3D } from '../lib/poseLifter';

interface Pose3DTabProps {
  /** タブが表示中か（非表示中は描画ループと 3D 化処理を止める）。 */
  isActive: boolean;
  /** 解析タブの現在の解析結果。 */
  run: AnalyzedRun | null;
  /** 解析タブの現在の再生位置（秒）。 */
  timeSec: number;
  /** 3D タブで時刻を動かした時に解析タブへ反映するためのコールバック。 */
  onSeek?: (timeSec: number) => void;
}

type LiftState =
  | { status: 'idle' }
  | { status: 'running'; done: number; total: number }
  | { status: 'ready'; track: PoseTrack }
  | { status: 'error'; message: string };

type ViewPreset = 'video' | 'side' | 'top';

/** 左半身（青）・右半身（赤）・体幹（灰）の色。解析タブの UI 配色（--accent / --rose）に合わせる。 */
const LEFT_JOINTS = new Set<number>([H36M.L_HIP, H36M.L_KNEE, H36M.L_ANKLE, H36M.L_SHOULDER, H36M.L_ELBOW, H36M.L_WRIST]);
const RIGHT_JOINTS = new Set<number>([H36M.R_HIP, H36M.R_KNEE, H36M.R_ANKLE, H36M.R_SHOULDER, H36M.R_ELBOW, H36M.R_WRIST]);
const COLOR_LEFT = 0x38bdf8;
const COLOR_RIGHT = 0xfb7185;
const COLOR_CENTER = 0xcbd5e1;
const COLOR_JOINT = 0xf1f5f9;
const COLOR_SELECTED = 0xfbbf24;

/**
 * 骨（子関節番号で表す）ごとの太さ（半径、メートル）。人形らしく見えるよう体幹を太く、前腕を細くした目安値。
 * 頭（10）は骨ではなく球で描くので 0。
 */
const BONE_RADIUS: Record<number, number> = {
  [H36M.R_HIP]: 0.05,
  [H36M.L_HIP]: 0.05,
  [H36M.R_KNEE]: 0.058,
  [H36M.L_KNEE]: 0.058,
  [H36M.R_ANKLE]: 0.045,
  [H36M.L_ANKLE]: 0.045,
  [H36M.SPINE]: 0.085,
  [H36M.THORAX]: 0.095,
  [H36M.NECK]: 0.04,
  [H36M.HEAD]: 0,
  [H36M.L_SHOULDER]: 0.045,
  [H36M.R_SHOULDER]: 0.045,
  [H36M.L_ELBOW]: 0.037,
  [H36M.R_ELBOW]: 0.037,
  [H36M.L_WRIST]: 0.03,
  [H36M.R_WRIST]: 0.03,
};

/** 頭の球の半径（メートル）。 */
const HEAD_RADIUS = 0.1;

/**
 * 関節球の半径（メートル）。つながる骨より少し太くして関節の位置が見えるようにする（掴める場所の目印）。
 * 骨盤は体幹の骨が太く球が大きくなりすぎるため上限を設ける。
 */
const JOINT_RADIUS: number[] = Array.from({ length: H36M_JOINT_COUNT }, (_, j) => {
  const adjacent = [BONE_RADIUS[j] ?? 0, ...H36M_PARENTS.flatMap((p, c) => (p === j ? [BONE_RADIUS[c]] : []))];
  return Math.min(0.075, Math.max(0.035, Math.max(...adjacent) * 1.15));
});
/** タップ判定用の見えない球の半径（メートル）。指でも掴めるよう表示より大きくする。 */
const PICK_RADIUS = 0.09;

/**
 * ドラッグで動かせない関節。骨盤は根なので回転の中心が無く、左右の股関節は骨盤からの短い骨で、
 * 動かすと腰の幅が片側だけ歪んで見えるため対象外にする（脚は膝・足首を掴んで動かす）。
 */
const FIXED_JOINTS = new Set<number>([H36M.PELVIS, H36M.R_HIP, H36M.L_HIP]);

/**
 * タップしても選択できない関節。首・頭は動かす機会が少なく、判定球が胸のすぐ上で重なって
 * 胸を掴もうとした時に誤って選ばれやすいため、判定の対象から外す（関節球も表示しない）。
 */
const UNPICKABLE_JOINTS = new Set<number>([H36M.NECK, H36M.HEAD]);

/** スライダーを連続で動かした時、解析タブへのシーク要求をまとめる待ち時間（ミリ秒）。最後の位置だけを送る。 */
const SYNC_DEBOUNCE_MS = 120;

/**
 * 解析タブへシークを送った後、その結果として戻ってくる timeSec を無視する時間（ミリ秒）。
 * 動画のシークは表示コマ単位に丸められるため、戻り値で 3D 側の位置が少しずれて見えるのを防ぐ。
 */
const ECHO_IGNORE_MS = 600;

/** 3D タブ内の再生速度（実時間に対する倍率）。解析タブの既定 0.5x に合わせる。 */
const PLAYBACK_RATE = 0.5;

/** 視点プリセットごとのカメラ方向（注視点から見たカメラの位置の向き）と距離（メートル）。 */
const VIEW_PRESETS: Record<ViewPreset, { dir: Vec3; label: string }> = {
  video: { dir: [0, 0.15, 1], label: '動画視点' },
  side: { dir: [1, 0.15, 0], label: '横' },
  top: { dir: [0, 1, 0.02], label: '上' },
};
const CAMERA_DISTANCE = 3.0;

interface SceneHandles {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  jointMeshes: THREE.Mesh[];
  pickMeshes: THREE.Mesh[];
  boneMeshes: THREE.Mesh[];
  head: THREE.Mesh;
  grid: THREE.GridHelper;
  figure: THREE.Group;
}

/** three.js のシーン（ライト・床・人形のメッシュ）を作る。人形は非表示で作り、`applyPose` で配置する。 */
function createScene(container: HTMLDivElement): SceneHandles {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x0b1220);
  container.appendChild(renderer.domElement);
  renderer.domElement.style.display = 'block';
  // キャンバス上のドラッグでページがスクロールしないようにする（関節操作・視点回転を優先）
  renderer.domElement.style.touchAction = 'none';

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, -0.15, 0);
  camera.position.set(0, 0.3, CAMERA_DISTANCE);
  controls.update();

  scene.add(new THREE.HemisphereLight(0xe2e8f0, 0x1e293b, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(2, 4, 3);
  scene.add(sun);

  const grid = new THREE.GridHelper(4, 16, 0x475569, 0x1e293b);
  scene.add(grid);

  const figure = new THREE.Group();
  figure.visible = false;
  scene.add(figure);

  const colorOf = (j: number) => (LEFT_JOINTS.has(j) ? COLOR_LEFT : RIGHT_JOINTS.has(j) ? COLOR_RIGHT : COLOR_CENTER);

  // 骨は高さ1の円柱を、骨の長さ・太さに合わせて拡大縮小して使う
  const boneGeom = new THREE.CylinderGeometry(1, 1, 1, 16);
  const boneMeshes: THREE.Mesh[] = [];
  for (let j = 0; j < H36M_JOINT_COUNT; j += 1) {
    const mesh = new THREE.Mesh(
      boneGeom,
      new THREE.MeshStandardMaterial({ color: colorOf(j), roughness: 0.55, metalness: 0.05 }),
    );
    mesh.visible = H36M_PARENTS[j] >= 0 && BONE_RADIUS[j] > 0;
    figure.add(mesh);
    boneMeshes.push(mesh);
  }

  // 関節球は半径1の球を JOINT_RADIUS に合わせて拡大縮小して使う
  const jointGeom = new THREE.SphereGeometry(1, 20, 14);
  const pickGeom = new THREE.SphereGeometry(PICK_RADIUS, 10, 8);
  const pickMat = new THREE.MeshBasicMaterial({ visible: false });
  const jointMeshes: THREE.Mesh[] = [];
  const pickMeshes: THREE.Mesh[] = [];
  for (let j = 0; j < H36M_JOINT_COUNT; j += 1) {
    const mesh = new THREE.Mesh(jointGeom, new THREE.MeshStandardMaterial({ color: COLOR_JOINT, roughness: 0.4 }));
    mesh.visible = !UNPICKABLE_JOINTS.has(j);
    figure.add(mesh);
    jointMeshes.push(mesh);
    const pick = new THREE.Mesh(pickGeom, pickMat);
    pick.userData.joint = j;
    figure.add(pick);
    pickMeshes.push(pick);
  }

  const head = new THREE.Mesh(
    new THREE.SphereGeometry(HEAD_RADIUS, 28, 20),
    new THREE.MeshStandardMaterial({ color: COLOR_CENTER, roughness: 0.5 }),
  );
  figure.add(head);

  return { renderer, scene, camera, controls, jointMeshes, pickMeshes, boneMeshes, head, grid, figure };
}

const UP = new THREE.Vector3(0, 1, 0);

/** 姿勢をメッシュへ反映する。pose が null なら人形を隠す。 */
function applyPose(handles: SceneHandles, pose: Vec3[] | null, selected: number | null): void {
  handles.figure.visible = Boolean(pose);
  if (!pose) return;
  const v = pose.map((p) => new THREE.Vector3(p[0], p[1], p[2]));

  for (let j = 0; j < H36M_JOINT_COUNT; j += 1) {
    handles.jointMeshes[j].position.copy(v[j]);
    handles.pickMeshes[j].position.copy(v[j]);
    const mat = handles.jointMeshes[j].material as THREE.MeshStandardMaterial;
    mat.color.setHex(j === selected ? COLOR_SELECTED : COLOR_JOINT);
    mat.emissive.setHex(j === selected ? 0x664400 : 0x000000);
    handles.jointMeshes[j].scale.setScalar(JOINT_RADIUS[j] * (j === selected ? 1.35 : 1));

    const parent = H36M_PARENTS[j];
    const bone = handles.boneMeshes[j];
    if (parent < 0 || !bone.visible) continue;
    const dir = new THREE.Vector3().subVectors(v[j], v[parent]);
    const len = dir.length();
    bone.position.addVectors(v[j], v[parent]).multiplyScalar(0.5);
    bone.quaternion.setFromUnitVectors(UP, len > 1e-6 ? dir.clone().divideScalar(len) : UP);
    bone.scale.set(BONE_RADIUS[j], len, BONE_RADIUS[j]);
  }

  // 頭は首から頭頂方向へ少し寄せた位置に置く（H36M の HEAD は頭頂付近の点のため）
  handles.head.position.lerpVectors(v[H36M.NECK], v[H36M.HEAD], 0.55);
  const headMat = handles.head.material as THREE.MeshStandardMaterial;
  headMat.color.setHex(selected === H36M.HEAD ? COLOR_SELECTED : COLOR_CENTER);

  // 床は低い方の足首のすぐ下へ置く（斜面の傾きは推定できないため水平の目安として表示する）
  const footY = Math.min(v[H36M.L_ANKLE].y, v[H36M.R_ANKLE].y) - 0.06;
  handles.grid.position.set(0, footY, 0);
}

/** キャンバス上のクライアント座標を three.js の正規化デバイス座標（-1〜1）へ変換する。 */
function toNdc(ev: PointerEvent, el: HTMLElement): THREE.Vector2 {
  const rect = el.getBoundingClientRect();
  return new THREE.Vector2(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
}

export const Pose3DTab: React.FC<Pose3DTabProps> = ({ isActive, run, timeSec, onSeek }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const handlesRef = useRef<SceneHandles | null>(null);
  const trackCacheRef = useRef(new Map<string, PoseTrack>());
  /** コマ番号 → 編集後の姿勢。ランが変わったら破棄する。 */
  const editsRef = useRef(new Map<number, Vec3[]>());
  const isActiveRef = useRef(isActive);
  /** 実行中の 3D 化ジョブ。タブ切替では止めず、ラン変更・アンマウント時だけ中止する。 */
  const jobRef = useRef<{ runId: string; controller: AbortController } | null>(null);

  const [lift, setLift] = useState<LiftState>({ status: 'idle' });
  const [viewTime, setViewTime] = useState(timeSec);
  const [selectedJoint, setSelectedJoint] = useState<number | null>(null);
  const [editTick, setEditTick] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [retryTick, setRetryTick] = useState(0);

  isActiveRef.current = isActive;
  const track = lift.status === 'ready' ? lift.track : null;

  const viewTimeRef = useRef(viewTime);
  viewTimeRef.current = viewTime;
  const onSeekRef = useRef(onSeek);
  onSeekRef.current = onSeek;
  const lastLocalSeekMsRef = useRef(0);
  const syncTimerRef = useRef<number | null>(null);

  // 解析タブで選んだコマに追従する（直前に 3D 側から送ったシークの戻りは無視する）
  useEffect(() => {
    if (performance.now() - lastLocalSeekMsRef.current < ECHO_IGNORE_MS) return;
    setViewTime(timeSec);
  }, [timeSec]);

  /** 3D タブで決めた時刻を、少し待ってから解析タブへ送る。連続操作中は最後の値だけを送る。 */
  const syncToAnalyze = useCallback(() => {
    lastLocalSeekMsRef.current = performance.now();
    if (syncTimerRef.current !== null) window.clearTimeout(syncTimerRef.current);
    syncTimerRef.current = window.setTimeout(() => {
      syncTimerRef.current = null;
      lastLocalSeekMsRef.current = performance.now();
      onSeekRef.current?.(viewTimeRef.current);
    }, SYNC_DEBOUNCE_MS);
  }, []);

  useEffect(
    () => () => {
      if (syncTimerRef.current !== null) window.clearTimeout(syncTimerRef.current);
    },
    [],
  );

  // 1. ランが変わったら編集内容を破棄し、別ランの 3D 化が走っていれば止める
  useEffect(() => {
    editsRef.current = new Map();
    setSelectedJoint(null);
    setIsPlaying(false);
    if (jobRef.current && jobRef.current.runId !== run?.id) {
      jobRef.current.controller.abort();
      jobRef.current = null;
    }
    const cached = run ? trackCacheRef.current.get(run.id) : undefined;
    setLift(cached ? { status: 'ready', track: cached } : { status: 'idle' });
  }, [run]);

  // 2. タブを初めて表示した時に 3D 化を開始する。タブを離れても中止せず、結果はキャッシュする
  useEffect(() => {
    if (!run || !isActive) return;
    if (trackCacheRef.current.has(run.id) || jobRef.current?.runId === run.id) return;
    const controller = new AbortController();
    jobRef.current = { runId: run.id, controller };
    const isCurrent = () => jobRef.current?.controller === controller;
    setLift({ status: 'running', done: 0, total: 0 });
    liftRunTo3D(
      run,
      (done, total) => {
        if (isCurrent()) setLift({ status: 'running', done, total });
      },
      controller.signal,
    )
      .then((result) => {
        trackCacheRef.current.set(run.id, result);
        if (!isCurrent()) return;
        jobRef.current = null;
        setLift({ status: 'ready', track: result });
      })
      .catch((err: unknown) => {
        if (!isCurrent()) return;
        jobRef.current = null;
        setLift({ status: 'error', message: err instanceof Error ? err.message : String(err) });
      });
  }, [run, isActive, retryTick]);

  // アンマウント時は実行中の 3D 化を止める。jobRef も空にしておかないと、React StrictMode（開発時）の
  // 「アンマウント→再マウント」で中止済みジョブを実行中と誤認し、再開されずに「中止しました」と表示される
  useEffect(
    () => () => {
      jobRef.current?.controller.abort();
      jobRef.current = null;
    },
    [],
  );

  const frameIndex = track ? frameIndexAtTime(track, viewTime) : null;
  const basePose = useMemo(
    () => (track && frameIndex !== null && track.valid[frameIndex] ? getPoseAt(track, frameIndex) : null),
    [track, frameIndex],
  );
  const pose = useMemo(
    () => (frameIndex !== null ? editsRef.current.get(frameIndex) : undefined) ?? basePose,
    // editTick はドラッグで editsRef が更新されたことを知らせるためのカウンタ
    [basePose, frameIndex, editTick],
  );
  const isEdited = frameIndex !== null && editsRef.current.has(frameIndex);
  const metrics = useMemo(() => (pose ? computePose3DMetrics(pose) : null), [pose]);

  // ハンドラから最新値を読むための ref
  const poseRef = useRef(pose);
  poseRef.current = pose;
  const frameIndexRef = useRef(frameIndex);
  frameIndexRef.current = frameIndex;

  // 3. シーンをマウント時に作り、リサイズ・描画ループ・ポインタ操作を登録する
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const handles = createScene(container);
    handlesRef.current = handles;
    const { renderer, camera, controls } = handles;
    const el = renderer.domElement;

    const resize = () => {
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w === 0 || h === 0) return;
      renderer.setSize(w, h, false);
      el.style.width = '100%';
      el.style.height = '100%';
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    resize();

    let rafId = 0;
    const loop = () => {
      rafId = requestAnimationFrame(loop);
      if (!isActiveRef.current) return;
      controls.update();
      renderer.render(handles.scene, camera);
    };
    rafId = requestAnimationFrame(loop);

    // 関節ドラッグ: 関節を通りカメラに正対する平面上でポインタを追い、親関節からの向きとして使う
    const raycaster = new THREE.Raycaster();
    const dragPlane = new THREE.Plane();
    let dragJoint: number | null = null;
    let dragPointerId: number | null = null;

    const onPointerDown = (ev: PointerEvent) => {
      const current = poseRef.current;
      if (!current || !handles.figure.visible) return;
      raycaster.setFromCamera(toNdc(ev, el), camera);
      const targets = handles.pickMeshes.filter((m) => !UNPICKABLE_JOINTS.has(m.userData.joint as number));
      const hits = raycaster.intersectObjects(targets, false);
      if (hits.length === 0) return;
      // 複数の判定球が重なる場合は、カメラに近い順で最初の「動かせる関節」を優先する
      const hit = hits.find((h) => !FIXED_JOINTS.has(h.object.userData.joint as number)) ?? hits[0];
      const joint = hit.object.userData.joint as number;
      setSelectedJoint(joint);
      if (FIXED_JOINTS.has(joint)) return;
      dragJoint = joint;
      dragPointerId = ev.pointerId;
      controls.enabled = false;
      const normal = new THREE.Vector3();
      camera.getWorldDirection(normal);
      const p = current[joint];
      dragPlane.setFromNormalAndCoplanarPoint(normal, new THREE.Vector3(p[0], p[1], p[2]));
      el.setPointerCapture(ev.pointerId);
      ev.stopPropagation();
    };

    const onPointerMove = (ev: PointerEvent) => {
      if (dragJoint === null || ev.pointerId !== dragPointerId) return;
      const current = poseRef.current;
      const idx = frameIndexRef.current;
      if (!current || idx === null) return;
      raycaster.setFromCamera(toNdc(ev, el), camera);
      const hitPoint = new THREE.Vector3();
      if (!raycaster.ray.intersectPlane(dragPlane, hitPoint)) return;
      const pivot = current[H36M_PARENTS[dragJoint]];
      const next = rotateSubtree(current, dragJoint, [hitPoint.x - pivot[0], hitPoint.y - pivot[1], hitPoint.z - pivot[2]]);
      editsRef.current.set(idx, next);
      poseRef.current = next;
      setEditTick((t) => t + 1);
    };

    const endDrag = (ev: PointerEvent) => {
      if (ev.pointerId !== dragPointerId) return;
      dragJoint = null;
      dragPointerId = null;
      controls.enabled = true;
      if (el.hasPointerCapture(ev.pointerId)) el.releasePointerCapture(ev.pointerId);
    };

    // OrbitControls より先に判定するため capture 段階で登録する
    el.addEventListener('pointerdown', onPointerDown, { capture: true });
    el.addEventListener('pointermove', onPointerMove);
    el.addEventListener('pointerup', endDrag);
    el.addEventListener('pointercancel', endDrag);

    return () => {
      cancelAnimationFrame(rafId);
      observer.disconnect();
      el.removeEventListener('pointerdown', onPointerDown, { capture: true });
      el.removeEventListener('pointermove', onPointerMove);
      el.removeEventListener('pointerup', endDrag);
      el.removeEventListener('pointercancel', endDrag);
      controls.dispose();
      handles.scene.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry.dispose();
          (obj.material as THREE.Material).dispose();
        }
      });
      renderer.dispose();
      el.remove();
      handlesRef.current = null;
    };
  }, []);

  // 4. 姿勢・選択の変化をメッシュへ反映する
  useEffect(() => {
    if (handlesRef.current) applyPose(handlesRef.current, pose, selectedJoint);
  }, [pose, selectedJoint]);

  // 5. タブ内再生: 実時間 × PLAYBACK_RATE で進め、末尾で先頭へ戻る
  useEffect(() => {
    if (!isPlaying || !track || !isActive) return;
    let rafId = 0;
    let last = performance.now();
    const endSec = track.startSec + (track.length - 1) / track.fps;
    const tick = (now: number) => {
      const dt = ((now - last) / 1000) * PLAYBACK_RATE;
      last = now;
      setViewTime((t) => (t + dt > endSec ? track.startSec : Math.max(track.startSec, t + dt)));
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, track, isActive]);

  const setView = useCallback((preset: ViewPreset) => {
    const handles = handlesRef.current;
    if (!handles) return;
    const d = new THREE.Vector3(...VIEW_PRESETS[preset].dir).normalize().multiplyScalar(CAMERA_DISTANCE);
    handles.camera.position.copy(handles.controls.target).add(d);
    handles.controls.update();
  }, []);

  const stepFrame = (delta: number) => {
    if (!track) return;
    setIsPlaying(false);
    const endSec = track.startSec + (track.length - 1) / track.fps;
    setViewTime((t) => Math.min(endSec, Math.max(track.startSec, t + delta / track.fps)));
    syncToAnalyze();
  };

  const resetFrame = () => {
    if (frameIndex === null) return;
    editsRef.current.delete(frameIndex);
    setEditTick((t) => t + 1);
  };

  const resetAll = () => {
    editsRef.current = new Map();
    setEditTick((t) => t + 1);
  };

  const fmt = (deg: number) => `${deg.toFixed(0)}°`;
  const endSec = track ? track.startSec + (track.length - 1) / track.fps : 0;

  return (
    <>
      <div className="card">
        <div className="card-title">
          <span>3D 姿勢</span>
          {track && (
            <span className="muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
              {viewTime.toFixed(2)} 秒
            </span>
          )}
        </div>

        {!run && <p className="muted">解析タブで動画を解析すると、選んだコマの姿勢をここに 3D で表示します。</p>}

        {lift.status === 'running' && (
          <div style={{ marginBottom: 10 }}>
            <div className="row-between muted" style={{ marginBottom: 4 }}>
              <span>2D 骨格から 3D 姿勢を推定中…</span>
              <span>{lift.total > 0 ? `${Math.round((lift.done / lift.total) * 100)}%` : 'モデル読み込み中'}</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${lift.total > 0 ? (lift.done / lift.total) * 100 : 0}%` }} />
            </div>
          </div>
        )}

        {lift.status === 'error' && (
          <div className="warning-banner">
            3D 推定に失敗しました: {lift.message}{' '}
            <button type="button" className="btn btn-sm" onClick={() => setRetryTick((t) => t + 1)}>
              再試行
            </button>
          </div>
        )}

        <div className="pose3d-viewport" ref={containerRef}>
          {track && !pose && <div className="pose3d-overlay muted">このコマは骨格が検出されていません</div>}
          {track && pose && (
            <div className="pose3d-hint">
              {selectedJoint !== null ? `選択中: ${H36M_JOINT_LABELS[selectedJoint]}` : '関節をドラッグして動かせます'}
              {selectedJoint !== null && FIXED_JOINTS.has(selectedJoint) && '（この関節は固定）'}
            </div>
          )}
        </div>

        {track && (
          <>
            <div className="playback-bar">
              <div className="playback-transport">
                <button type="button" className="btn btn-icon" aria-label="前のコマ" onClick={() => stepFrame(-1)}>
                  <svg viewBox="0 0 24 24" fill="currentColor">
                    <path d="M6 5h2v14H6zM20 5v14L9 12z" />
                  </svg>
                </button>
                <button
                  type="button"
                  className="btn btn-icon"
                  aria-label={isPlaying ? '一時停止' : '再生'}
                  onClick={() => {
                    // 一時停止した位置を解析タブへ反映する
                    if (isPlaying) syncToAnalyze();
                    setIsPlaying(!isPlaying);
                  }}
                >
                  {isPlaying ? (
                    <svg viewBox="0 0 24 24" fill="currentColor">
                      <path d="M6 5h4v14H6zM14 5h4v14h-4z" />
                    </svg>
                  ) : (
                    <svg viewBox="0 0 24 24" fill="currentColor">
                      <path d="M7 5v14l12-7z" />
                    </svg>
                  )}
                </button>
                <button type="button" className="btn btn-icon" aria-label="次のコマ" onClick={() => stepFrame(1)}>
                  <svg viewBox="0 0 24 24" fill="currentColor">
                    <path d="M16 5h2v14h-2zM4 5v14l11-7z" />
                  </svg>
                </button>
              </div>
              {(Object.keys(VIEW_PRESETS) as ViewPreset[]).map((key) => (
                <button key={key} type="button" className="btn btn-chip" onClick={() => setView(key)}>
                  {VIEW_PRESETS[key].label}
                </button>
              ))}
              <button type="button" className="btn btn-chip" disabled={!isEdited} onClick={resetFrame}>
                このコマを元に戻す
              </button>
              {editsRef.current.size > 1 && (
                <button type="button" className="btn btn-chip" onClick={resetAll}>
                  すべて元に戻す
                </button>
              )}
            </div>
            <input
              type="range"
              className="pose3d-slider"
              min={track.startSec}
              max={endSec}
              step={1 / track.fps}
              value={Math.min(endSec, Math.max(track.startSec, viewTime))}
              onChange={(e) => {
                setIsPlaying(false);
                setViewTime(Number(e.target.value));
                syncToAnalyze();
              }}
              aria-label="表示するコマ"
            />
          </>
        )}
      </div>

      {metrics && (
        <div className="card">
          <div className="card-title">
            <span>3D 角度{isEdited ? '（編集後）' : ''}</span>
          </div>
          <div className="metrics-grid">
            <div className="metric-box">
              <div className="metric-label">膝の角度 左 / 右</div>
              <div className="metric-value">
                {fmt(metrics.leftKneeDeg)} / {fmt(metrics.rightKneeDeg)}
              </div>
              <div className="metric-sub">180° で伸びきり</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">股関節の角度 左 / 右</div>
              <div className="metric-value">
                {fmt(metrics.leftHipDeg)} / {fmt(metrics.rightHipDeg)}
              </div>
              <div className="metric-sub">肩-腰-膝、小さいほど深く曲げている</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">上体の傾き</div>
              <div className="metric-value">{fmt(metrics.trunkLeanDeg)}</div>
              <div className="metric-sub">画面の上方向に対する骨盤→胸の角度</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">外向（肩と腰のねじれ）</div>
              <div className="metric-value">{fmt(metrics.counterRotationDeg)}</div>
              <div className="metric-sub">上から見た肩ラインと腰ラインの角度差</div>
            </div>
          </div>
          <p className="muted" style={{ marginTop: 10, marginBottom: 0 }}>
            3D は1台のカメラ映像から AI（MotionAGFormer）で奥行きを推定した参考値です。特に奥行き方向は誤差を含みます。
          </p>
        </div>
      )}
    </>
  );
};
