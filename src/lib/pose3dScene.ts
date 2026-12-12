/**
 * 3D 姿勢のマネキン（人形）を three.js で描く表示部品。3D タブと比較タブの 3D 表示で共用する。
 *
 * React に依存しない class にして、呼び出し側（コンポーネント）が useEffect でマウント時に生成・破棄する。
 * 姿勢の更新は `setPose` でメッシュの位置・回転を書き換えるだけなので、再生中に毎フレーム呼んでも軽い。
 *
 * - `editable: true` の時は関節をドラッグして動かせる（親関節中心の回転、骨の長さは不変）。
 *   ドラッグ結果は `onDrag` に新しい姿勢として渡し、保持・反映は呼び出し側が行う。
 * - 何も無い所のドラッグは OrbitControls による視点の回転・ズームになる。
 * - `setAfterRender` で描画直後のフックを登録でき、動画書き出しでキャンバスを写し取るのに使う
 *   （WebGL の描画バッファは描画直後でないと読めないため、同じフレーム内で写す必要がある）。
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { H36M, H36M_JOINT_COUNT, H36M_PARENTS, rotateSubtree, type Vec3 } from './pose3d';

export type ViewPreset = 'video' | 'side' | 'top';

/** 視点プリセットごとのカメラ方向（注視点から見たカメラの位置の向き）と表示名。 */
export const VIEW_PRESETS: Record<ViewPreset, { dir: Vec3; label: string }> = {
  video: { dir: [0, 0.15, 1], label: '動画と同じ視点' },
  side: { dir: [1, 0.15, 0], label: '横から見る' },
  top: { dir: [0, 1, 0.02], label: '上から見る' },
};

/** 注視点からカメラまでの距離（メートル）。全身（約 1.7m）が縦長の枠にも収まる値。 */
const CAMERA_DISTANCE = 3.0;

/** 左半身（青）・右半身（赤）・体幹（灰）の色。UI 配色（--accent / --rose）に合わせる。 */
const LEFT_JOINTS = new Set<number>([H36M.L_HIP, H36M.L_KNEE, H36M.L_ANKLE, H36M.L_SHOULDER, H36M.L_ELBOW, H36M.L_WRIST]);
const RIGHT_JOINTS = new Set<number>([H36M.R_HIP, H36M.R_KNEE, H36M.R_ANKLE, H36M.R_SHOULDER, H36M.R_ELBOW, H36M.R_WRIST]);
const COLOR_LEFT = 0x38bdf8;
const COLOR_RIGHT = 0xfb7185;
const COLOR_CENTER = 0xcbd5e1;
const COLOR_JOINT = 0xf1f5f9;
const COLOR_SELECTED = 0xfbbf24;
const COLOR_BACKGROUND = 0x0b1220;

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
export const FIXED_JOINTS = new Set<number>([H36M.PELVIS, H36M.R_HIP, H36M.L_HIP]);

/**
 * タップしても選択できない関節。首・頭は動かす機会が少なく、判定球が胸のすぐ上で重なって
 * 胸を掴もうとした時に誤って選ばれやすいため、判定の対象から外す（関節球も表示しない）。
 */
const UNPICKABLE_JOINTS = new Set<number>([H36M.NECK, H36M.HEAD]);

const UP = new THREE.Vector3(0, 1, 0);

export interface Pose3DSceneOptions {
  /** 関節のドラッグ編集を許可するか。 */
  editable: boolean;
  /** 関節がタップで選ばれた時（固定関節も含む）。 */
  onSelect?: (joint: number) => void;
  /** ドラッグで姿勢が変わった時。引数は編集後の姿勢全体。 */
  onDrag?: (pose: Vec3[]) => void;
}

export class Pose3DScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
  private readonly controls: OrbitControls;
  private readonly figure = new THREE.Group();
  private readonly grid: THREE.GridHelper;
  private readonly jointMeshes: THREE.Mesh[] = [];
  private readonly pickMeshes: THREE.Mesh[] = [];
  private readonly boneMeshes: THREE.Mesh[] = [];
  private readonly head: THREE.Mesh;
  private readonly observer: ResizeObserver;
  private rafId = 0;
  private active = true;
  private interactive = true;
  /**
   * 次のフレームで描き直す必要があるか。静止中も毎フレーム描くと iPhone が発熱して
   * 2D 解析や他の処理まで遅くなるため、姿勢・視点・大きさが変わった時だけ描く。
   */
  private needsRender = true;
  private lastW = 0;
  private lastH = 0;
  private pose: Vec3[] | null = null;
  private selected: number | null = null;
  private afterRender: ((canvas: HTMLCanvasElement) => void) | null = null;
  private readonly detachPointer: () => void;

  constructor(
    private readonly container: HTMLDivElement,
    private readonly options: Pose3DSceneOptions,
  ) {
    // 1. レンダラーとカメラ
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(COLOR_BACKGROUND);
    const el = this.renderer.domElement;
    el.style.display = 'block';
    // キャンバス上のドラッグでページがスクロールしないようにする（関節操作・視点回転を優先）
    el.style.touchAction = 'none';
    container.appendChild(el);

    this.controls = new OrbitControls(this.camera, el);
    this.controls.enableDamping = true;
    this.controls.target.set(0, -0.15, 0);
    this.camera.position.set(0, 0.3, CAMERA_DISTANCE);
    this.controls.update();
    // ホイール・ピンチ等で OrbitControls が内部で視点を変えた時も描き直す
    this.controls.addEventListener('change', () => {
      this.needsRender = true;
    });

    // 2. ライトと床
    this.scene.add(new THREE.HemisphereLight(0xe2e8f0, 0x1e293b, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(2, 4, 3);
    this.scene.add(sun);
    this.grid = new THREE.GridHelper(4, 16, 0x475569, 0x1e293b);
    this.scene.add(this.grid);

    // 3. 人形（骨は高さ1の円柱、関節は半径1の球を、それぞれ拡大縮小して使う）
    this.figure.visible = false;
    this.scene.add(this.figure);
    const colorOf = (j: number) => (LEFT_JOINTS.has(j) ? COLOR_LEFT : RIGHT_JOINTS.has(j) ? COLOR_RIGHT : COLOR_CENTER);
    const boneGeom = new THREE.CylinderGeometry(1, 1, 1, 16);
    const jointGeom = new THREE.SphereGeometry(1, 20, 14);
    const pickGeom = new THREE.SphereGeometry(PICK_RADIUS, 10, 8);
    const pickMat = new THREE.MeshBasicMaterial({ visible: false });
    for (let j = 0; j < H36M_JOINT_COUNT; j += 1) {
      const bone = new THREE.Mesh(boneGeom, new THREE.MeshStandardMaterial({ color: colorOf(j), roughness: 0.55, metalness: 0.05 }));
      bone.visible = H36M_PARENTS[j] >= 0 && BONE_RADIUS[j] > 0;
      this.figure.add(bone);
      this.boneMeshes.push(bone);

      const joint = new THREE.Mesh(jointGeom, new THREE.MeshStandardMaterial({ color: COLOR_JOINT, roughness: 0.4 }));
      joint.visible = !UNPICKABLE_JOINTS.has(j);
      this.figure.add(joint);
      this.jointMeshes.push(joint);

      const pick = new THREE.Mesh(pickGeom, pickMat);
      pick.userData.joint = j;
      this.figure.add(pick);
      this.pickMeshes.push(pick);
    }
    this.head = new THREE.Mesh(
      new THREE.SphereGeometry(HEAD_RADIUS, 28, 20),
      new THREE.MeshStandardMaterial({ color: COLOR_CENTER, roughness: 0.5 }),
    );
    this.figure.add(this.head);

    // 4. リサイズ追従と描画ループ
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(container);
    this.resize();
    const loop = () => {
      this.rafId = requestAnimationFrame(loop);
      if (!this.active) return;
      // 動画書き出し中（interactive=false）は慣性減衰で視点が動かないようカメラ更新を止める
      // update() は慣性で視点が動いた時に true を返す
      const moved = this.interactive ? this.controls.update() : false;
      if (!moved && !this.needsRender) return;
      this.needsRender = false;
      this.renderer.render(this.scene, this.camera);
      this.afterRender?.(el);
    };
    this.rafId = requestAnimationFrame(loop);

    this.detachPointer = this.attachPointerHandlers();
  }

  /** 描画キャンバス（書き出しで写し取る対象）。 */
  get canvas(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  /** 非表示のタブでは描画を止めて GPU を使わない。 */
  setActive(active: boolean): void {
    this.active = active;
    if (active) {
      this.resize();
      this.needsRender = true;
    }
  }

  /** 視点操作（回転・ズーム）と関節操作の可否。書き出し中やマークアップ描画中は視点を固定するため false にする。 */
  setInteractive(enabled: boolean): void {
    this.controls.enabled = enabled;
    this.interactive = enabled;
    // 書き出し終了後は書き出し用の描画（renderNow）から通常表示へ戻す
    if (enabled) this.needsRender = true;
  }

  /**
   * 現在のカメラ視点・姿勢で即座に 1 フレーム描画し、描画直後の WebGL キャンバスを返す。
   * WebGL の描画バッファは描画直後の同一タスク内で写し取る必要があるため、動画・画像書き出しで使う。
   */
  renderNow(): HTMLCanvasElement {
    this.resize();
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement;
  }

  /** 描画直後に呼ぶフックを登録する（null で解除）。 */
  setAfterRender(cb: ((canvas: HTMLCanvasElement) => void) | null): void {
    this.afterRender = cb;
  }

  /** 視点をプリセットへ切り替える（注視点はそのまま）。 */
  setView(preset: ViewPreset): void {
    const d = new THREE.Vector3(...VIEW_PRESETS[preset].dir).normalize().multiplyScalar(CAMERA_DISTANCE);
    this.camera.position.copy(this.controls.target).add(d);
    this.controls.update();
    this.needsRender = true;
  }

  /** 姿勢をメッシュへ反映する。pose が null なら人形を隠す。selected は強調表示する関節。 */
  setPose(pose: Vec3[] | null, selected: number | null = null): void {
    this.pose = pose;
    this.selected = selected;
    this.needsRender = true;
    this.figure.visible = Boolean(pose);
    if (!pose) return;
    const v = pose.map((p) => new THREE.Vector3(p[0], p[1], p[2]));

    for (let j = 0; j < H36M_JOINT_COUNT; j += 1) {
      this.jointMeshes[j].position.copy(v[j]);
      this.pickMeshes[j].position.copy(v[j]);
      const mat = this.jointMeshes[j].material as THREE.MeshStandardMaterial;
      mat.color.setHex(j === selected ? COLOR_SELECTED : COLOR_JOINT);
      mat.emissive.setHex(j === selected ? 0x664400 : 0x000000);
      this.jointMeshes[j].scale.setScalar(JOINT_RADIUS[j] * (j === selected ? 1.35 : 1));

      const parent = H36M_PARENTS[j];
      const bone = this.boneMeshes[j];
      if (parent < 0 || !bone.visible) continue;
      const dir = new THREE.Vector3().subVectors(v[j], v[parent]);
      const len = dir.length();
      bone.position.addVectors(v[j], v[parent]).multiplyScalar(0.5);
      bone.quaternion.setFromUnitVectors(UP, len > 1e-6 ? dir.divideScalar(len) : UP);
      bone.scale.set(BONE_RADIUS[j], len, BONE_RADIUS[j]);
    }

    // 頭は首から頭頂方向へ少し寄せた位置に置く（H36M の HEAD は頭頂付近の点のため）
    this.head.position.lerpVectors(v[H36M.NECK], v[H36M.HEAD], 0.55);

    // 床は低い方の足首のすぐ下へ置く（斜面の傾きは推定できないため水平の目安として表示する）
    const footY = Math.min(v[H36M.L_ANKLE].y, v[H36M.R_ANKLE].y) - 0.06;
    this.grid.position.set(0, footY, 0);
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.observer.disconnect();
    this.detachPointer();
    this.controls.dispose();
    this.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        (obj.material as THREE.Material).dispose();
      }
    });
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  private resize(): void {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w === 0 || h === 0) return;
    if (w === this.lastW && h === this.lastH) return;
    this.lastW = w;
    this.lastH = h;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.needsRender = true;
  }

  /** キャンバス上のクライアント座標を正規化デバイス座標（-1〜1）へ変換する。 */
  private toNdc(ev: PointerEvent): THREE.Vector2 {
    const rect = this.renderer.domElement.getBoundingClientRect();
    return new THREE.Vector2(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
  }

  /**
   * 関節の選択・ドラッグを登録し、解除関数を返す。
   * ドラッグ中は、関節を通りカメラに正対する平面上でポインタを追い、親関節からの向きとして使う。
   */
  private attachPointerHandlers(): () => void {
    const el = this.renderer.domElement;
    const raycaster = new THREE.Raycaster();
    const dragPlane = new THREE.Plane();
    const targets = this.pickMeshes.filter((m) => !UNPICKABLE_JOINTS.has(m.userData.joint as number));
    let dragJoint: number | null = null;
    let dragPointerId: number | null = null;

    const onPointerDown = (ev: PointerEvent) => {
      if (!this.options.editable || !this.interactive || !this.pose || !this.figure.visible) return;
      raycaster.setFromCamera(this.toNdc(ev), this.camera);
      const hits = raycaster.intersectObjects(targets, false);
      if (hits.length === 0) return;
      // 複数の判定球が重なる場合は、カメラに近い順で最初の「動かせる関節」を優先する
      const hit = hits.find((h) => !FIXED_JOINTS.has(h.object.userData.joint as number)) ?? hits[0];
      const joint = hit.object.userData.joint as number;
      this.options.onSelect?.(joint);
      if (FIXED_JOINTS.has(joint)) return;
      dragJoint = joint;
      dragPointerId = ev.pointerId;
      this.controls.enabled = false;
      const normal = new THREE.Vector3();
      this.camera.getWorldDirection(normal);
      const p = this.pose[joint];
      dragPlane.setFromNormalAndCoplanarPoint(normal, new THREE.Vector3(p[0], p[1], p[2]));
      el.setPointerCapture(ev.pointerId);
      ev.stopPropagation();
    };

    const onPointerMove = (ev: PointerEvent) => {
      if (dragJoint === null || ev.pointerId !== dragPointerId || !this.pose) return;
      raycaster.setFromCamera(this.toNdc(ev), this.camera);
      const hitPoint = new THREE.Vector3();
      if (!raycaster.ray.intersectPlane(dragPlane, hitPoint)) return;
      const pivot = this.pose[H36M_PARENTS[dragJoint]];
      const next = rotateSubtree(this.pose, dragJoint, [hitPoint.x - pivot[0], hitPoint.y - pivot[1], hitPoint.z - pivot[2]]);
      // 呼び出し側の再描画を待たずに次の移動量・メッシュ表示を更新する
      this.setPose(next, this.selected);
      this.options.onDrag?.(next);
    };

    const endDrag = (ev: PointerEvent) => {
      if (ev.pointerId !== dragPointerId) return;
      dragJoint = null;
      dragPointerId = null;
      this.controls.enabled = this.interactive;
      if (el.hasPointerCapture(ev.pointerId)) el.releasePointerCapture(ev.pointerId);
    };

    // OrbitControls より先に判定するため capture 段階で登録する
    el.addEventListener('pointerdown', onPointerDown, { capture: true });
    el.addEventListener('pointermove', onPointerMove);
    el.addEventListener('pointerup', endDrag);
    el.addEventListener('pointercancel', endDrag);
    return () => {
      el.removeEventListener('pointerdown', onPointerDown, { capture: true });
      el.removeEventListener('pointermove', onPointerMove);
      el.removeEventListener('pointerup', endDrag);
      el.removeEventListener('pointercancel', endDrag);
    };
  }
}
