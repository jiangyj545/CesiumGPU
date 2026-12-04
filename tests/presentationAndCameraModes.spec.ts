import { describe, it, expect } from 'vitest';
import {
  FirstPersonController,
  FpvDroneController,
  computeIsometricPose,
  computeDoubleClickFlyTarget,
  ISOMETRIC_PITCH_DEG,
} from '../src/scene/CameraModes';
import {
  PresentationEngine,
  PRESENTATION_SCHEMA_VERSION,
  migratePresentationProject,
} from '../src/scene/PresentationEngine';
import {
  LayerTreeWidget,
  ViewCubeWidget,
  ContextMenuWidget,
  TimelineWidget,
  GeoPopupWidget,
  RegionCaptureWidget,
  VIEW_CUBE_PRESETS,
} from '../src/ui/Widgets';

describe('CameraModes, PresentationEngine & Widgets', () => {
  it('FirstPersonController 朝正北前进增加纬度、朝正东前进增加经度并贴地保持眼高', () => {
    const fp = new FirstPersonController({
      lon: 114.3,
      lat: 30.5,
      headingDeg: 0,
      eyeHeightM: 1.8,
      moveSpeedMs: 100,
      clampToGround: true,
    });
    const poseN = fp.step(1.0, { forward: true }, () => 50);
    expect(poseN.lat).toBeGreaterThan(30.5);
    expect(poseN.lon).toBeCloseTo(114.3, 8);
    expect(poseN.height).toBeCloseTo(51.8, 6);

    // 转向正东 90° 再前进 1 秒
    const poseE = fp.step(1.0, { forward: true, yawDeltaDeg: 90 }, () => 80);
    expect(poseE.lon).toBeGreaterThan(114.3);
    expect(poseE.height).toBeCloseTo(81.8, 6);
  });

  it('FpvDroneController 悬停平衡重力、前倾加速向前推进', () => {
    const drone = new FpvDroneController({ lon: 114.3, lat: 30.5, height: 100, headingDeg: 0 });
    // throttle = 0.5 严格平衡重力，高度不变
    const hover = drone.step(0.05, { throttle: 0.5 });
    expect(hover.height).toBeCloseTo(100, 4);

    // 前倾 + 增加油门 → 沿正北加速前进
    for (let i = 0; i < 40; i++) {
      drone.step(0.05, { throttle: 0.65, pitchInput: 0.8 });
    }
    expect(drone.vn).toBeGreaterThan(2);
    expect(drone.lat).toBeGreaterThan(30.5);
  });

  it('computeIsometricPose 俯仰角严格等于 -atan(1/sqrt(2)) 且双击飞达收缩高度', () => {
    const iso = computeIsometricPose({ lon: 114.3, lat: 30.5, height: 20 }, 1000, 45);
    expect(iso.pitchDeg).toBeCloseTo(ISOMETRIC_PITCH_DEG, 6);
    expect(iso.pitchDeg).toBeCloseTo(-35.2643897, 5);
    expect(iso.height).toBeGreaterThan(500);

    const fly = computeDoubleClickFlyTarget({ lon: 114.3, lat: 30.5, height: 10 }, 2000, 0.45);
    expect(fly.height).toBeCloseTo(900, 3);
  });

  it('PresentationEngine 步骤插值、Action 一次性触发、v1→v2 迁移与 JSON 无损往返', () => {
    const engine = new PresentationEngine('武汉演示路线');
    engine.addStep({
      id: 's1',
      title: '起点总览',
      durationSec: 4,
      camera: { lon: 114.0, lat: 30.0, height: 1000, headingDeg: 0, pitchDeg: -45, rollDeg: 0 },
      caption: '欢迎来到起点',
      actions: [{ id: 'a1', type: 'showCaption', atSec: 1.0, payload: { text: '已进入步骤1' } }],
    });
    engine.addStep({
      id: 's2',
      title: '终点特写',
      durationSec: 6,
      camera: { lon: 115.0, lat: 31.0, height: 200, headingDeg: 90, pitchDeg: -30, rollDeg: 0 },
      caption: '抵达终点',
    });

    expect(engine.totalDurationSec).toBe(10);
    engine.play();

    // t = 2.0s 恰好在步骤 1 中点：相机插值在 (114,30) 与 (115,31) 之间，且 a1 触发一次
    const r1 = engine.tick(2.0);
    expect(r1.activeStepIndex).toBe(0);
    expect(r1.evaluatedCamera!.lon).toBeCloseTo(114.5, 4);
    expect(r1.triggeredActions.length).toBe(1);

    // 再推进 0.5s，同一个 action 不重复触发
    const r2 = engine.tick(0.5);
    expect(r2.triggeredActions.length).toBe(0);

    // JSON 导出再导入无损一致
    const json = engine.exportProjectJson();
    const engine2 = new PresentationEngine();
    const imported = engine2.importProjectJson(json);
    expect(imported.version).toBe(PRESENTATION_SCHEMA_VERSION);
    expect(imported.steps.length).toBe(2);
    expect(engine2.totalDurationSec).toBe(10);

    // v1 历史格式自动迁移
    const v1 = migratePresentationProject({
      version: 1,
      title: '旧版工程',
      waypoints: [{ lon: 121.5, lat: 31.2, height: 500, duration: 3 }],
    });
    expect(v1.version).toBe(2);
    expect(v1.steps[0].camera.lon).toBe(121.5);
    expect(v1.steps[0].durationSec).toBe(3);
  });

  it('Widgets 套件在 Node 无 DOM 环境下安全构造且矩形规范化正确', () => {
    const tree = new LayerTreeWidget([{ id: 'l1', label: '底图', visible: true }]);
    expect(tree.nodes.length).toBe(1);
    expect(VIEW_CUBE_PRESETS.length).toBe(6);
    expect(() => new ViewCubeWidget()).not.toThrow();
    expect(() => new ContextMenuWidget([{ id: 'm1', label: '定位', onSelect: () => {} }])).not.toThrow();
    expect(() => new TimelineWidget()).not.toThrow();
    expect(() => new GeoPopupWidget()).not.toThrow();

    const norm = RegionCaptureWidget.normalizeRect(300, 200, 100, 50);
    expect(norm).toEqual({ x: 100, y: 50, width: 200, height: 150 });
  });
});
