import { describe, expect, it } from 'vitest';
import {
  detectWebGPUSupport,
  WebGPUInitError,
  type WebGPUInitErrorCode,
  type WebGPUSupportInfo,
} from '../../src/renderer/webgpuSupport';

/**
 * webgpuSupport.spec.ts — 纯逻辑能力检测与类型化初始化错误（设计文档 §2.1 / §6 T1）。
 *
 * 大白话：不碰真实浏览器，只喂各种形状的「假 navigator」，检查：
 *  - 有 gpu 才算支持（哪怕是 `null` / `0` 这类假值也不算——反例：假值被 `!!` 误判成支持）；
 *  - 没有 gpu 且页面不是安全上下文时，要说清是 HTTPS/localhost 问题而不是笼统的「浏览器不支持」；
 *  - 有 gpu 时安全上下文标志不影响判定（有 gpu 优先）；
 *  - WebGPUInitError 带稳定 code 与原始 cause（不吞错）。
 */

describe('detectWebGPUSupport（同步能力检测）', () => {
  it('无 navigator：undefined / null / {} 都判 no-navigator-gpu（node / SSR 安全，不抛）', () => {
    const expected: WebGPUSupportInfo = { supported: false, reason: 'no-navigator-gpu' };
    expect(detectWebGPUSupport()).toEqual(expected);
    expect(detectWebGPUSupport(null)).toEqual(expected);
    expect(detectWebGPUSupport({})).toEqual(expected);
  });

  it('反例：gpu 为假值（null / 0 / 空串）不算支持', () => {
    for (const gpu of [null, undefined, 0, '', false]) {
      expect(detectWebGPUSupport({ gpu })).toEqual({ supported: false, reason: 'no-navigator-gpu' });
    }
  });

  it('有 gpu（任意真值）→ supported', () => {
    expect(detectWebGPUSupport({ gpu: {} })).toEqual({ supported: true, reason: 'supported' });
    expect(detectWebGPUSupport({ gpu: { requestAdapter() {} } })).toEqual({ supported: true, reason: 'supported' });
  });

  it('有 gpu 优先于 isSecureContext=false（浏览器在非安全上下文通常不暴露 gpu）', () => {
    expect(detectWebGPUSupport({ gpu: {}, isSecureContext: false })).toEqual({ supported: true, reason: 'supported' });
  });

  it('无 gpu 且 isSecureContext===false → insecure-context（提示 HTTPS/localhost）', () => {
    expect(detectWebGPUSupport({ isSecureContext: false })).toEqual({ supported: false, reason: 'insecure-context' });
    expect(detectWebGPUSupport({ gpu: null, isSecureContext: false })).toEqual({ supported: false, reason: 'insecure-context' });
  });

  it('无 gpu 且 isSecureContext 为 true 或缺省 → no-navigator-gpu（不误报安全上下文）', () => {
    expect(detectWebGPUSupport({ isSecureContext: true })).toEqual({ supported: false, reason: 'no-navigator-gpu' });
    expect(detectWebGPUSupport({ isSecureContext: undefined })).toEqual({ supported: false, reason: 'no-navigator-gpu' });
  });
});

describe('WebGPUInitError（带 code 的类型化错误）', () => {
  it('name=WebGPUInitError、保留 code 与 message、是 Error 实例', () => {
    const err = new WebGPUInitError('no-adapter', 'Failed to obtain WebGPU adapter.');
    expect(err).toBeInstanceOf(Error);
    expect(err).toBeInstanceOf(WebGPUInitError);
    expect(err.name).toBe('WebGPUInitError');
    expect(err.code).toBe('no-adapter');
    expect(err.message).toBe('Failed to obtain WebGPU adapter.');
    expect(err.cause).toBeUndefined();
  });

  it('cause 原样保留（init-failed 不吞原始异常）', () => {
    const boom = new Error('boom');
    const err = new WebGPUInitError('init-failed', 'Failed to obtain WebGPU adapter.', boom);
    expect(err.code).toBe('init-failed');
    expect(err.cause).toBe(boom);
    expect((err.cause as Error).message).toBe('boom');
  });

  it('五种 code 都是可赋值的字面量（类型面回归）', () => {
    const codes: WebGPUInitErrorCode[] = [
      'no-navigator-gpu', 'insecure-context', 'no-adapter', 'no-canvas-context', 'init-failed',
    ];
    for (const code of codes) {
      expect(new WebGPUInitError(code, 'm').code).toBe(code);
    }
  });
});
