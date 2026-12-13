export function calcSomething(a: number, b: number): number {
  return a + b;
}

export type Mode = 'fast' | 'safe';

export const RATIO = 2;

export enum Level {
  Low = 1,
  High = 2,
}

export namespace Sub {
  export const inner = 1;
}

export function genericPick<T extends { id: number }>(items: T[]): T | undefined {
  return items.length ? items[0] : undefined;
}

export interface Deep1 { next: Deep2; }
export interface Deep2 { next: Deep3; }
export interface Deep3 { next: Deep4; }
export interface Deep4 { next: Deep5; }
export interface Deep5 { next: Deep6; }
export interface Deep6 { next: Deep7; }
export interface Deep7 { leaf: number; }

export function takeDeep(d: Deep1): string {
  return d ? 'ok' : 'no';
}
