export interface Shape {
  kind: 'circle' | 'square';
  size: number;
}

export class Box {
  value: number = 1;
  static tag = 'box';
  make(): string {
    return `box ${this.value}`;
  }
}

export function greet(name: string): string {
  return `hello ${name}`;
}
