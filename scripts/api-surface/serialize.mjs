/**
 * serialize.mjs —— 导出符号类型的 Merkle 式结构摘要器（修复环第 2 轮重写）。
 *
 * 设计（对应复审要求）：
 * - 每个类型节点只产出 16 位十六进制摘要，按「类型对象身份」记忆（Map<object,string>）；
 *   父节点文本只嵌子节点摘要、不嵌子树全文 —— 常驻内存与类型数线性相关，不再爆堆。
 * - memo 在每个导出的 symbolText 入口重置：每个导出的指纹只依赖 (入口模块, 该导出)，
 *   新增/删除导出不会扰动其它导出的指纹；顶层文本算完即弃、不保留。
 * - 环处理用「祖先集合」：递归路径上出现过的类型记 `cyc`，替代旧深度预算
 *   （深度预算会把第 7 层成员改型折叠成省略号导致漏检）。
 * - .d.ts / 仓库外声明的外部类型不展开成员（记 `ext:名字` + 实参摘要）：
 *   lib 与依赖在两次运行之间不变，展开无检测增益、只有耗时与内存代价。
 * - 类型参数带约束/缺省的摘要；成员文本带 readonly/abstract/static/可见性修饰符。
 */
import crypto from 'node:crypto';
import path from 'node:path';
import ts from 'typescript';

export function createSerializer(checker, rootDir) {
  let memo = new Map();

  function hashText(text) {
    return crypto.createHash('sha256').update(text, 'utf8').digest('hex').slice(0, 16);
  }

  function isRestParam(paramSymbol) {
    const decls = paramSymbol.getDeclarations();
    const d = decls && decls.length ? decls[0] : undefined;
    return !!(d && ts.isParameter(d) && d.dotDotDotToken);
  }

  function isExternalDecl(decl) {
    if (!decl) return true;
    const f = decl.getSourceFile().fileName;
    if (f.endsWith('.d.ts')) return true;
    const rel = path.relative(rootDir, f);
    const inRepo = rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel);
    return !inRepo;
  }

  function isExternalType(type) {
    const sym = type.symbol;
    if (!sym) return false;
    const decls = sym.getDeclarations();
    if (!decls || !decls.length) return false;
    return isExternalDecl(decls[0]);
  }

  function typeDigest(type, ancestors) {
    if (!type) return 'null';
    const hit = memo.get(type);
    if (hit !== undefined) return hit;
    if (ancestors.has(type)) return 'cyc';
    ancestors.add(type);
    let digest;
    try {
      digest = hashText(computeTypeText(type, ancestors));
    } finally {
      ancestors.delete(type);
    }
    memo.set(type, digest);
    return digest;
  }

  function computeTypeText(type, ancestors) {
    const f = type.flags;
    if (f & ts.TypeFlags.Any) return 'any';
    if (f & ts.TypeFlags.Unknown) return 'unknown';
    if (f & ts.TypeFlags.String) return 'string';
    if (f & ts.TypeFlags.Number) return 'number';
    if (f & ts.TypeFlags.Boolean) return 'boolean';
    if (f & ts.TypeFlags.BigInt) return 'bigint';
    if (f & ts.TypeFlags.ESSymbolLike) return 'symbol';
    if (f & ts.TypeFlags.Void) return 'void';
    if (f & ts.TypeFlags.Undefined) return 'undefined';
    if (f & ts.TypeFlags.Null) return 'null';
    if (f & ts.TypeFlags.Never) return 'never';
    if (f & ts.TypeFlags.TypeParameter) return typeParamText(type, ancestors);
    if (f & ts.TypeFlags.StringOrNumberLiteralOrUnique) {
      return `lit:${checker.typeToString(type, undefined, ts.TypeFormatFlags.NoTruncation)}`;
    }
    if (f & ts.TypeFlags.Union) {
      const parts = type.types.map((t) => typeDigest(t, ancestors)).sort();
      return `u(${parts.join('|')})`;
    }
    if (f & ts.TypeFlags.Intersection) {
      const parts = type.types.map((t) => typeDigest(t, ancestors)).sort();
      return `i(${parts.join('&')})`;
    }
    if (f & ts.TypeFlags.EnumLike) {
      return `enum-lit:${checker.typeToString(type, undefined, ts.TypeFormatFlags.NoTruncation)}`;
    }
    return objectText(type, ancestors);
  }

  function objectText(type, ancestors) {
    const parts = [];
    const external = isExternalType(type);
    if (type.aliasSymbol) {
      parts.push(`alias:${type.aliasSymbol.getName()}`);
      const aliasArgs = type.aliasTypeArguments ?? [];
      for (const a of aliasArgs) parts.push(`arg:${typeDigest(a, ancestors)}`);
    } else if (type.symbol) {
      const nm = type.symbol.getName();
      parts.push(external ? `ext:${nm}` : `name:${nm}`);
      const args = type.typeArguments ?? [];
      for (const a of args) parts.push(`arg:${typeDigest(a, ancestors)}`);
    }
    if (!external) {
      const members = checker.getPropertiesOfType(type)
        .filter((p) => p.getName() !== 'prototype')
        .map((p) => memberText(p, ancestors))
        .sort();
      if (members.length) parts.push(`m{${members.join('; ')}}`);
      const call = checker.getSignaturesOfType(type, ts.SignatureKind.Call).map((s) => sigText(s, ancestors));
      const ctor = checker.getSignaturesOfType(type, ts.SignatureKind.Construct).map((s) => sigText(s, ancestors));
      const idx = checker.getSignaturesOfType(type, ts.SignatureKind.Index).map((s) => sigText(s, ancestors));
      if (call.length) parts.push(`call{${call.join(' | ')}}`);
      if (ctor.length) parts.push(`ctor{${ctor.join(' | ')}}`);
      if (idx.length) parts.push(`idx{${idx.join(' | ')}}`);
    }
    if (!parts.length) {
      return `opaque<${checker.typeToString(type, undefined, ts.TypeFormatFlags.NoTruncation)}>`;
    }
    return `obj(${parts.join(' ')})`;
  }

  function memberText(prop, ancestors) {
    const mods = modifierPrefix(prop);
    const opt = prop.flags & ts.SymbolFlags.Optional ? '?' : '';
    return mods + prop.getName() + opt + ':' + typeDigest(checker.getTypeOfSymbol(prop), ancestors);
  }

  function sigText(sig, ancestors) {
    const tps = (sig.getTypeParameters ? sig.getTypeParameters() : []) ?? [];
    const tpText = tps.length ? `<${tps.map((p) => typeParamText(p, ancestors)).join(',')}>` : '';
    const params = (sig.getParameters() ?? [])
      .map((p) => {
        const rest = isRestParam(p) ? '...' : '';
        const opt = p.flags & ts.SymbolFlags.Optional ? '?' : '';
        return `${rest}${p.getName()}${opt}:${typeDigest(checker.getTypeOfSymbol(p), ancestors)}`;
      })
      .join(', ');
    const ret = typeDigest(checker.getReturnTypeOfSignature(sig), ancestors);
    return `(${tpText}${params})=>${ret}`;
  }

  function typeParamText(tp, ancestors) {
    const name = tp.symbol ? tp.symbol.getName() : '?';
    let constraint = '';
    let def = '';
    const decls = tp.symbol && tp.symbol.getDeclarations ? tp.symbol.getDeclarations() : [];
    const decl = decls && decls.length ? decls[0] : undefined;
    if (decl && ts.isTypeParameterDeclaration(decl)) {
      if (decl.constraint) constraint = typeDigest(checker.getTypeAtLocation(decl.constraint), ancestors);
      if (decl.default) def = typeDigest(checker.getTypeAtLocation(decl.default), ancestors);
    }
    let text = 'tp:' + name;
    if (constraint) text = text + ':c' + constraint;
    if (def) text = text + ':d' + def;
    return text;
  }

  function modifierPrefix(symbol) {
    const decls = symbol.getDeclarations ? symbol.getDeclarations() : [];
    const decl = decls && decls.length ? decls[0] : undefined;
    if (!decl) return '';
    const canMods = typeof ts.canHaveModifiers === 'function' ? ts.canHaveModifiers(decl) : true;
    if (!canMods) return '';
    const mf = ts.getCombinedModifierFlags(decl);
    let s = '';
    if (mf & ts.ModifierFlags.Readonly) s += 'ro.';
    if (mf & ts.ModifierFlags.Abstract) s += 'abs.';
    if (mf & ts.ModifierFlags.Static) s += 'st.';
    if (mf & ts.ModifierFlags.Private) s += 'priv.';
    else if (mf & ts.ModifierFlags.Protected) s += 'prot.';
    return s;
  }

  function enumText(symbol) {
    const decls = symbol.getDeclarations ? symbol.getDeclarations() : [];
    const decl = decls && decls.length ? decls[0] : undefined;
    const members = [];
    if (decl && ts.isEnumDeclaration(decl)) {
      for (const m of decl.members) {
        const v = checker.getConstantValue(m);
        const val = typeof v === 'string' ? JSON.stringify(v) : typeof v === 'number' ? String(v) : 'computed';
        members.push(m.name.getText() + '=' + val);
      }
    } else {
      members.push('no-enum-decl');
    }
    members.sort();
    return 'enum { ' + members.join('; ') + ' }';
  }

  function namespaceText(symbol, ancestors) {
    const nsType = checker.getTypeOfSymbol(symbol);
    const members = checker.getPropertiesOfType(nsType)
      .filter((p) => p.getName() !== 'prototype')
      .map((p) => {
        const k = symbolKind(p);
        return p.getName() + ':' + k + '=' + memberSymbolDigest(p, k, ancestors);
      })
      .sort();
    return 'ns{' + members.join('; ') + '}';
  }

  function memberSymbolDigest(symbol, kind, ancestors) {
    if (kind === 'class') {
      const inst = typeDigest(checker.getDeclaredTypeOfSymbol(symbol), ancestors);
      const stat = typeDigest(checker.getTypeOfSymbol(symbol), ancestors);
      return 'class i:' + inst + ' s:' + stat;
    }
    if (kind === 'enum') {
      // 枚举成员名与常量值必须从 AST 读：getPropertiesOfType/typeToString 都拿不到值与成员增删
      return 'e:' + hashText(enumText(symbol));
    }
    if (kind === 'interface' || kind === 'type' || kind === 'type-parameter') {
      return 't:' + typeDigest(checker.getDeclaredTypeOfSymbol(symbol), ancestors);
    }
    return 'v:' + typeDigest(checker.getTypeOfSymbol(symbol), ancestors);
  }

  function symbolText(symbol, kind) {
    memo = new Map();
    const ancestors = new Set();
    if (kind === 'namespace') return namespaceText(symbol, ancestors);
    return memberSymbolDigest(symbol, kind, ancestors);
  }

  return { symbolText };
}

export function symbolKind(symbol) {
  const f = symbol.flags;
  if (f & ts.SymbolFlags.Class) return 'class';
  if (f & ts.SymbolFlags.Interface) return 'interface';
  if (f & ts.SymbolFlags.TypeAlias) return 'type';
  if (f & ts.SymbolFlags.Enum) return 'enum';
  if (f & (ts.SymbolFlags.Function | ts.SymbolFlags.Method)) return 'function';
  if (f & (ts.SymbolFlags.NamespaceModule | ts.SymbolFlags.Module)) return 'namespace';
  if (f & (ts.SymbolFlags.BlockScopedVariable | ts.SymbolFlags.Variable)) return variableKind(symbol);
  if (f & ts.SymbolFlags.Property) return 'property';
  if (f & ts.SymbolFlags.TypeParameter) return 'type-parameter';
  return 'other';
}

export function variableKind(symbol) {
  for (const d of symbol.getDeclarations ? symbol.getDeclarations() : []) {
    if (ts.isVariableDeclaration(d) && ts.isVariableDeclarationList(d.parent)) {
      const flags = d.parent.flags;
      if (flags & ts.NodeFlags.Const) return 'const';
      if (flags & ts.NodeFlags.Let) return 'let';
      return 'var';
    }
  }
  return 'variable';
}
