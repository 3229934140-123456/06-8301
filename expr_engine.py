"""
表达式树编译与求值优化引擎

核心流程: 表达式字符串 → 解析 → AST → 常量折叠 → CSE消除 → 线性指令编译 → 栈式VM求值
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple
import math


# ============================================================
# 第一部分：表达式树节点定义
# ============================================================

class Op(Enum):
    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "/"
    POW = "^"
    NEG = "neg"


@dataclass(frozen=True)
class ExprNode:
    pass


@dataclass(frozen=True)
class ConstNode(ExprNode):
    value: float


@dataclass(frozen=True)
class VarNode(ExprNode):
    name: str


@dataclass(frozen=True)
class BinOpNode(ExprNode):
    op: Op
    left: ExprNode
    right: ExprNode


@dataclass(frozen=True)
class UnaryOpNode(ExprNode):
    op: Op
    operand: ExprNode


# ============================================================
# 第二部分：递归下降解析器
# ============================================================

class Parser:
    """
    递归下降解析器，支持 +, -, *, /, ^, 括号, 变量, 常量
    文法:
        expr   -> term (('+' | '-') term)*
        term   -> power (('*' | '/') power)*
        power  -> unary ('^' power)?        # 右结合
        unary  -> '-' unary | primary
        primary -> NUMBER | IDENT | '(' expr ')'
    """

    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def _skip_spaces(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _peek(self) -> Optional[str]:
        self._skip_spaces()
        if self.pos < len(self.text):
            return self.text[self.pos]
        return None

    def _match(self, ch: str) -> bool:
        self._skip_spaces()
        if self.pos < len(self.text) and self.text[self.pos] == ch:
            self.pos += 1
            return True
        return False

    def _parse_number(self) -> Optional[float]:
        self._skip_spaces()
        start = self.pos
        while self.pos < len(self.text) and (self.text[self.pos].isdigit() or self.text[self.pos] == '.'):
            self.pos += 1
        if self.pos > start:
            return float(self.text[start:self.pos])
        return None

    def _parse_ident(self) -> Optional[str]:
        self._skip_spaces()
        start = self.pos
        while self.pos < len(self.text) and (self.text[self.pos].isalnum() or self.text[self.pos] == '_'):
            self.pos += 1
        if self.pos > start:
            return self.text[start:self.pos]
        return None

    def parse(self) -> ExprNode:
        node = self._expr()
        self._skip_spaces()
        if self.pos < len(self.text):
            raise SyntaxError(f"Unexpected character at position {self.pos}: '{self.text[self.pos]}'")
        return node

    def _expr(self) -> ExprNode:
        node = self._term()
        while True:
            if self._match('+'):
                node = BinOpNode(Op.ADD, node, self._term())
            elif self._match('-'):
                node = BinOpNode(Op.SUB, node, self._term())
            else:
                break
        return node

    def _term(self) -> ExprNode:
        node = self._power()
        while True:
            if self._match('*'):
                node = BinOpNode(Op.MUL, node, self._power())
            elif self._match('/'):
                node = BinOpNode(Op.DIV, node, self._power())
            else:
                break
        return node

    def _power(self) -> ExprNode:
        base = self._unary()
        if self._match('^'):
            exp = self._power()
            return BinOpNode(Op.POW, base, exp)
        return base

    def _unary(self) -> ExprNode:
        if self._match('-'):
            return UnaryOpNode(Op.NEG, self._unary())
        return self._primary()

    def _primary(self) -> ExprNode:
        if self._match('('):
            node = self._expr()
            if not self._match(')'):
                raise SyntaxError("Missing closing ')'")
            return node

        val = self._parse_number()
        if val is not None:
            return ConstNode(val)

        ident = self._parse_ident()
        if ident is not None:
            return VarNode(ident)

        raise SyntaxError(f"Unexpected token at position {self.pos}")


def parse_expr(text: str) -> ExprNode:
    return Parser(text).parse()


# ============================================================
# 第三部分：树的美化打印
# ============================================================

def tree_to_str(node: ExprNode, indent: int = 0, prefix: str = "") -> str:
    pad = "  " * indent
    if isinstance(node, ConstNode):
        return f"{pad}{prefix}{node.value}"
    if isinstance(node, VarNode):
        return f"{pad}{prefix}{node.name}"
    if isinstance(node, UnaryOpNode):
        header = f"{pad}{prefix}{node.op.value}"
        return header + "\n" + tree_to_str(node.operand, indent + 1, "")
    if isinstance(node, BinOpNode):
        header = f"{pad}{prefix}{node.op.value}"
        left = tree_to_str(node.left, indent + 1, "L: ")
        right = tree_to_str(node.right, indent + 1, "R: ")
        return header + "\n" + left + "\n" + right
    return f"{pad}{prefix}?"


# ============================================================
# 第四部分：常量折叠
# ============================================================

def _eval_op(op: Op, a: float, b: float) -> float:
    if op == Op.ADD:
        return a + b
    if op == Op.SUB:
        return a - b
    if op == Op.MUL:
        return a * b
    if op == Op.DIV:
        return a / b
    if op == Op.POW:
        return a ** b
    raise ValueError(f"Unknown binary op: {op}")


def constant_fold(node: ExprNode) -> ExprNode:
    """
    常量折叠：递归遍历AST，若某子树的全部叶节点都是常量，
    则在编译期直接算出结果，用 ConstNode 替代整棵子树。

    例：(3 + 5) * x  →  8 * x    （3+5 全是常量，预计算为8）
    例：2 * 3 + x     →  6 + x    （2*3 全是常量，预计算为6）
    例：(1 + 2) * (3 + 4) → 21    （整棵树都是常量，折叠为单值）
    """
    if isinstance(node, ConstNode):
        return node
    if isinstance(node, VarNode):
        return node

    if isinstance(node, UnaryOpNode):
        operand = constant_fold(node.operand)
        if isinstance(operand, ConstNode):
            if node.op == Op.NEG:
                return ConstNode(-operand.value)
        return UnaryOpNode(node.op, operand)

    if isinstance(node, BinOpNode):
        left = constant_fold(node.left)
        right = constant_fold(node.right)
        if isinstance(left, ConstNode) and isinstance(right, ConstNode):
            result = _eval_op(node.op, left.value, right.value)
            return ConstNode(result)
        if isinstance(left, ConstNode) and node.op == Op.ADD and left.value == 0:
            return right
        if isinstance(right, ConstNode) and node.op == Op.ADD and right.value == 0:
            return left
        if isinstance(left, ConstNode) and node.op == Op.MUL and left.value == 1:
            return right
        if isinstance(right, ConstNode) and node.op == Op.MUL and right.value == 1:
            return left
        if isinstance(left, ConstNode) and node.op == Op.MUL and left.value == 0:
            return ConstNode(0.0)
        if isinstance(right, ConstNode) and node.op == Op.MUL and right.value == 0:
            return ConstNode(0.0)
        return BinOpNode(node.op, left, right)

    return node


# ============================================================
# 第五部分：公共子表达式消除 (Common Subexpression Elimination)
# ============================================================

def _node_signature(node: ExprNode) -> str:
    """为子树生成规范化签名，用于识别结构相同的子树。"""
    if isinstance(node, ConstNode):
        return f"C({node.value})"
    if isinstance(node, VarNode):
        return f"V({node.name})"
    if isinstance(node, UnaryOpNode):
        return f"U({node.op.value},{_node_signature(node.operand)})"
    if isinstance(node, BinOpNode):
        if node.op in (Op.ADD, Op.MUL):
            s1 = _node_signature(node.left)
            s2 = _node_signature(node.right)
            pair = tuple(sorted([s1, s2]))
            return f"B({node.op.value},{pair[0]},{pair[1]})"
        return f"B({node.op.value},{_node_signature(node.left)},{_node_signature(node.right)})"
    return "?"


def cse(node: ExprNode) -> Tuple[ExprNode, Dict[str, ExprNode]]:
    """
    公共子表达式消除：识别结构相同的子树，只计算一次，后续引用复用结果。

    返回: (优化后的树, 公共子表达式映射)
      - 公共子表达式映射: {临时变量名 -> 子树根节点}

    原理：
      1. 对所有子树计算签名(signature)
      2. 若同一签名出现 >=2 次，则该子树是"公共子表达式"
      3. 第一次出现时保留计算，后续出现替换为引用同一临时变量
      4. 编译时，公共子表达式只生成一次计算指令，后续用 LOAD_CSE 指令读取缓存

    例: (a+b)*c + (a+b)*d
      - "a+b" 出现两次 → 第一次计算存入 t0，第二次直接用 t0
      - 优化后: t0 = a+b;  (t0*c + t0*d)
    """
    sig_count: Dict[str, int] = {}

    def _count(n: ExprNode):
        if isinstance(n, (ConstNode, VarNode)):
            return
        sig = _node_signature(n)
        sig_count[sig] = sig_count.get(sig, 0) + 1
        if isinstance(n, UnaryOpNode):
            _count(n.operand)
        elif isinstance(n, BinOpNode):
            _count(n.left)
            _count(n.right)

    _count(node)

    cse_map: Dict[str, ExprNode] = {}
    cse_counter = [0]

    def _eliminate(n: ExprNode) -> ExprNode:
        if isinstance(n, (ConstNode, VarNode)):
            return n

        if isinstance(n, UnaryOpNode):
            operand = _eliminate(n.operand)
            new_node = UnaryOpNode(n.op, operand)
            sig = _node_signature(new_node)
            if sig_count.get(sig, 0) >= 2:
                if sig not in cse_map:
                    cse_map[sig] = new_node
                    return VarNode(f"__cse_{cse_counter[0]}")
                else:
                    cse_counter[0] += 1
                    return VarNode(f"__cse_{cse_counter[0] - 1}")
            return new_node

        if isinstance(n, BinOpNode):
            left = _eliminate(n.left)
            right = _eliminate(n.right)
            new_node = BinOpNode(n.op, left, right)
            sig = _node_signature(new_node)
            if sig_count.get(sig, 0) >= 2:
                if sig not in cse_map:
                    cse_map[sig] = new_node
                    return VarNode(f"__cse_{cse_counter[0]}")
                else:
                    cse_counter[0] += 1
                    return VarNode(f"__cse_{cse_counter[0] - 1}")
            return new_node

        return n

    optimized = _eliminate(node)

    cse_defs: Dict[str, ExprNode] = {}
    for sig, subtree in cse_map.items():
        idx = list(cse_map.keys()).index(sig)
        cse_defs[f"__cse_{idx}"] = subtree

    return optimized, cse_defs


# ============================================================
# 第六部分：线性指令集定义与编译器
# ============================================================

class InstrType(Enum):
    PUSH_CONST = auto()
    LOAD_VAR = auto()
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    POW = auto()
    NEG = auto()
    STORE_CSE = auto()
    LOAD_CSE = auto()


@dataclass
class Instruction:
    op: InstrType
    arg: Optional[float | str | int] = None

    def __repr__(self):
        if self.arg is not None:
            return f"{self.op.name} {self.arg}"
        return self.op.name


def _binop_to_instr(op: Op) -> InstrType:
    mapping = {
        Op.ADD: InstrType.ADD,
        Op.SUB: InstrType.SUB,
        Op.MUL: InstrType.MUL,
        Op.DIV: InstrType.DIV,
        Op.POW: InstrType.POW,
    }
    return mapping[op]


def _compile_node(node: ExprNode, var_index: Dict[str, int], cse_slot_map: Dict[str, int], cse_counter: List[int], instructions: List[Instruction]):
    """
    后序遍历表达式树，生成栈式指令序列。

    栈式指令的求值规则:
      - PUSH_CONST v: 将常量 v 压栈
      - LOAD_VAR idx: 从变量输入槽位 idx 读值压栈
      - ADD/SUB/MUL/DIV/POW: 弹出栈顶两个值，运算后压回结果
      - NEG: 弹出栈顶，取负后压回
      - STORE_CSE slot: 弹出栈顶，同时存入 CSE 缓存槽 slot
      - LOAD_CSE slot: 从 CSE 缓存槽 slot 读取值压栈

    编译生成的指令序列是线性的，求值时只需顺序执行，无需递归。
    """
    if isinstance(node, ConstNode):
        instructions.append(Instruction(InstrType.PUSH_CONST, node.value))

    elif isinstance(node, VarNode):
        name = node.name
        if name.startswith("__cse_"):
            if name not in cse_slot_map:
                cse_slot_map[name] = len(cse_slot_map)
            instructions.append(Instruction(InstrType.LOAD_CSE, cse_slot_map[name]))
        else:
            if name not in var_index:
                idx = len(var_index)
                var_index[name] = idx
            instructions.append(Instruction(InstrType.LOAD_VAR, var_index[name]))

    elif isinstance(node, UnaryOpNode):
        _compile_node(node.operand, var_index, cse_slot_map, cse_counter, instructions)
        instructions.append(Instruction(InstrType.NEG))

    elif isinstance(node, BinOpNode):
        _compile_node(node.left, var_index, cse_slot_map, cse_counter, instructions)
        _compile_node(node.right, var_index, cse_slot_map, cse_counter, instructions)
        instructions.append(Instruction(_binop_to_instr(node.op)))


def compile_expr(root: ExprNode, cse_defs: Dict[str, ExprNode]) -> Tuple[List[Instruction], Dict[str, int], int]:
    """
    将表达式树编译成线性指令序列。

    编译顺序:
      1. 先编译每个公共子表达式的定义，并在末尾追加 STORE_CSE 指令
      2. 再编译主表达式，遇到 CSE 变量时生成 LOAD_CSE 指令

    返回: (指令序列, 变量名→槽位映射, CSE缓存槽数量)
    """
    var_index: Dict[str, int] = {}
    cse_slot_map: Dict[str, int] = {}
    cse_counter = [0]
    instructions: List[Instruction] = []

    for cse_name, cse_tree in cse_defs.items():
        if cse_name not in cse_slot_map:
            cse_slot_map[cse_name] = len(cse_slot_map)
        _compile_node(cse_tree, var_index, cse_slot_map, cse_counter, instructions)
        instructions.append(Instruction(InstrType.STORE_CSE, cse_slot_map[cse_name]))

    _compile_node(root, var_index, cse_slot_map, cse_counter, instructions)

    return instructions, var_index, len(cse_slot_map)


# ============================================================
# 第七部分：栈式虚拟机求值器
# ============================================================

def evaluate(instructions: List[Instruction], var_values: List[float], num_cse_slots: int) -> float:
    """
    栈式虚拟机求值: 顺序执行指令序列，维护一个操作栈和CSE缓存数组。

    相比递归遍历表达式树求值，线性指令序列求值快得多:
      1. 无递归调用开销(无函数调用栈帧分配/回收)
      2. 无需判断节点类型的分支(指令类型已编码在操作码中)
      3. 缓存友好: 指令序列是连续内存，CPU分支预测友好
      4. CSE缓存用数组索引访问，O(1)读取

    变量映射: 变量名在编译时映射到 var_values 数组的整数索引，
    求值时通过 LOAD_VAR idx 直接从 var_values[idx] 读取，无需哈希查找。
    """
    stack: List[float] = []
    cse_cache = [0.0] * num_cse_slots

    for instr in instructions:
        it = instr.op
        if it == InstrType.PUSH_CONST:
            stack.append(instr.arg)
        elif it == InstrType.LOAD_VAR:
            stack.append(var_values[instr.arg])
        elif it == InstrType.LOAD_CSE:
            stack.append(cse_cache[instr.arg])
        elif it == InstrType.STORE_CSE:
            cse_cache[instr.arg] = stack.pop()
        elif it == InstrType.NEG:
            stack[-1] = -stack[-1]
        elif it == InstrType.ADD:
            b = stack.pop()
            stack[-1] += b
        elif it == InstrType.SUB:
            b = stack.pop()
            stack[-1] -= b
        elif it == InstrType.MUL:
            b = stack.pop()
            stack[-1] *= b
        elif it == InstrType.DIV:
            b = stack.pop()
            stack[-1] /= b
        elif it == InstrType.POW:
            b = stack.pop()
            stack[-1] = stack[-1] ** b

    return stack[-1]


# ============================================================
# 第八部分：编译管道 (Pipeline)
# ============================================================

class CompiledExpr:
    """编译后的表达式对象，可反复求值。"""

    def __init__(self, instructions: List[Instruction], var_index: Dict[str, int],
                 num_cse_slots: int, original_str: str, tree_str: str,
                 folded_tree_str: str, optimized_tree_str: str):
        self.instructions = instructions
        self.var_index = var_index
        self.num_cse_slots = num_cse_slots
        self.original_str = original_str
        self.tree_str = tree_str
        self.folded_tree_str = folded_tree_str
        self.optimized_tree_str = optimized_tree_str

    @property
    def var_names(self) -> List[str]:
        names = [""] * len(self.var_index)
        for name, idx in self.var_index.items():
            names[idx] = name
        return names

    def eval_dict(self, values: Dict[str, float]) -> float:
        var_values = [0.0] * len(self.var_index)
        for name, val in values.items():
            if name in self.var_index:
                var_values[self.var_index[name]] = val
        return evaluate(self.instructions, var_values, self.num_cse_slots)

    def eval_list(self, values: List[float]) -> float:
        return evaluate(self.instructions, values, self.num_cse_slots)

    def eval_batch(self, batch: List[List[float]]) -> List[float]:
        return [self.eval_list(vals) for vals in batch]

    def disassemble(self) -> str:
        lines = []
        lines.append(f"Variables: {self.var_names}")
        lines.append(f"CSE slots: {self.num_cse_slots}")
        lines.append("Instructions:")
        for i, instr in enumerate(self.instructions):
            lines.append(f"  {i:3d}: {instr}")
        return "\n".join(lines)


def compile_expression(expr_str: str, verbose: bool = False) -> CompiledExpr:
    """
    完整编译管道:
      解析 → 常量折叠 → CSE消除 → 线性编译

    参数:
      expr_str: 表达式字符串, 如 "(a+b)*c + (a+b)*d"
      verbose:  是否打印中间过程
    """
    if verbose:
        print(f"原始表达式: {expr_str}")

    ast = parse_expr(expr_str)
    if verbose:
        print(f"\n原始AST:\n{tree_to_str(ast)}")

    folded = constant_fold(ast)
    if verbose:
        print(f"\n常量折叠后:\n{tree_to_str(folded)}")

    optimized, cse_defs = cse(folded)
    if verbose:
        print(f"\nCSE消除后:\n{tree_to_str(optimized)}")
        if cse_defs:
            print(f"\n公共子表达式定义:")
            for name, subtree in cse_defs.items():
                print(f"  {name} = {tree_to_str(subtree)}")

    instructions, var_index, num_cse_slots = compile_expr(optimized, cse_defs)

    compiled = CompiledExpr(
        instructions=instructions,
        var_index=var_index,
        num_cse_slots=num_cse_slots,
        original_str=expr_str,
        tree_str=tree_to_str(ast),
        folded_tree_str=tree_to_str(folded),
        optimized_tree_str=tree_to_str(optimized),
    )

    if verbose:
        print(f"\n{compiled.disassemble()}")

    return compiled


# ============================================================
# 第九部分：对比演示 - 树递归求值 vs 编译指令求值
# ============================================================

def eval_tree(node: ExprNode, env: Dict[str, float]) -> float:
    """朴素递归遍历树求值（用于性能对比）。"""
    if isinstance(node, ConstNode):
        return node.value
    if isinstance(node, VarNode):
        return env[node.name]
    if isinstance(node, UnaryOpNode):
        v = eval_tree(node.operand, env)
        if node.op == Op.NEG:
            return -v
    if isinstance(node, BinOpNode):
        l = eval_tree(node.left, env)
        r = eval_tree(node.right, env)
        return _eval_op(node.op, l, r)
    raise ValueError(f"Unknown node: {node}")


def benchmark(expr_str: str, env: Dict[str, float], n: int = 100000):
    """对比树递归求值与编译指令求值的性能。"""
    import time

    ast = parse_expr(expr_str)
    folded = constant_fold(ast)
    optimized, cse_defs = cse(folded)
    compiled = compile_expression(expr_str)

    t0 = time.perf_counter()
    for _ in range(n):
        eval_tree(ast, env)
    tree_time = time.perf_counter() - t0

    var_values = [0.0] * len(compiled.var_index)
    for name, idx in compiled.var_index.items():
        var_values[idx] = env[name]

    t0 = time.perf_counter()
    for _ in range(n):
        evaluate(compiled.instructions, var_values, compiled.num_cse_slots)
    compiled_time = time.perf_counter() - t0

    return tree_time, compiled_time


# ============================================================
# 主程序：演示
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("表达式树编译与求值优化引擎 — 完整演示")
    print("=" * 70)

    # --- 演示1: 常量折叠 ---
    print("\n" + "=" * 70)
    print("演示1: 常量折叠")
    print("=" * 70)
    expr1 = "(3 + 5) * x + 2 * 7"
    print(f"\n表达式: {expr1}")
    c1 = compile_expression(expr1, verbose=True)
    print(f"\n代入 x=10: {c1.eval_dict({'x': 10})}")
    print(f"验证: (3+5)*10 + 2*7 = {8 * 10 + 14}")

    # --- 演示2: 公共子表达式消除 ---
    print("\n" + "=" * 70)
    print("演示2: 公共子表达式消除 (CSE)")
    print("=" * 70)
    expr2 = "(a + b) * c + (a + b) * d"
    print(f"\n表达式: {expr2}")
    c2 = compile_expression(expr2, verbose=True)
    env2 = {'a': 2, 'b': 3, 'c': 4, 'd': 5}
    result2 = c2.eval_dict(env2)
    print(f"\n代入 a=2, b=3, c=4, d=5: {result2}")
    print(f"验证: (2+3)*4 + (2+3)*5 = {5 * 4 + 5 * 5}")

    # --- 演示3: 常量折叠 + CSE 组合 ---
    print("\n" + "=" * 70)
    print("演示3: 常量折叠 + CSE 组合优化")
    print("=" * 70)
    expr3 = "(2 * 3 + x) * y + (2 * 3 + x) * z"
    print(f"\n表达式: {expr3}")
    c3 = compile_expression(expr3, verbose=True)
    env3 = {'x': 1, 'y': 10, 'z': 20}
    result3 = c3.eval_dict(env3)
    print(f"\n代入 x=1, y=10, z=20: {result3}")
    print(f"验证: (6+1)*10 + (6+1)*20 = {7 * 10 + 7 * 20}")

    # --- 演示4: 批量求值 ---
    print("\n" + "=" * 70)
    print("演示4: 批量求值 — 编译后可高效重复代入不同变量值")
    print("=" * 70)
    expr4 = "a * a + b * b + a * b"
    print(f"\n表达式: {expr4}")
    c4 = compile_expression(expr4, verbose=True)
    print(f"\n变量顺序: {c4.var_names}")
    batch = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]
    results = c4.eval_batch(batch)
    for vals, res in zip(batch, results):
        a, b = vals
        expected = a * a + b * b + a * b
        print(f"  a={a}, b={b} → {res} (验证: {expected})")

    # --- 演示5: 性能对比 ---
    print("\n" + "=" * 70)
    print("演示5: 性能对比 — 树递归 vs 编译指令")
    print("=" * 70)
    expr5 = "(a + b) * (a + b) + (a + b) * c"
    env5 = {'a': 1.5, 'b': 2.5, 'c': 3.0}
    print(f"\n表达式: {expr5}")
    print(f"求值 100,000 次...")
    tree_time, compiled_time = benchmark(expr5, env5, n=100000)
    print(f"\n  树递归求值:   {tree_time:.4f} 秒")
    print(f"  编译指令求值: {compiled_time:.4f} 秒")
    print(f"  加速比:       {tree_time / compiled_time:.2f}x")
    print(f"\n  注: 纯Python下两者都被CPython解释器循环开销主导，")
    print(f"  编译优势在C/Rust/LLVM等原生实现中才显著体现。")
    print(f"  此处的关键价值在于: 表达式只需编译一次，即可反复求值，")
    print(f"  且常量折叠和CSE已消除了冗余计算。")

    # --- 原理说明 ---
    print("\n" + "=" * 70)
    print("原理总结")
    print("=" * 70)
    print("""
1. 常量折叠 (Constant Folding)
   编译期递归遍历AST，若某子树的所有叶节点都是常量(ConstNode)，
   则直接在编译期算出结果值，用单个 ConstNode 替代整棵子树。
   例: (3+5)*x → 8*x，消除了运行时的加法运算。

2. 公共子表达式消除 (CSE)
   为每棵子树计算规范化签名(signature)，统计出现次数。
   若同一签名出现≥2次，则为该子表达式分配临时变量(__cse_N)，
   第一次出现保留计算并存入CSE缓存，后续出现直接从缓存读取。
   例: (a+b)*c + (a+b)*d → t0=a+b; t0*c + t0*d
   运行时 a+b 只算一次。

3. 树线性化 (Compilation to Stack Instructions)
   后序遍历表达式树，将节点操作翻译为栈式指令:
     - 叶节点 → PUSH_CONST / LOAD_VAR (压栈)
     - 二元运算 → 弹出两值，运算，压回结果
     - 一元运算 → 弹出一值，运算，压回
   CSE: 计算后 STORE_CSE 存缓存，引用时 LOAD_CSE 读缓存

4. 为什么编译后求值更快
   树递归求值的每次调用都要:
     - 分配/回收函数栈帧
     - 判断节点类型(if/instanceof)
     - 对字典查找变量值(O(1)但有哈希开销)
     - 无法利用指令缓存局部性
   编译后的指令序列:
     - 无递归调用，纯循环执行
     - 操作码直接switch，分支可预测
     - 变量通过数组索引访问，无哈希
     - 指令序列连续存储，CPU缓存友好
   当需要反复代入大量数据点时，编译一次+快速求值N次
   的总时间远小于N次递归遍历树的总时间。

5. 变量映射到输入槽位
   编译时，首次遇到变量名即分配递增整数索引(0,1,2,...)，
   生成 LOAD_VAR <index> 指令。求值时，变量值按索引排列在
   数组中，LOAD_VAR idx 直接用数组下标读取，O(1)无哈希。
""")
