"""Translate a WEC-Sim ``wecSimInputFile.m`` (MATLAB) into an equivalent Python script.

Supported MATLAB subset (everything used by the WEC-Sim examples/applications input files):

* assignments to variables, struct fields and object properties, indexed assignments
  (``body(2).linearDamping(5,5) = 1e7``), multiple assignment ``[X,Y] = meshgrid(...)``;
* constructor calls (``body(1) = bodyClass('hydroData/rm3.h5')``) -> 1-based :class:`MList`
  containers (``body[1] = bodyClass(...)``);
* numbers, strings ('...' and "..."), matrices ``[1 2; 3 4]`` (whitespace / comma / semicolon /
  newline separated), cell arrays ``{...}`` (-> lists), ranges ``a:b:c``, ``end`` in indices,
  transposes, element-wise and matrix operators, logical operators, anonymous functions;
* ``if/elseif/else``, ``for``, ``while``, ``switch/case/otherwise``, ``try/catch``,
  ``break/continue``; local ``function`` definitions and function/script ``.m`` files found next
  to the input file (inlined);
* command syntax (``close all``, ``clear x y``, ``load file``), comments and ``...`` continuation.

Unsupported statements never disappear silently: they are emitted as
``unsupported("<matlab source>", "<reason>")`` calls (preceded by a ``# TODO`` comment) that raise
:class:`~wecsim.io.mlab.UnsupportedMatlab` at run time (or only warn with ``strict=False``), and
they are listed in :attr:`Translation.issues`.

Public API
----------
* :func:`translate_input_file` (path -> Python source str)
* :func:`translate` (path or text -> :class:`Translation`)
* :func:`load_wecsim_case` (case dir -> dict of WEC-Sim objects with .slx topology applied)

MATLAB index semantics: WEC-Sim object arrays (``body``, ``pto``...) are :class:`MList` (1-based,
``body(1)`` -> ``body[1]``); numeric arrays are numpy arrays indexed 0-based in the generated code
(``x(1,2)`` -> ``x[0, 1]``). Row/column vectors are 1-D numpy arrays.
"""
from __future__ import annotations

import builtins
import keyword
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import mlab
from .mlab import MatlabTranslationError, MList, MStruct  # noqa: F401  (re-export)

__all__ = ["translate_input_file", "translate", "Translation", "load_wecsim_case", "MList",
           "MStruct", "MatlabTranslationError", "apply_slx_topology", "run_matlab_script"]

# =============================================================================================
# Tokenizer
# =============================================================================================
KEYWORDS = {"if", "elseif", "else", "end", "for", "parfor", "while", "switch", "case", "otherwise",
            "break", "continue", "return", "function", "try", "catch", "global", "persistent",
            "endfunction", "endif", "endfor", "endwhile"}
COMMANDS = {"clear", "clc", "close", "load", "format", "hold", "warning", "figure", "clearvars",
            "more", "addpath", "rmpath", "cd", "run", "disp", "echo", "diary", "pause", "beep",
            "dbstop", "set", "drawnow", "grid", "axis", "legend", "colormap", "shg"}

_OPS = ["...", ".^'", "==", "~=", "!=", "<=", ">=", "&&", "||", ".*", "./", ".\\", ".^", ".'",
        "+", "-", "*", "/", "\\", "^", "<", ">", "&", "|", "~", "!", "=", "(", ")", "[", "]",
        "{", "}", ",", ";", ":", ".", "@", "'"]


@dataclass
class Tok:
    kind: str   # NUM STR ID KW OP NL COMMENT CMD EOF
    value: object
    pos: int
    line: int
    space_before: bool = False


_NUM_RE = re.compile(r"(\d+\.?\d*(?:[eEdD][+-]?\d+)?|\.\d+(?:[eEdD][+-]?\d+)?)([ij](?![A-Za-z0-9_]))?")
_ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CMD_WORD_RE = re.compile(r"[ \t]+([A-Za-z0-9_\-.*/\\:'\"]+(?:[ \t]+[A-Za-z0-9_\-.*/\\:'\"]+)*)[ \t]*(?=$|[;,%\n])")


class MatlabSyntaxError(MatlabTranslationError):
    def __init__(self, msg, line=None):
        super().__init__(f"line {line}: {msg}" if line else msg)
        self.line = line


def tokenize(src: str) -> list[Tok]:
    toks: list[Tok] = []
    i, n, line = 0, len(src), 1
    stack: list[str] = []
    space = False
    at_stmt_start = True

    def prev_is_operand():
        if not toks:
            return False
        t = toks[-1]
        return (t.kind in ("NUM", "STR", "ID") or (t.kind == "KW" and t.value == "end")
                or (t.kind == "OP" and t.value in (")", "]", "}", "'", ".'")))

    def push(kind, value, pos):
        nonlocal space, at_stmt_start
        toks.append(Tok(kind, value, pos, line, space))
        space = False
        at_stmt_start = kind in ("NL",) or (kind == "OP" and value in (";", ",") and not stack) \
            or kind == "COMMENT"

    while i < n:
        c = src[i]
        # block comments %{ ... %}
        if c == "%" and src.startswith("%{", i) and src[i + 2:src.find("\n", i) if "\n" in src[i:] else n].strip() == "" \
                and (i == 0 or src[src.rfind("\n", 0, i) + 1:i].strip() == ""):
            end = re.compile(r"^[ \t]*%\}[ \t]*$", re.M).search(src, i)
            j = end.end() if end else n
            text = src[i:j]
            push("COMMENT", text, i)
            line += text.count("\n")
            i = j
            continue
        if c in " \t\r":
            space = True
            i += 1
            continue
        if c == "%" or (c == "#" and not stack):
            j = src.find("\n", i)
            j = n if j < 0 else j
            if not stack:
                push("COMMENT", src[i + 1:j], i)
            i = j
            continue
        if src.startswith("...", i):
            j = src.find("\n", i)
            j = n if j < 0 else j + 1
            line += 1
            i = j
            space = True
            continue
        if c == "\n":
            line += 1
            if stack and stack[-1] in "[{":
                if toks and not (toks[-1].kind == "OP" and toks[-1].value in (";", "[", "{")):
                    push("OP", ";", i)
            elif not stack:
                push("NL", "\n", i)
            i += 1
            space = True
            continue
        # inside [] / {}: whitespace separates elements
        if stack and stack[-1] in "[{" and space and prev_is_operand():
            insert = False
            if c in "+-" and i + 1 < n and src[i + 1] not in " \t" and not src.startswith("...", i):
                insert = True
            elif c in "'\"":
                insert = True
            elif _ID_RE.match(src, i) or _NUM_RE.match(src, i) or c in "([{@":
                insert = True
            elif c in "~!" and not src.startswith("~=", i) and not src.startswith("!=", i):
                insert = True
            if insert:
                push("OP", ",", i)
                space = True
        # command syntax
        if at_stmt_start and not stack:
            m = _ID_RE.match(src, i)
            if m and m.group(0) not in KEYWORDS:
                cm = _CMD_WORD_RE.match(src, m.end())
                if cm and m.group(0) in COMMANDS:
                    words = cm.group(1).split()
                    push("CMD", (m.group(0), words), i)
                    i = cm.end()
                    continue
        # strings / transpose
        if c == "'":
            if prev_is_operand() and not space:
                push("OP", "'", i)
                i += 1
                continue
            j = i + 1
            buf = []
            while True:
                if j >= n or src[j] == "\n":
                    raise MatlabSyntaxError("unterminated string", line)
                if src[j] == "'":
                    if j + 1 < n and src[j + 1] == "'":
                        buf.append("'")
                        j += 2
                        continue
                    break
                buf.append(src[j])
                j += 1
            push("STR", "".join(buf), i)
            i = j + 1
            continue
        if c == '"':
            j = i + 1
            buf = []
            while True:
                if j >= n or src[j] == "\n":
                    raise MatlabSyntaxError("unterminated string", line)
                if src[j] == '"':
                    if j + 1 < n and src[j + 1] == '"':
                        buf.append('"')
                        j += 2
                        continue
                    break
                buf.append(src[j])
                j += 1
            push("STR", "".join(buf), i)
            i = j + 1
            continue
        m = _NUM_RE.match(src, i)
        if m and (c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit())):
            push("NUM", m.group(0), i)
            i = m.end()
            continue
        m = _ID_RE.match(src, i)
        if m:
            w = m.group(0)
            push("KW" if w in KEYWORDS else "ID", w, i)
            i = m.end()
            continue
        for op in _OPS:
            if src.startswith(op, i):
                if op == ".^'":
                    op = ".^"
                if op in "([{":
                    stack.append(op)
                elif op in ")]}":
                    if stack:
                        stack.pop()
                push("OP", op, i)
                i += len(op)
                break
        else:
            raise MatlabSyntaxError(f"unexpected character {c!r}", line)
    toks.append(Tok("EOF", None, n, line))
    return toks


# =============================================================================================
# AST
# =============================================================================================
@dataclass
class Node:
    pass


@dataclass
class Num(Node):
    text: str


@dataclass
class Str(Node):
    value: str


@dataclass
class Id(Node):
    name: str


@dataclass
class Colon(Node):
    pass


@dataclass
class End(Node):
    pass


@dataclass
class Bin(Node):
    op: str
    a: Node
    b: Node


@dataclass
class Un(Node):
    op: str
    a: Node


@dataclass
class Post(Node):
    op: str
    a: Node


@dataclass
class Index(Node):
    base: Node
    args: list
    brace: bool = False


@dataclass
class Field(Node):
    base: Node
    name: str | None
    dyn: Node | None = None


@dataclass
class Matrix(Node):
    rows: list
    cell: bool = False


@dataclass
class Range(Node):
    start: Node
    step: Node | None
    stop: Node


@dataclass
class Anon(Node):
    params: list
    body: Node


@dataclass
class Handle(Node):
    name: str


# statements
@dataclass
class Stmt:
    line: int
    src: str = ""
    comment: str | None = None


@dataclass
class SComment(Stmt):
    text: str = ""


@dataclass
class SAssign(Stmt):
    lhs: list = field(default_factory=list)
    rhs: Node | None = None


@dataclass
class SExpr(Stmt):
    expr: Node | None = None


@dataclass
class SCmd(Stmt):
    name: str = ""
    words: list = field(default_factory=list)


@dataclass
class SIf(Stmt):
    clauses: list = field(default_factory=list)   # [(cond, body)]
    orelse: list | None = None


@dataclass
class SFor(Stmt):
    var: str = ""
    expr: Node | None = None
    body: list = field(default_factory=list)


@dataclass
class SWhile(Stmt):
    cond: Node | None = None
    body: list = field(default_factory=list)


@dataclass
class SSwitch(Stmt):
    expr: Node | None = None
    cases: list = field(default_factory=list)     # [(value-node, body)]
    otherwise: list | None = None


@dataclass
class STry(Stmt):
    body: list = field(default_factory=list)
    ident: str | None = None
    catch: list = field(default_factory=list)


@dataclass
class SKw(Stmt):
    kw: str = ""


@dataclass
class SFunction(Stmt):
    name: str = ""
    params: list = field(default_factory=list)
    outs: list = field(default_factory=list)
    body: list = field(default_factory=list)


@dataclass
class SBad(Stmt):
    reason: str = ""


# =============================================================================================
# Parser
# =============================================================================================
class Parser:
    def __init__(self, src: str):
        self.src = src
        self.toks = tokenize(src)
        self.p = 0

    # helpers --------------------------------------------------------------------------------
    @property
    def t(self) -> Tok:
        return self.toks[self.p]

    def peek(self, k=1) -> Tok:
        return self.toks[min(self.p + k, len(self.toks) - 1)]

    def is_op(self, *ops):
        return self.t.kind == "OP" and self.t.value in ops

    def is_kw(self, *kws):
        return self.t.kind == "KW" and self.t.value in kws

    def expect_op(self, op):
        if not self.is_op(op):
            raise MatlabSyntaxError(f"expected {op!r} but found {self.t.value!r}", self.t.line)
        self.p += 1

    def adv(self):
        t = self.t
        self.p += 1
        return t

    def skip_nl(self):
        while self.t.kind == "NL" or self.is_op(";", ","):
            self.p += 1

    def line_src(self, start_pos, end_pos):
        return self.src[start_pos:end_pos].strip()

    # statements -----------------------------------------------------------------------------
    def parse_program(self) -> list[Stmt]:
        return self.parse_block(top=True)

    def parse_block(self, top=False, terminators=()):
        out: list[Stmt] = []
        while True:
            t = self.t
            if t.kind == "EOF":
                if not top:
                    raise MatlabSyntaxError("missing 'end'", t.line)
                return out
            if t.kind == "NL" or self.is_op(";", ","):
                self.p += 1
                continue
            if t.kind == "KW" and t.value in terminators:
                return out
            if t.kind == "KW" and t.value in ("end", "endfunction", "endif", "endfor", "endwhile") \
                    and not top:
                return out
            start = self.p
            try:
                st = self.parse_stmt()
            except MatlabSyntaxError as e:
                # recover: skip to the end of the line
                self.p = start
                ln = self.t.line
                pos0 = self.t.pos
                while self.t.kind not in ("NL", "EOF"):
                    self.p += 1
                st = SBad(line=ln, src=self.src[pos0:self.t.pos].strip(), reason=f"parse error ({e})")
            out.append(st)

    def _trailing_comment(self, st):
        # consume the statement terminator and a same-line comment
        if self.is_op(";", ","):
            self.p += 1
        if self.t.kind == "COMMENT" and self.t.line == st.line:
            st.comment = self.adv().value.strip()
        return st

    def parse_stmt(self) -> Stmt:
        t = self.t
        line = t.line
        if t.kind == "COMMENT":
            self.p += 1
            return SComment(line=line, text=t.value)
        if t.kind == "CMD":
            self.p += 1
            name, words = t.value
            src = f"{name} {' '.join(words)}"
            return self._trailing_comment(SCmd(line=line, src=src, name=name, words=words))
        if t.kind == "KW":
            kw = t.value
            if kw == "if":
                return self.parse_if()
            if kw in ("for", "parfor"):
                return self.parse_for()
            if kw == "while":
                return self.parse_while()
            if kw == "switch":
                return self.parse_switch()
            if kw == "try":
                return self.parse_try()
            if kw == "function":
                return self.parse_function()
            if kw in ("break", "continue", "return"):
                self.p += 1
                return self._trailing_comment(SKw(line=line, src=kw, kw=kw))
            if kw in ("global", "persistent"):
                pos0 = t.pos
                while self.t.kind not in ("NL", "EOF") and not self.is_op(";"):
                    self.p += 1
                return self._trailing_comment(SBad(line=line, src=self.src[pos0:self.t.pos].strip(),
                                                   reason=f"'{kw}' variables are not supported"))
            raise MatlabSyntaxError(f"unexpected keyword {kw!r}", line)
        pos0 = t.pos
        # multiple assignment [a, b] = ...
        if self.is_op("["):
            save = self.p
            try:
                lhs = self.parse_lhs_list()
                if self.is_op("="):
                    self.p += 1
                    rhs = self.parse_expr()
                    st = SAssign(line=line, lhs=lhs, rhs=rhs)
                    st.src = self.line_src(pos0, self.t.pos)
                    return self._trailing_comment(st)
            except MatlabSyntaxError:
                pass
            self.p = save
        e = self.parse_expr()
        if self.is_op("="):
            self.p += 1
            if not isinstance(e, (Id, Index, Field)):
                raise MatlabSyntaxError("invalid assignment target", line)
            rhs = self.parse_expr()
            st = SAssign(line=line, lhs=[e], rhs=rhs)
        else:
            st = SExpr(line=line, expr=e)
        if not (self.t.kind in ("NL", "EOF", "COMMENT") or self.is_op(";", ",")):
            raise MatlabSyntaxError(f"unexpected {self.t.value!r}", self.t.line)
        st.src = self.line_src(pos0, self.t.pos)
        return self._trailing_comment(st)

    def parse_lhs_list(self):
        self.expect_op("[")
        out = []
        while not self.is_op("]"):
            if self.is_op(","):
                self.p += 1
                continue
            if self.is_op("~"):
                self.p += 1
                out.append(Id("_"))
                continue
            e = self.parse_postfix()
            if not isinstance(e, (Id, Index, Field)):
                raise MatlabSyntaxError("bad lhs", self.t.line)
            out.append(e)
        self.expect_op("]")
        return out

    def _end_block(self):
        if self.t.kind == "KW" and self.t.value in ("end", "endif", "endfor", "endwhile", "endfunction"):
            self.p += 1
            return
        raise MatlabSyntaxError("missing 'end'", self.t.line)

    def parse_if(self):
        line = self.t.line
        self.p += 1
        clauses = []
        cond = self.parse_expr()
        body = self.parse_block(terminators=("elseif", "else"))
        clauses.append((cond, body))
        orelse = None
        while True:
            if self.is_kw("elseif"):
                self.p += 1
                c = self.parse_expr()
                b = self.parse_block(terminators=("elseif", "else"))
                clauses.append((c, b))
            elif self.is_kw("else"):
                self.p += 1
                orelse = self.parse_block()
            else:
                break
        self._end_block()
        return self._trailing_comment(SIf(line=line, src="if", clauses=clauses, orelse=orelse))

    def parse_for(self):
        line = self.t.line
        self.p += 1
        paren = False
        if self.is_op("("):
            paren = True
            self.p += 1
        if self.t.kind != "ID":
            raise MatlabSyntaxError("bad for loop", line)
        var = self.adv().value
        self.expect_op("=")
        e = self.parse_expr()
        if paren:
            self.expect_op(")")
        body = self.parse_block()
        self._end_block()
        return self._trailing_comment(SFor(line=line, src="for", var=var, expr=e, body=body))

    def parse_while(self):
        line = self.t.line
        self.p += 1
        c = self.parse_expr()
        body = self.parse_block()
        self._end_block()
        return self._trailing_comment(SWhile(line=line, src="while", cond=c, body=body))

    def parse_switch(self):
        line = self.t.line
        self.p += 1
        e = self.parse_expr()
        self.skip_comments_nl()
        cases, other = [], None
        while True:
            if self.is_kw("case"):
                self.p += 1
                v = self.parse_expr()
                b = self.parse_block(terminators=("case", "otherwise"))
                cases.append((v, b))
            elif self.is_kw("otherwise"):
                self.p += 1
                other = self.parse_block(terminators=("case",))
            else:
                break
        self._end_block()
        return self._trailing_comment(SSwitch(line=line, src="switch", expr=e, cases=cases,
                                              otherwise=other))

    def skip_comments_nl(self):
        while self.t.kind in ("NL", "COMMENT") or self.is_op(";", ","):
            self.p += 1

    def parse_try(self):
        line = self.t.line
        self.p += 1
        body = self.parse_block(terminators=("catch",))
        ident, cbody = None, []
        if self.is_kw("catch"):
            self.p += 1
            if self.t.kind == "ID" and self.peek().kind in ("NL", "COMMENT") or \
                    (self.t.kind == "ID" and self.peek().kind == "OP" and self.peek().value == ";"):
                ident = self.adv().value
            cbody = self.parse_block()
        self._end_block()
        return self._trailing_comment(STry(line=line, src="try", body=body, ident=ident, catch=cbody))

    def parse_function(self):
        line = self.t.line
        self.p += 1
        outs: list[str] = []
        # function [a,b] = name(x)  |  function a = name(x)  |  function name(x)
        if self.is_op("["):
            self.p += 1
            while not self.is_op("]"):
                if self.t.kind == "ID":
                    outs.append(self.adv().value)
                else:
                    self.p += 1
            self.p += 1
            self.expect_op("=")
            name = self.adv().value
        else:
            name = self.adv().value
            if self.is_op("="):
                self.p += 1
                outs = [name]
                name = self.adv().value
        params = []
        if self.is_op("("):
            self.p += 1
            while not self.is_op(")"):
                if self.t.kind == "ID":
                    params.append(self.adv().value)
                elif self.is_op("~"):
                    self.p += 1
                    params.append("_")
                else:
                    self.p += 1
            self.p += 1
        body = self.parse_block(top=False, terminators=("function",)) if self._has_end_functions() \
            else self.parse_block_until_function()
        if self.t.kind == "KW" and self.t.value in ("end", "endfunction"):
            self.p += 1
        return SFunction(line=line, src=f"function {name}", name=name, params=params, outs=outs,
                         body=body)

    def _has_end_functions(self):
        # heuristic: functions are terminated by 'end' if the count of block openers + function
        # keywords <= count of 'end' keywords in the rest of the file
        opens = ends = 0
        for t in self.toks[self.p:]:
            if t.kind == "KW":
                if t.value in ("if", "for", "parfor", "while", "switch", "try", "function"):
                    opens += 1
                elif t.value in ("end", "endfunction"):
                    ends += 1
        return ends >= opens + 1

    def parse_block_until_function(self):
        out = []
        while True:
            if self.t.kind == "EOF" or self.is_kw("function"):
                return out
            if self.t.kind == "NL" or self.is_op(";", ","):
                self.p += 1
                continue
            out.append(self.parse_stmt())

    # expressions ----------------------------------------------------------------------------
    _BIN_LEVELS = [
        ("||",), ("&&",), ("|",), ("&",), ("==", "~=", "!=", "<", "<=", ">", ">="),
    ]

    def parse_expr(self):
        return self.parse_level(0)

    def parse_level(self, lvl):
        if lvl == len(self._BIN_LEVELS):
            return self.parse_range()
        ops = self._BIN_LEVELS[lvl]
        a = self.parse_level(lvl + 1)
        while self.t.kind == "OP" and self.t.value in ops:
            op = self.adv().value
            b = self.parse_level(lvl + 1)
            a = Bin("~=" if op == "!=" else op, a, b)
        return a

    def parse_range(self):
        if self.is_op(":") and (self.peek().kind == "OP" and self.peek().value in (",", ")", "}")):
            self.p += 1
            return Colon()
        a = self.parse_additive()
        if self.is_op(":"):
            self.p += 1
            b = self.parse_additive()
            if self.is_op(":"):
                self.p += 1
                c = self.parse_additive()
                return Range(a, b, c)
            return Range(a, None, b)
        return a

    def parse_additive(self):
        a = self.parse_mult()
        while self.is_op("+", "-"):
            op = self.adv().value
            b = self.parse_mult()
            a = Bin(op, a, b)
        return a

    def parse_mult(self):
        a = self.parse_unary()
        while self.is_op("*", "/", "\\", ".*", "./", ".\\"):
            op = self.adv().value
            b = self.parse_unary()
            a = Bin(op, a, b)
        return a

    def parse_unary(self):
        if self.is_op("-", "+", "~", "!"):
            op = self.adv().value
            a = self.parse_unary()
            return Un("~" if op == "!" else op, a)
        return self.parse_power()

    def parse_power(self):
        a = self.parse_postfix()
        while self.is_op("^", ".^"):
            op = self.adv().value
            if self.is_op("-", "+", "~"):
                u = self.adv().value
                b = Un(u, self.parse_postfix())
            else:
                b = self.parse_postfix()
            a = Bin(op, a, b)
        return a

    def parse_postfix(self):
        a = self.parse_primary()
        while True:
            if self.is_op("(") and not self.t.space_before or (self.is_op("(") and self._call_ok(a)):
                self.p += 1
                args = self.parse_args(")")
                a = Index(a, args)
            elif self.is_op("{") and not self.t.space_before:
                self.p += 1
                args = self.parse_args("}")
                a = Index(a, args, brace=True)
            elif self.is_op(".") and self.peek().kind in ("ID", "KW"):
                self.p += 1
                a = Field(a, self.adv().value)
            elif self.is_op(".") and self.peek().kind == "OP" and self.peek().value == "(":
                self.p += 2
                e = self.parse_expr()
                self.expect_op(")")
                a = Field(a, None, e)
            elif self.is_op("'", ".'"):
                a = Post(self.adv().value, a)
            else:
                return a

    def _call_ok(self, a):
        # outside brackets "f (x)" is a call; inside brackets "[a (1)]" are two elements, but the
        # tokenizer has already inserted a comma in that case.
        return True

    def parse_args(self, close):
        args = []
        while True:
            while self.t.kind == "NL":
                self.p += 1
            if self.is_op(close):
                self.p += 1
                return args
            if self.is_op(":") and self.peek().kind == "OP" and self.peek().value in (",", close):
                self.p += 1
                args.append(Colon())
            else:
                args.append(self.parse_expr())
            if self.is_op(","):
                self.p += 1
            elif not self.is_op(close):
                raise MatlabSyntaxError(f"expected ',' or {close!r} in argument list, found "
                                        f"{self.t.value!r}", self.t.line)

    def parse_primary(self):
        t = self.t
        if t.kind == "NUM":
            self.p += 1
            return Num(t.value)
        if t.kind == "STR":
            self.p += 1
            return Str(t.value)
        if t.kind == "ID":
            self.p += 1
            return Id(t.value)
        if t.kind == "KW" and t.value == "end":
            self.p += 1
            return End()
        if t.kind == "OP":
            if t.value == "(":
                self.p += 1
                e = self.parse_expr()
                self.expect_op(")")
                return Bin("()", e, e) if False else _Paren(e)
            if t.value in ("[", "{"):
                return self.parse_matrix()
            if t.value == "@":
                self.p += 1
                if self.is_op("("):
                    self.p += 1
                    params = []
                    while not self.is_op(")"):
                        if self.t.kind == "ID":
                            params.append(self.adv().value)
                        else:
                            self.p += 1
                    self.p += 1
                    body = self.parse_expr()
                    return Anon(params, body)
                name = self.adv().value
                while self.is_op(".") and self.peek().kind == "ID":
                    self.p += 1
                    name += "." + self.adv().value
                return Handle(name)
            if t.value == ":":
                self.p += 1
                return Colon()
        raise MatlabSyntaxError(f"unexpected token {t.value!r}", t.line)

    def parse_matrix(self):
        open_ = self.adv().value
        close = "]" if open_ == "[" else "}"
        rows, row = [], []
        while True:
            if self.t.kind == "COMMENT":
                self.p += 1
                continue
            if self.is_op(close):
                self.p += 1
                if row:
                    rows.append(row)
                return Matrix(rows, cell=(open_ == "{"))
            if self.is_op(";"):
                self.p += 1
                if row:
                    rows.append(row)
                row = []
                continue
            if self.t.kind == "NL":
                self.p += 1
                continue
            if self.is_op(","):
                self.p += 1
                continue
            if self.t.kind == "EOF":
                raise MatlabSyntaxError("unterminated matrix", self.t.line)
            row.append(self.parse_expr())


@dataclass
class _Paren(Node):
    a: Node


# =============================================================================================
# Code generation
# =============================================================================================
UNKNOWN = object()
_SCALAR = 0.0          # template marker for a known scalar
WECSIM_CONTAINERS = ("body", "pto", "constraint", "mooring", "cable", "ptoSim", "windTurbine")
CONSTRUCTORS = {"simulationClass", "waveClass", "bodyClass", "ptoClass", "constraintClass",
                "mooringClass", "cableClass", "ptoSimClass", "windTurbineClass", "windClass"}
FILE_FIELDS = {"geometryFile", "h5File", "simMechanicsFile", "mcrMatFile", "mcrExcelFile",
               "spectrumFile", "elevationFile", "moorDynInputFile", "lookupTableFile",
               "waveFile", "inputFile", "outputDir"}
NARGOUT_FUNCS = {"fileparts", "meshgrid", "max", "min", "size", "sort", "ssdata", "eig", "svd"}
_SCALAR_FUNCS = {"sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh",
                 "tanh", "asinh", "acosh", "atanh", "exp", "log", "log10", "log2", "abs", "floor",
                 "ceil", "round", "fix", "mod", "rem", "sign", "hypot", "deg2rad", "rad2deg",
                 "length", "numel", "nthroot", "str2double", "str2num", "factorial", "gamma", "erf"}
_ZERO_ARG_FUNCS = {"rand", "randn", "pwd", "tic", "toc", "clc", "figure", "eps"}
_CONSTS = {"pi", "Inf", "inf", "NaN", "nan", "eps", "true", "false"}
_NOOP_CMDS = {"clc", "close", "format", "hold", "figure", "more", "echo", "diary", "beep",
              "dbstop", "drawnow", "pause", "grid", "axis", "legend", "colormap", "shg"}
from .bemio_compat import BEMIO_FUNCS, __all__ as _BEMIO_ALL  # noqa: E402

_RUNTIME_NAMES = set(mlab.__all__) | CONSTRUCTORS | {"MList", "MStruct"} | set(_BEMIO_ALL)

# python precedences
P_LAMBDA, P_OR, P_AND, P_NOT, P_CMP, P_BOR, P_BAND, P_ADD, P_MUL, P_UNARY, P_POW, P_ATOM = range(12)


def _templates():
    from . import classes
    t = {}
    for name, cls in (("simulationClass", classes.simulationClass), ("bodyClass", classes.bodyClass),
                      ("ptoClass", classes.ptoClass), ("constraintClass", classes.constraintClass),
                      ("mooringClass", classes.mooringClass)):
        try:
            t[name] = cls() if name in ("simulationClass", "bodyClass") else cls("template")
        except Exception:  # pragma: no cover
            t[name] = UNKNOWN
    if classes.IMPLEMENTED.get("waveClass"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t["waveClass"] = classes.waveClass("regular")
        except Exception:  # pragma: no cover
            t["waveClass"] = UNKNOWN
    return t


def pyname(name: str) -> str:
    if keyword.iskeyword(name) or name in ("None", "True", "False"):
        return name + "_"
    return name


def _num_code(text: str) -> str:
    imag = text[-1] in "ij"
    t = text[:-1] if imag else text
    t = t.replace("d", "e").replace("D", "e")
    if t.startswith("."):
        t = "0" + t
    if t.endswith("."):
        t = t[:-1]
    return t + ("j" if imag else "")


@dataclass
class Issue:
    line: int
    source: str
    reason: str
    file: str = ""

    def __str__(self):
        return f"{self.file}:{self.line}: {self.reason}: {self.source}"


@dataclass
class Translation:
    code: str
    issues: list[Issue]
    path: str | None = None
    variables: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


class _Unsupported(Exception):
    pass


class CodeGen:
    def __init__(self, search_dirs=(), file_label="<string>", _depth=0):
        self.lines: list[str] = []
        self.issues: list[Issue] = []
        self.vars: set[str] = set()
        self.mlists: dict[str, object] = {}     # container name -> element template
        self.tmpl: dict[str, object] = {}       # variable -> template
        self.scalars: set[str] = set()
        self.search_dirs = [Path(d) for d in search_dirs]
        self.file_label = file_label
        self.templates = _templates()
        self.dynamic_load = False
        self.functions: dict[str, SFunction] = {}
        self.inlined: set[str] = set()
        self.depth = _depth
        self.tmp_counter = 0
        self.header_defs: list[str] = []
        self.current_file: Path | None = None
        self.funcvars: set[str] = set()   # variables holding function handles
        self.structvars: set[str] = set()  # variables holding structs (value semantics)
        self.compound_depth = 0
        self.hoist_pos = 0
        self.hoist_ind = 0

    # ---------------------------------------------------------------------------------------
    def emit(self, s, ind):
        self.lines.append("    " * ind + s)

    def issue(self, st: Stmt, reason: str, ind: int):
        src = st.src or ""
        self.issues.append(Issue(st.line, src, reason, self.file_label))
        self.emit(f"# TODO(line {st.line}): {reason}", ind)
        self.emit(f"unsupported({src!r}, {reason!r})", ind)

    # ---------------------------------------------------------------------------------------
    def find_mfile(self, name: str) -> Path | None:
        for d in self.search_dirs:
            p = d / f"{name}.m"
            if p.is_file():
                return p
        return None

    def is_function(self, name: str) -> bool:
        return (name not in self.vars and (name in _RUNTIME_NAMES or name in self.functions
                                           or self.find_mfile(name) is not None))

    # ---------------------------------------------------------------------------------------
    def gen_block(self, stmts, ind):
        n0 = len(self.lines)
        # hoist local functions first
        for st in stmts:
            if isinstance(st, SFunction):
                self.functions[st.name] = st
        for st in stmts:
            if isinstance(st, SFunction):
                continue
            self.gen_stmt(st, ind)
        for st in stmts:
            if isinstance(st, SFunction):
                self.gen_function(st, ind)
        if len(self.lines) == n0 or all(l.strip().startswith("#") for l in self.lines[n0:]):
            self.emit("pass", ind)

    def gen_stmt(self, st: Stmt, ind: int):
        compound = isinstance(st, (SIf, SFor, SWhile, SSwitch, STry))
        if compound:
            if self.compound_depth == 0:
                self.hoist_pos = len(self.lines)
                self.hoist_ind = ind
            self.compound_depth += 1
        try:
            self._gen_stmt(st, ind)
        except _Unsupported as e:
            self.issue(st, str(e), ind)
        finally:
            if compound:
                self.compound_depth -= 1

    def hoist(self, line: str, ind: int):
        """Emit a variable initialisation; inside loops/ifs it goes before the outermost
        compound statement so it runs once (MATLAB creates the variable on first assignment)."""
        if self.compound_depth == 0:
            self.emit(line, ind)
            return
        self.lines.insert(self.hoist_pos, "    " * self.hoist_ind + line)
        self.hoist_pos += 1

    def _cmt(self, st):
        return f"  # {st.comment}" if st.comment else ""

    def _gen_stmt(self, st: Stmt, ind: int):
        if isinstance(st, SComment):
            for ln in st.text.splitlines() or [""]:
                ln = ln.rstrip()
                if ln.startswith("%{") or ln.startswith("%}"):
                    continue
                self.emit("#" + (ln if ln.startswith(("%", " ")) or not ln else " " + ln), ind)
            return
        if isinstance(st, SBad):
            self.issue(st, st.reason, ind)
            return
        if isinstance(st, SCmd):
            self.gen_command(st, ind)
            return
        if isinstance(st, SAssign):
            self.gen_assign(st, ind)
            return
        if isinstance(st, SExpr):
            self.gen_exprstmt(st, ind)
            return
        if isinstance(st, SIf):
            for k, (c, body) in enumerate(st.clauses):
                self.emit(f"{'if' if k == 0 else 'elif'} {self.cond(c)}:", ind)
                self.gen_block(body, ind + 1)
            if st.orelse is not None:
                self.emit("else:", ind)
                self.gen_block(st.orelse, ind + 1)
            return
        if isinstance(st, SFor):
            v = pyname(st.var)
            it = self.for_iter(st.expr)
            self.vars.add(st.var)
            self.scalars.add(st.var)
            self.emit(f"for {v} in {it}:{self._cmt(st)}", ind)
            self.gen_block(st.body, ind + 1)
            return
        if isinstance(st, SWhile):
            self.emit(f"while {self.cond(st.cond)}:", ind)
            self.gen_block(st.body, ind + 1)
            return
        if isinstance(st, SSwitch):
            self.tmp_counter += 1
            sv = f"_switch{self.tmp_counter}"
            self.emit(f"{sv} = {self.expr(st.expr)}", ind)
            first = True
            for val, body in st.cases:
                if isinstance(val, Matrix) and val.cell:
                    test = f"{sv} in {self.expr(val)}"
                else:
                    test = f"{sv} == {self.expr(val)}"
                self.emit(f"{'if' if first else 'elif'} {test}:", ind)
                self.gen_block(body, ind + 1)
                first = False
            if st.otherwise is not None:
                if first:
                    self.emit("if True:", ind)
                else:
                    self.emit("else:", ind)
                self.gen_block(st.otherwise, ind + 1)
            return
        if isinstance(st, STry):
            self.emit("try:", ind)
            self.gen_block(st.body, ind + 1)
            if st.ident:
                self.vars.add(st.ident)
                self.emit(f"except Exception as {pyname(st.ident)}:", ind)
            else:
                self.emit("except Exception:", ind)
            self.gen_block(st.catch, ind + 1)
            return
        if isinstance(st, SKw):
            if st.kw in ("break", "continue"):
                self.emit(st.kw, ind)
                return
            raise _Unsupported("'return' in a script is not supported")
        raise _Unsupported(f"statement type {type(st).__name__}")

    # functions --------------------------------------------------------------------------------
    def gen_function(self, f: SFunction, ind: int):
        saved = (self.vars, self.scalars, self.tmpl)
        saved_h = (self.compound_depth, self.hoist_pos, self.hoist_ind)
        self.compound_depth = 0
        self.vars = set(f.params) | set(f.outs)
        self.scalars = set()
        self.tmpl = {}
        self.emit(f"def {pyname(f.name)}({', '.join(pyname(p) for p in f.params)}):", ind)
        for o in f.outs:
            if o not in f.params:
                self.emit(f"{pyname(o)} = None", ind + 1)
        self.gen_block(f.body, ind + 1)
        if f.outs:
            self.emit("return " + ", ".join(pyname(o) for o in f.outs), ind + 1)
        self.vars, self.scalars, self.tmpl = saved
        self.compound_depth, self.hoist_pos, self.hoist_ind = saved_h

    def inline_mfile(self, path: Path, ind: int, st: Stmt, args=None) -> bool:
        key = str(path.resolve())
        if key in self.inlined and args is None:
            raise _Unsupported(f"recursive script call {path.name}")
        if self.depth > 5:
            raise _Unsupported("script nesting too deep")
        try:
            prog = Parser(path.read_text(errors="replace")).parse_program()
        except MatlabSyntaxError as e:
            raise _Unsupported(f"cannot parse {path.name}: {e}") from None
        body = [s for s in prog if not isinstance(s, SComment)]
        if body and isinstance(body[0], SFunction):
            # function file: define functions once (at current indentation)
            if key not in self.inlined:
                self.inlined.add(key)
                old = self.file_label
                self.file_label = path.name
                self.emit(f"# --- functions from {path.name} ---", ind)
                for s in prog:
                    if isinstance(s, SFunction):
                        self.functions[s.name] = s
                for s in prog:
                    if isinstance(s, SFunction):
                        self.gen_function(s, ind)
                self.file_label = old
            return True
        self.inlined.add(key)
        old = self.file_label
        old_file = self.current_file
        self.file_label = path.name
        self.current_file = path.resolve()
        self.emit(f"# --- begin script {path.name} ---", ind)
        self.depth += 1
        self.gen_block(prog, ind)
        self.depth -= 1
        self.current_file = old_file
        self.emit(f"# --- end script {path.name} ---", ind)
        self.file_label = old
        self.inlined.discard(key)
        return True

    # commands ---------------------------------------------------------------------------------
    def gen_command(self, st: SCmd, ind: int):
        name, words = st.name, st.words
        if name in _NOOP_CMDS:
            self.emit(f"# {st.src}  (MATLAB display command, no-op){self._cmt(st)}", ind)
            return
        if name in ("clear", "clearvars"):
            self.gen_clear([w for w in words if not w.startswith("-")], ind, st)
            return
        if name == "warning":
            self.emit(f"# {st.src}  (warning settings ignored)", ind)
            return
        if name == "load":
            self.gen_load_stmt([Str(w) for w in words], ind, st, outs=None)
            return
        if name == "disp":
            self.emit(f"disp({' '.join(words)!r})", ind)
            return
        if name == "run":
            self.gen_run(words[0], ind, st)
            return
        raise _Unsupported(f"command '{name}' is not supported")

    def gen_clear(self, names, ind, st):
        if not names or names in (["all"], ["variables"]):
            self.emit(f"# {st.src or 'clear'}  (ignored: would clear the workspace)", ind)
            return
        names = [n.strip("'\"") for n in names]
        self.emit(f"for _name in {tuple(pyname(n) for n in names)!r}:", ind)
        self.emit("globals().pop(_name, None)", ind + 1)
        for n in names:
            self.vars.discard(n)
            self.scalars.discard(n)

    def gen_run(self, fname, ind, st):
        fname = fname.strip("'\"")
        p = None
        for d in self.search_dirs:
            cand = d / (fname if fname.endswith(".m") else fname + ".m")
            if cand.is_file():
                p = cand
                break
        if p is None:
            raise _Unsupported(f"script '{fname}' not found")
        self.inline_mfile(p, ind, st)

    def gen_load_stmt(self, args, ind, st, outs):
        argc = [self.expr(a) for a in args]
        names = None
        if args and isinstance(args[0], Str):
            fn = args[0].value
            names = self._mat_varnames(fn)
            sel = [a.value for a in args[1:] if isinstance(a, Str) and not a.value.startswith("-")]
            if sel:
                names = sel
        if names is None:
            self.dynamic_load = True
        else:
            self.vars.update(names)
        self.emit(f"globals().update(load({', '.join(argc)})){self._cmt(st)}", ind)

    def _mat_varnames(self, fn):
        for d in self.search_dirs:
            for cand in (d / fn, d / (fn + ".mat")):
                if cand.is_file():
                    try:
                        from scipy.io import whosmat
                        return [w[0] for w in whosmat(str(cand))]
                    except Exception:
                        try:
                            import h5py
                            with h5py.File(cand, "r") as f:
                                return [k for k in f.keys() if not k.startswith("#")]
                        except Exception:
                            return None
                    break
        return None

    # expression statements ---------------------------------------------------------------------
    def gen_exprstmt(self, st: SExpr, ind: int):
        e = st.expr
        if isinstance(e, Id):
            name = e.name
            if name in self.vars:
                self.emit(f"# {name}  (display only){self._cmt(st)}", ind)
                return
            if name in _NOOP_CMDS:
                self.emit(f"# {name}  (no-op){self._cmt(st)}", ind)
                return
            if name in ("clear", "clearvars"):
                self.gen_clear([], ind, st)
                return
            if name in self.functions:
                self.emit(f"{pyname(name)}(){self._cmt(st)}", ind)
                return
            p = self.find_mfile(name)
            if p is not None:
                self.inline_mfile(p, ind, st)
                return
            if name in _RUNTIME_NAMES:
                self.emit(f"{name}(){self._cmt(st)}", ind)
                return
            raise _Unsupported(f"unknown script or function '{name}'")
        if isinstance(e, Index) and isinstance(e.base, Id) and not e.brace:
            name = e.base.name
            if name == "load" and name not in self.vars:
                self.gen_load_stmt(e.args, ind, st, None)
                return
            if name in ("clear", "clearvars") and name not in self.vars:
                if all(isinstance(a, Str) for a in e.args):
                    self.gen_clear([a.value for a in e.args], ind, st)
                    return
            if name == "run" and e.args and isinstance(e.args[0], Str):
                self.gen_run(e.args[0].value, ind, st)
                return
            if name == "run" and name not in self.vars and len(e.args) == 1:
                # script name only known at run time: translate + exec into this workspace
                self.dynamic_load = True
                self.emit(f"run({self.expr(e.args[0])}, globals()){self._cmt(st)}", ind)
                return
            if name in _NOOP_CMDS and name not in self.vars:
                self.emit(f"# {st.src}  (no-op){self._cmt(st)}", ind)
                return
            if name in ("warning",) and e.args and isinstance(e.args[0], Str) and \
                    e.args[0].value in ("off", "on"):
                self.emit(f"# {st.src}  (warning settings ignored)", ind)
                return
        code = self.expr(e)
        self.emit(code + self._cmt(st), ind)

    # assignments -----------------------------------------------------------------------------
    def gen_assign(self, st: SAssign, ind: int):
        if len(st.lhs) > 1:
            rhs = self.expr(st.rhs)
            r = st.rhs
            if isinstance(r, Index) and isinstance(r.base, Id) and r.base.name in NARGOUT_FUNCS \
                    and r.base.name not in self.vars:
                rhs = rhs[:-1] + (", " if r.args else "") + f"nargout={len(st.lhs)})"
            if all(isinstance(l, Id) for l in st.lhs):
                for l in st.lhs:
                    self.vars.add(l.name)
                    self.scalars.discard(l.name)
                    self.tmpl[l.name] = UNKNOWN
                names = [pyname(l.name) for l in st.lhs]
                self.emit(f"{', '.join(names)} = {rhs}{self._cmt(st)}", ind)
                return
            self.tmp_counter += 1
            tmp = f"_out{self.tmp_counter}"
            self.emit(f"{tmp} = {rhs}{self._cmt(st)}", ind)
            for k, l in enumerate(st.lhs):
                if isinstance(l, Id) and l.name == "_":
                    continue
                self.assign(l, f"{tmp}[{k}]", UNKNOWN, False, ind, Stmt(line=st.line, src=st.src))
            return
        lhs, rhs = st.lhs[0], st.rhs
        if isinstance(rhs, Index) and isinstance(rhs.base, Id) and rhs.base.name == "load" \
                and "load" not in self.vars:
            pass
        rhs_code = self.expr(rhs)
        st._is_handle = isinstance(rhs, (Anon, Handle))
        rhs_t = self.template_of(rhs)
        rhs_scalar = self.is_scalar(rhs)
        # MATLAB value semantics: copying a struct/array variable must not alias it
        st._structish = False
        st._mlist_subset = False
        if isinstance(rhs, Id) and rhs.name in self.vars and rhs.name not in self.funcvars \
                and rhs.name not in self.scalars:
            rhs_code = f"mcopy({rhs_code})"
            st._structish = rhs.name in self.structvars
            st._mlist_subset = rhs.name in self.mlists
        elif isinstance(rhs, Index) and isinstance(rhs.base, Id) and rhs.base.name in self.mlists:
            if len(rhs.args) == 1 and not self.is_scalar(rhs.args[0]) and \
                    not isinstance(rhs.args[0], Num):
                st._mlist_subset = True
            else:
                rhs_code = f"mcopy({rhs_code})"
                st._structish = True
        elif isinstance(rhs, Index) and isinstance(rhs.base, Id) and rhs.base.name not in self.vars \
                and (rhs.base.name in BEMIO_FUNCS or rhs.base.name == "struct"):
            st._structish = True
        elif isinstance(rhs, Matrix) and rhs.cell is False and not rhs.rows and \
                isinstance(lhs, Id) and False:
            pass
        self.assign(lhs, rhs_code, rhs_t, rhs_scalar, ind, st)

    def assign(self, lhs, rhs_code, rhs_t, rhs_scalar, ind, st):
        cm = self._cmt(st)
        # x = ...
        if isinstance(lhs, Id):
            name = lhs.name
            self.vars.add(name)
            self.mlists.pop(name, None)
            if getattr(st, "_mlist_subset", False):
                self.mlists[name] = UNKNOWN
            if getattr(st, "_structish", False):
                self.structvars.add(name)
            else:
                self.structvars.discard(name)
            if rhs_scalar:
                self.scalars.add(name)
            else:
                self.scalars.discard(name)
            self.tmpl[name] = rhs_t
            if rhs_code.startswith("lambda ") or getattr(st, "_is_handle", False):
                self.funcvars.add(name)
            else:
                self.funcvars.discard(name)
            self.emit(f"{pyname(name)} = {rhs_code}{cm}", ind)
            return
        # body(1) = ... / x(2,3) = ...
        if isinstance(lhs, Index) and isinstance(lhs.base, Id):
            name = lhs.base.name
            if lhs.brace:
                if name not in self.vars:
                    self.hoist(f"{pyname(name)} = []", ind)
                    self.vars.add(name)
                if len(lhs.args) != 1:
                    raise _Unsupported("multi-dimensional cell assignment")
                idx = self.expr(lhs.args[0])
                self.emit(f"{pyname(name)} = msetcell({pyname(name)}, {idx}, {rhs_code}){cm}", ind)
                return
            is_ctor = rhs_t is not UNKNOWN and rhs_t is not None and not isinstance(rhs_t, (np.ndarray, float, int, str))
            structish = getattr(st, "_structish", False)
            if name in self.mlists or (name not in self.vars and (is_ctor or structish or
                                                                  name in WECSIM_CONTAINERS)):
                if name not in self.mlists:
                    self.mlists[name] = rhs_t
                    self.vars.add(name)
                    self.hoist(f"{pyname(name)} = MList()", ind)
                elif rhs_t is not UNKNOWN:
                    self.mlists[name] = rhs_t
                if len(lhs.args) != 1:
                    raise _Unsupported("multi-dimensional object array")
                self.emit(f"{pyname(name)}[{self.expr(lhs.args[0])}] = {rhs_code}{cm}", ind)
                return
            # numeric array element assignment
            if name not in self.vars:
                self.vars.add(name)
                if self.compound_depth:
                    self.hoist(f"{pyname(name)} = None", ind)
                    cur = pyname(name)
                else:
                    cur = "None"
            else:
                cur = pyname(name)
            t = self.tmpl.get(name, UNKNOWN)
            direct = self._direct_index(t, lhs.args)
            if direct is not None and cur != "None":
                self.emit(f"{pyname(name)}[{direct}] = {rhs_code}{cm}", ind)
            else:
                self.emit(f"{pyname(name)} = msetindex({cur}, {self.index_tuple(lhs.args, cur)}, {rhs_code}){cm}", ind)
            self.tmpl[name] = UNKNOWN
            self.scalars.discard(name)
            return
        # field assignment (possibly followed by index)
        if isinstance(lhs, Index):
            # a.b(3) = v  -> a.b = msetindex(a.b, 3, v)   or direct when the template allows it
            t = self.template_of(lhs.base)
            direct = self._direct_index(t, lhs.args)
            if lhs.brace:
                raise _Unsupported("cell element assignment in a struct field")
            if direct is not None:
                self.emit(f"{self.expr(lhs.base)}[{direct}] = {rhs_code}{cm}", ind)
                return
            try:
                cur = self.expr(lhs.base)
            except _Unsupported:
                cur = "None"
            code = f"msetindex({cur}, {self.index_tuple(lhs.args, cur)}, {rhs_code})"
            self.assign(lhs.base, code, UNKNOWN, False, ind, st)
            return
        if isinstance(lhs, Field):
            chain = []
            node = lhs
            dyn_parts = []
            while isinstance(node, Field):
                chain.append(node.name)
                dyn_parts.append(repr(node.name) if node.name is not None else f"str({self.expr(node.dyn)})")
                node = node.base
            chain.reverse()
            dyn_parts.reverse()
            root = node
            if any(c is None for c in chain):
                if isinstance(root, Id) and root.name in self.mlists:
                    root = Index(root, [Num("1")])
                if isinstance(root, Id) and root.name not in self.vars:
                    self.hoist(f"{pyname(root.name)} = MStruct()", ind)
                    self.vars.add(root.name)
                    self.structvars.add(root.name)
                path = dyn_parts[0] if len(dyn_parts) == 1 else "'.'.join([" + ", ".join(dyn_parts) + "])"
                self.emit(f"setfield({self.expr(root)}, {path}, {rhs_code}){cm}", ind)
                return
            if isinstance(root, Id) and root.name in self.mlists:
                root = Index(root, [Num("1")])
            # create the root struct if needed
            if isinstance(root, Id) and root.name not in self.vars and root.name not in self.mlists:
                self.hoist(f"{pyname(root.name)} = MStruct()", ind)
                self.vars.add(root.name)
                self.structvars.add(root.name)
                self.tmpl[root.name] = MStruct()
            elif isinstance(root, Index) and isinstance(root.base, Id) and \
                    root.base.name not in self.vars and root.base.name not in self.mlists:
                self.hoist(f"{pyname(root.base.name)} = MList(factory=MStruct)", ind)
                self.vars.add(root.base.name)
                self.mlists[root.base.name] = MStruct()
            base_code = self.expr(root)
            t = self.template_of(root)
            code = base_code
            for k, f in enumerate(chain):
                last = k == len(chain) - 1
                if t is UNKNOWN or t is None or isinstance(t, (np.ndarray, int, float, str)):
                    path = ".".join(chain[k:])
                    self.emit(f"setfield({code}, {path!r}, {rhs_code}){cm}", ind)
                    self._record_struct(root, chain, rhs_t, rhs_scalar)
                    return
                if isinstance(t, MStruct):
                    nxt = t.get(f, UNKNOWN)
                    if last:
                        code = f"{code}.{f}"
                    elif nxt is UNKNOWN:
                        self.emit(f"setfield({code}, {'.'.join(chain[k:])!r}, {rhs_code}){cm}", ind)
                        self._record_struct(root, chain, rhs_t, rhs_scalar)
                        return
                    else:
                        code = f"{code}.{f}"
                elif isinstance(t, dict):
                    nxt = t.get(f, UNKNOWN)
                    code = f"{code}[{f!r}]"
                    if not last and nxt is UNKNOWN:
                        # existing dict without this key: create nested dict
                        self.emit(f"setfield({code[:code.rfind('[')]}, {'.'.join(chain[k:])!r}, {rhs_code}){cm}", ind)
                        return
                else:
                    nxt = getattr(t, f, UNKNOWN)
                    if not last and (nxt is UNKNOWN or nxt is None):
                        self.emit(f"setfield({code}, {'.'.join(chain[k:])!r}, {rhs_code}){cm}", ind)
                        self._record_struct(root, chain, rhs_t, rhs_scalar)
                        return
                    code = f"{code}.{f}"
                t = nxt
            self.emit(f"{code} = {rhs_code}{cm}", ind)
            self._record_struct(root, chain, rhs_t, rhs_scalar)
            return
        raise _Unsupported("unsupported assignment target")

    def _record_struct(self, root, chain, rhs_t, rhs_scalar):
        """Track fields assigned on MStruct variables so later reads use attribute syntax."""
        t = self.template_of(root)
        if not isinstance(t, MStruct):
            return
        for f in chain[:-1]:
            nxt = t.get(f)
            if not isinstance(nxt, MStruct):
                nxt = MStruct()
                t[f] = nxt
            t = nxt
        t[chain[-1]] = _SCALAR if rhs_scalar else (rhs_t if rhs_t is not None else UNKNOWN)

    def _direct_index(self, t, args):
        """Return a 0-based numpy index string if all indices are literal ints within the
        template array shape, else None."""
        if not isinstance(t, np.ndarray) or len(args) != t.ndim:
            return None
        out = []
        for a, n in zip(args, t.shape):
            if isinstance(a, Num) and re.fullmatch(r"\d+", a.text) and 1 <= int(a.text) <= n:
                out.append(str(int(a.text) - 1))
            elif isinstance(a, Colon):
                out.append(":")
            elif isinstance(a, Range) and a.step is None and all(
                    isinstance(x, Num) and re.fullmatch(r"\d+", x.text) for x in (a.start, a.stop)) \
                    and 1 <= int(a.start.text) <= int(a.stop.text) <= n:
                out.append(f"{int(a.start.text) - 1}:{a.stop.text}")
            else:
                return None
        return ", ".join(out)

    def index_tuple(self, args, arr="None"):
        parts = []
        nd = len(args)
        for k, a in enumerate(args):
            if isinstance(a, Colon):
                parts.append("':'")
            else:
                parts.append(self._raw_idx(a, arr, k, nd))
        return "(" + ", ".join(parts) + ("," if len(parts) == 1 else "") + ")"

    # templates / types ------------------------------------------------------------------------
    def template_of(self, e):
        if isinstance(e, _Paren):
            return self.template_of(e.a)
        if isinstance(e, Id):
            if e.name in self.mlists:
                return UNKNOWN
            return self.tmpl.get(e.name, UNKNOWN)
        if isinstance(e, Index):
            if isinstance(e.base, Id):
                n = e.base.name
                if n in self.mlists:
                    return self.mlists[n]
                if n in CONSTRUCTORS and n not in self.vars:
                    return self.templates.get(n, UNKNOWN)
                if n == "struct" and n not in self.vars:
                    return MStruct()
                if n in ("zeros", "ones", "eye") and n not in self.vars:
                    return UNKNOWN
            return UNKNOWN
        if isinstance(e, Field):
            t = self.template_of(e.base)
            if t is UNKNOWN or e.name is None:
                return UNKNOWN
            if isinstance(t, dict):
                return t.get(e.name, UNKNOWN)
            v = getattr(t, e.name, UNKNOWN)
            return UNKNOWN if v is None else v
        if isinstance(e, Num):
            return _SCALAR
        if isinstance(e, Str):
            return e.value
        return UNKNOWN

    def is_scalar(self, e) -> bool:
        if isinstance(e, Num):
            return True
        if isinstance(e, _Paren):
            return self.is_scalar(e.a)
        if isinstance(e, Id):
            return e.name in self.scalars or (e.name in _CONSTS and e.name not in self.vars)
        if isinstance(e, Un):
            return self.is_scalar(e.a)
        if isinstance(e, Post):
            return self.is_scalar(e.a)
        if isinstance(e, Bin):
            if e.op in ("==", "~=", "<", "<=", ">", ">=", "&&", "||", "&", "|"):
                return self.is_scalar(e.a) and self.is_scalar(e.b)
            return self.is_scalar(e.a) and self.is_scalar(e.b)
        if isinstance(e, Field):
            t = self.template_of(e)
            return isinstance(t, (int, float)) and not isinstance(t, bool)
        if isinstance(e, Index) and isinstance(e.base, Id) and e.base.name in _SCALAR_FUNCS \
                and e.base.name not in self.vars:
            return e.base.name in ("length", "numel") or all(self.is_scalar(a) for a in e.args)
        if isinstance(e, Index) and isinstance(e.base, Id) and e.base.name == "size" \
                and len(e.args) == 2:
            return True
        return False

    # expressions --------------------------------------------------------------------------
    def cond(self, e):
        return self.expr(e)

    def for_iter(self, e):
        if isinstance(e, Range) and e.step is None and all(
                isinstance(x, Num) and re.fullmatch(r"\d+", x.text) for x in (e.start, e.stop)):
            return f"range({e.start.text}, {int(e.stop.text) + 1})"
        if isinstance(e, Range) and e.step is None and isinstance(e.start, Num) and \
                re.fullmatch(r"\d+", e.start.text) and self.is_scalar(e.stop):
            return f"range({e.start.text}, int({self.ex(e.stop, P_ADD)}) + 1)"
        code = self.expr(e)
        return code

    def expr(self, e) -> str:
        return self.ex(e, 0)

    def ex(self, e, ctx_prec) -> str:
        code, prec = self._ex(e)
        if prec < ctx_prec:
            return f"({code})"
        return code

    def _ex(self, e):  # -> (code, precedence)
        if isinstance(e, Num):
            return _num_code(e.text), P_ATOM
        if isinstance(e, Str):
            return repr(e.value), P_ATOM
        if isinstance(e, _Paren):
            c, _ = self._ex(e.a)
            return f"({c})", P_ATOM
        if isinstance(e, Id):
            n = e.name
            if n in self.vars or n in self.mlists:
                return pyname(n), P_ATOM
            if n == "mfilename":
                return repr(self.current_file.stem if self.current_file else "script"), P_ATOM
            if n in _ZERO_ARG_FUNCS and n not in _CONSTS:
                return f"{n}()", P_ATOM
            if n in self.functions:
                return f"{pyname(n)}()", P_ATOM
            if n in _RUNTIME_NAMES:
                if callable(getattr(mlab, n, None)) and n not in CONSTRUCTORS and n not in ("i", "j"):
                    return f"{n}()", P_ATOM
                return n, P_ATOM
            p = self.find_mfile(n)
            if p is not None:
                self.inline_function_file(p)
                return f"{pyname(n)}()", P_ATOM
            return pyname(n), P_ATOM
        if isinstance(e, End):
            raise _Unsupported("'end' outside of an index")
        if isinstance(e, Colon):
            return "':'", P_ATOM
        if isinstance(e, Range):
            a = self.expr(e.start)
            b = self.expr(e.stop)
            if e.step is None:
                return f"colon({a}, {b})", P_ATOM
            return f"colon({a}, {self.expr(e.step)}, {b})", P_ATOM
        if isinstance(e, Un):
            if e.op == "-":
                return f"-{self.ex(e.a, P_UNARY)}", P_UNARY
            if e.op == "+":
                return self._ex(e.a)
            if self._is_logical(e.a):
                return f"not {self.ex(e.a, P_NOT)}", P_NOT
            return f"mnot({self.expr(e.a)})", P_ATOM
        if isinstance(e, Post):
            if self.is_scalar(e.a):
                return self._ex(e.a)
            fn = "ctranspose" if e.op == "'" else "transpose"
            return f"{fn}({self.expr(e.a)})", P_ATOM
        if isinstance(e, Bin):
            return self._bin(e)
        if isinstance(e, Matrix):
            return self._matrix(e)
        if isinstance(e, Anon):
            saved = set(self.vars)
            self.vars.update(e.params)
            body = self.expr(e.body)
            self.vars = saved
            return f"lambda {', '.join(pyname(p) for p in e.params)}: {body}", P_LAMBDA
        if isinstance(e, Handle):
            return pyname(e.name), P_ATOM
        if isinstance(e, Field):
            return self._field(e)
        if isinstance(e, Index):
            return self._index(e)
        raise _Unsupported(f"expression {type(e).__name__}")

    def _is_logical(self, e):
        return isinstance(e, Bin) and e.op in ("==", "~=", "<", "<=", ">", ">=", "&&", "||") or \
            (isinstance(e, Un) and e.op == "~") or (isinstance(e, _Paren) and self._is_logical(e.a))

    def _bin(self, e: Bin):
        op = e.op
        A, B = e.a, e.b
        if op in ("+", "-"):
            return f"{self.ex(A, P_ADD)} {op} {self.ex(B, P_ADD + 1)}", P_ADD
        if op in (".*",):
            return f"{self.ex(A, P_MUL)} * {self.ex(B, P_MUL + 1)}", P_MUL
        if op == "./":
            return f"{self.ex(A, P_MUL)} / {self.ex(B, P_MUL + 1)}", P_MUL
        if op == ".\\":
            return f"{self.ex(B, P_MUL)} / {self.ex(A, P_MUL + 1)}", P_MUL
        if op == "*":
            if self.is_scalar(A) or self.is_scalar(B):
                return f"{self.ex(A, P_MUL)} * {self.ex(B, P_MUL + 1)}", P_MUL
            return f"mtimes({self.expr(A)}, {self.expr(B)})", P_ATOM
        if op == "/":
            if self.is_scalar(B):
                return f"{self.ex(A, P_MUL)} / {self.ex(B, P_MUL + 1)}", P_MUL
            return f"mrdivide({self.expr(A)}, {self.expr(B)})", P_ATOM
        if op == "\\":
            return f"mldivide({self.expr(A)}, {self.expr(B)})", P_ATOM
        if op == ".^":
            return f"{self.ex(A, P_POW + 1)} ** {self.ex(B, P_UNARY)}", P_POW
        if op == "^":
            if self.is_scalar(A):
                return f"{self.ex(A, P_POW + 1)} ** {self.ex(B, P_UNARY)}", P_POW
            return f"mpower({self.expr(A)}, {self.expr(B)})", P_ATOM
        cmp = {"==": "==", "~=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
        if op in cmp:
            return f"{self.ex(A, P_BOR)} {cmp[op]} {self.ex(B, P_BOR)}", P_CMP
        if op == "&&":
            return f"{self.ex(A, P_AND)} and {self.ex(B, P_AND + 1)}", P_AND
        if op == "||":
            return f"{self.ex(A, P_OR)} or {self.ex(B, P_OR + 1)}", P_OR
        if op == "&":
            return f"{self.ex(A, P_BAND + 1)} & {self.ex(B, P_BAND + 1)}", P_BAND
        if op == "|":
            return f"{self.ex(A, P_BOR + 1)} | {self.ex(B, P_BOR + 1)}", P_BOR
        raise _Unsupported(f"operator {op}")

    def _matrix(self, e: Matrix):
        if e.cell:
            rows = [[self.expr(x) for x in r] for r in e.rows]
            if len(rows) == 0:
                return "[]", P_ATOM
            if len(rows) == 1:
                return "[" + ", ".join(rows[0]) + "]", P_ATOM
            if all(len(r) == 1 for r in rows):
                return "[" + ", ".join(r[0] for r in rows) + "]", P_ATOM
            return "[" + ", ".join("[" + ", ".join(r) + "]" for r in rows) + "]", P_ATOM
        if not e.rows:
            return "mat([])", P_ATOM
        # string concatenation
        if len(e.rows) == 1 and any(isinstance(x, Str) for x in e.rows[0]):
            parts = [self.ex(x, P_ADD + 1) if isinstance(x, Str) else f"str({self.expr(x)})"
                     if not self._is_stringish(x) else self.ex(x, P_ADD + 1) for x in e.rows[0]]
            return " + ".join(parts), (P_ADD if len(parts) > 1 else P_ATOM)
        rows = [[self.expr(x) for x in r] for r in e.rows]
        if len(rows) == 1:
            return "mat([" + ", ".join(rows[0]) + "])", P_ATOM
        return "mat([" + ", ".join("[" + ", ".join(r) + "]" for r in rows) + "])", P_ATOM

    def _is_stringish(self, x):
        if isinstance(x, Str):
            return True
        if isinstance(x, Index) and isinstance(x.base, Id) and x.base.name in (
                "num2str", "sprintf", "strcat", "fullfile", "upper", "lower", "pwd"):
            return True
        t = self.template_of(x)
        return isinstance(t, str)

    def _field(self, e: Field):
        # collect chain
        chain = []
        node = e
        while isinstance(node, Field):
            chain.append(node)
            node = node.base
        chain.reverse()
        if isinstance(node, Id) and node.name in self.mlists:
            node = Index(node, [Num("1")])  # MATLAB: body.x == body(1).x for a 1x1 array
        code, _ = self._ex(node)
        t = self.template_of(node)
        unknown_path: list[str] = []
        for f in chain:
            if f.name is None:
                if unknown_path:
                    code = f"getfield({code}, {'.'.join(unknown_path)!r})"
                    unknown_path = []
                code = f"getfield({code}, {self.expr(f.dyn)})"
                t = UNKNOWN
                continue
            if unknown_path or t is UNKNOWN or t is None or isinstance(t, (np.ndarray, int, float, str)):
                if isinstance(t, MStruct):
                    pass
                unknown_path.append(f.name)
                t = UNKNOWN
                continue
            if isinstance(t, MStruct):
                code = f"{code}.{f.name}"
                t = t.get(f.name, UNKNOWN)
                if t is UNKNOWN:
                    # MStruct supports attribute access at runtime: keep attribute syntax if the
                    # next level is reached through an MStruct created by setfield
                    t = MStruct() if False else UNKNOWN
            elif isinstance(t, dict):
                code = f"{code}[{f.name!r}]"
                t = t.get(f.name, UNKNOWN)
            else:
                code = f"{code}.{f.name}"
                v = getattr(t, f.name, UNKNOWN)
                t = UNKNOWN if v is None else v
        if unknown_path:
            code = f"getfield({code}, {'.'.join(unknown_path)!r})"
        return code, P_ATOM

    def inline_function_file(self, p: Path):
        key = str(p.resolve())
        if key in self.inlined:
            return
        try:
            prog = Parser(p.read_text(errors="replace")).parse_program()
        except MatlabSyntaxError as ex:
            raise _Unsupported(f"cannot parse {p.name}: {ex}") from None
        body = [s for s in prog if not isinstance(s, SComment)]
        if not (body and isinstance(body[0], SFunction)):
            raise _Unsupported(f"{p.name} is a script, not a function")
        self.inlined.add(key)
        saved_lines = self.lines
        self.lines = []
        for s in prog:
            if isinstance(s, SFunction):
                self.functions[s.name] = s
        old = self.file_label
        self.file_label = p.name
        self.emit(f"# --- functions from {p.name} ---", 0)
        for s in prog:
            if isinstance(s, SFunction):
                self.gen_function(s, 0)
        self.file_label = old
        self.header_defs.extend(self.lines)
        self.lines = saved_lines

    def _index(self, e: Index):
        base = e.base
        if isinstance(base, Id):
            n = base.name
            if n == "exist" and n not in self.vars and e.args and isinstance(e.args[0], Str) and \
                    len(e.args) == 2 and isinstance(e.args[1], Str) and e.args[1].value == "var":
                return f"({e.args[0].value!r} in globals())", P_ATOM
            if n == "mfilename" and n not in self.vars:
                if self.current_file is None:
                    return "'script'", P_ATOM
                full = e.args and isinstance(e.args[0], Str) and e.args[0].value == "fullpath"
                return repr(str(self.current_file.with_suffix("")) if full else self.current_file.stem), P_ATOM
            if e.brace:
                if len(e.args) != 1:
                    raise _Unsupported("multi-dimensional cell indexing")
                return f"{pyname(n)}[{self.idx0(e.args[0], pyname(n), 0, 1)}]", P_ATOM
            if n in self.mlists:
                if len(e.args) != 1:
                    raise _Unsupported("multi-dimensional object array indexing")
                return f"{pyname(n)}[{self.expr(e.args[0])}]", P_ATOM
            if n in self.funcvars:
                return f"{pyname(n)}({', '.join(self.expr(a) for a in e.args)})", P_ATOM
            if n in self.vars:
                return self._array_index(pyname(n), e.args), P_ATOM
            if n in ("NaN", "nan", "Inf", "inf", "true", "false") and n not in self.vars:
                args = ", ".join(self.expr(a) for a in e.args)
                return f"mfull({n}{', ' if args else ''}{args})", P_ATOM
            if n == "cableClass" and n not in self.vars:
                args = [self.expr(e.args[0])]
                for a in e.args[1:]:
                    if isinstance(a, Str):
                        try:
                            args.append(self.expr(Parser(a.value).parse_expr()))
                            continue
                        except (MatlabSyntaxError, _Unsupported):
                            pass
                    args.append(self.expr(a))
                return f"cableClass({', '.join(args)})", P_ATOM
            # function call
            if n in self.functions or n in _RUNTIME_NAMES:
                args = ", ".join(self.expr(a) for a in e.args)
                return f"{pyname(n)}({args})", P_ATOM
            p = self.find_mfile(n)
            if p is not None:
                self.inline_function_file(p)
                args = ", ".join(self.expr(a) for a in e.args)
                return f"{pyname(n)}({args})", P_ATOM
            if self.dynamic_load:
                return self._array_index(pyname(n), e.args), P_ATOM
            raise _Unsupported(f"unknown function '{n}'")
        # indexing into the result of a field access / expression
        bcode = self.ex(base, P_ATOM)
        if e.brace:
            if len(e.args) != 1:
                raise _Unsupported("multi-dimensional cell indexing")
            return f"{bcode}[{self.idx0(e.args[0], bcode, 0, 1)}]", P_ATOM
        if isinstance(base, Field) or isinstance(base, Index):
            return self._array_index(bcode, e.args), P_ATOM
        raise _Unsupported("indexing into a temporary expression")

    def _raw_idx(self, a, arr, dim, nd):
        """1-based index expression (``end`` -> msize_end) for mindex/msetindex."""
        if isinstance(a, Colon):
            return "':'"
        if not _contains_end(a):
            return self.expr(a)
        endv = f"msize_end({arr})" if nd == 1 else f"msize_end({arr}, {dim}, {nd})"
        saved = self.vars
        self.vars = set(saved) | {"__END__"}
        code = self.expr(_replace_end(a, Id("__END__")))
        self.vars = saved
        return code.replace("__END__", endv)

    def _array_index(self, code, args):
        if not args:
            return code
        nd = len(args)
        if nd >= 3 or (nd == 2 and isinstance(args[0], Colon) and not isinstance(args[1], Colon)
                       and not isinstance(args[1], Range)):
            return f"mindex({code}, {', '.join(self._raw_idx(a, code, k, nd) for k, a in enumerate(args))})"
        if nd == 1:
            a = args[0]
            simple = isinstance(a, (Colon, End, Range, Num)) or self.is_scalar(a) or _contains_end(a)
            if not simple:
                return f"mindex({code}, {self.expr(a)})"
        parts = [self.idx0(a, code, k, nd) for k, a in enumerate(args)]
        return f"{code}[{', '.join(parts)}]"

    def idx0(self, a, arr, dim, nd):
        """MATLAB 1-based index expression -> python 0-based index/slice text."""
        if isinstance(a, Colon):
            return ":"
        if isinstance(a, Num) and re.fullmatch(r"\d+", a.text):
            return str(int(a.text) - 1)
        if isinstance(a, End):
            return "-1"
        if isinstance(a, Bin) and a.op == "-" and isinstance(a.a, End) and isinstance(a.b, Num) \
                and re.fullmatch(r"\d+", a.b.text):
            return str(-(int(a.b.text) + 1))
        if isinstance(a, Range):
            if a.step is None or (isinstance(a.step, Num) and re.fullmatch(r"\d+", a.step.text)):
                start = self.idx0(a.start, arr, dim, nd)
                if isinstance(a.stop, End):
                    stop = ""
                elif isinstance(a.stop, Num) and re.fullmatch(r"\d+", a.stop.text):
                    stop = a.stop.text
                else:
                    stop = f"int({self._end_sub(a.stop, arr, dim, nd)})"
                step = "" if a.step is None or a.step.text == "1" else f":{a.step.text}"
                if start == "0":
                    start = ""
                return f"{start}:{stop}{step}"
            return f"{self._end_sub(a, arr, dim, nd)} - 1"
        sub = self._end_sub(a, arr, dim, nd)
        if self.is_scalar(a) or _contains_end(a):
            return f"int({sub}) - 1" if not isinstance(a, Num) else f"{sub} - 1"
        return f"np.asarray({sub}, dtype=int) - 1"

    def _end_sub(self, a, arr, dim, nd):
        if not _contains_end(a):
            return self.expr(a)
        endv = f"np.size({arr})" if nd == 1 else f"np.shape({arr})[{dim}]"
        saved = self.vars
        self.vars = set(saved) | {"__END__"}
        code = self.expr(_replace_end(a, Id("__END__")))
        self.vars = saved
        return code.replace("__END__", endv)


def _contains_end(a) -> bool:
    if isinstance(a, End):
        return True
    if isinstance(a, Node):
        for v in vars(a).values():
            if isinstance(v, Node) and not isinstance(v, Index) and _contains_end(v):
                return True
            if isinstance(v, list):
                for x in v:
                    if isinstance(x, Node) and not isinstance(x, Index) and _contains_end(x):
                        return True
    return False


def _replace_end(a, rep):
    if isinstance(a, End):
        return rep
    if isinstance(a, Node) and not isinstance(a, Index):
        kw = {}
        for k, v in vars(a).items():
            if isinstance(v, Node):
                kw[k] = _replace_end(v, rep)
            elif isinstance(v, list):
                kw[k] = [_replace_end(x, rep) if isinstance(x, Node) else x for x in v]
            else:
                kw[k] = v
        return type(a)(**kw)
    return a


# =============================================================================================
# Public API
# =============================================================================================
HEADER = """\
# Python translation of {src} (generated by wecsim.io.matlab_input; MATLAB 1-based object
# arrays body/pto/constraint/... are MList containers: body(1) -> body[1]).
from wecsim.io.mlab import *  # noqa: F401,F403  MATLAB shims (MList, MStruct, mat, colon, ...)
from wecsim.io.classes import *  # noqa: F401,F403  simulationClass, bodyClass, waveClass, ...
from wecsim.io.bemio_compat import *  # noqa: F401,F403  readWAMIT, radiationIRF, writeBEMIOH5, ...
"""


def translate(source, *, search_dirs=None, label=None, predefined=(), namespace=None) -> Translation:
    """Translate MATLAB source (a path or a string of code) to Python.

    ``search_dirs`` are searched for scripts/functions/.mat files referenced by the input file
    (defaults to the file's directory)."""
    path = None
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source
                                    and source.endswith(".m") and os.path.isfile(source)):
        path = Path(source)
        text = path.read_text(errors="replace")
        if search_dirs is None:
            search_dirs = [path.parent]
        label = label or path.name
    else:
        text = str(source)
    label = label or "<string>"
    gen = CodeGen(search_dirs or [], file_label=label)
    gen.current_file = path.resolve() if path else None
    gen.vars.update(predefined)
    for k, v in (namespace or {}).items():
        if k.startswith("__"):
            continue
        gen.vars.add(k)
        if isinstance(v, MList):
            gen.mlists[k] = UNKNOWN
        elif callable(v) and not isinstance(v, type):
            gen.funcvars.add(k)
    try:
        prog = Parser(text).parse_program()
    except MatlabSyntaxError as e:
        gen.issues.append(Issue(getattr(e, "line", 0) or 0, "<file>", f"tokenizer error ({e})", label))
        code = HEADER.format(src=label) + f"\nunsupported({label!r}, {str(e)!r})\n"
        return Translation(code, gen.issues, str(path) if path else None)
    gen.gen_block(prog, 0)
    body = "\n".join(gen.lines)
    pre = "\n".join(gen.header_defs)
    code = HEADER.format(src=label) + ("\n" + pre + "\n" if pre else "") + "\n" + body + "\n"
    return Translation(code, gen.issues, str(path) if path else None, sorted(gen.vars))


def translate_input_file(path, strict: bool = False) -> str:
    """Translate a ``wecSimInputFile.m`` to a readable Python script (returned as a string).

    With ``strict=True`` a :class:`MatlabTranslationError` listing every untranslatable statement
    is raised; otherwise those statements become ``unsupported(...)`` calls with TODO comments."""
    tr = translate(Path(path))
    if strict and tr.issues:
        raise MatlabTranslationError("could not translate:\n" + "\n".join(str(i) for i in tr.issues))
    return tr.code


def run_matlab_script(path, namespace: dict | None = None, cwd=None, *, strict: bool = True,
                      h5_dir=None, plot: bool = False) -> dict:
    """Translate and execute a MATLAB script (e.g. ``hydroData/bemio.m``).

    Runs with the working directory set to ``cwd`` (default: the script's directory), like
    ``run(script)`` in MATLAB, and returns the resulting workspace (a dict; pass ``namespace``
    to pre-define variables). ``h5_dir`` redirects ``writeBEMIOH5`` output; ``plot=True`` enables
    ``plotBEMIO``. Raises :class:`~wecsim.io.mlab.UnsupportedMatlab` for untranslatable
    statements when ``strict`` (default)."""
    from . import bemio_compat

    path = Path(path).resolve()
    cwd = Path(cwd).resolve() if cwd is not None else path.parent
    ns = dict(namespace or {})
    tr = translate(path, search_dirs=[path.parent, cwd], namespace=ns)
    ns.setdefault("__name__", "__matlab_script__")
    saved = (mlab.STRICT["value"], bemio_compat.H5_OUTPUT_DIR["value"], bemio_compat.PLOT["value"])
    mlab.STRICT["value"] = strict
    bemio_compat.H5_OUTPUT_DIR["value"] = str(Path(h5_dir).resolve()) if h5_dir is not None else None
    bemio_compat.PLOT["value"] = plot
    old = os.getcwd()
    try:
        os.chdir(cwd)
        exec(compile(tr.code, str(path) + ".py", "exec"), ns)
    finally:
        os.chdir(old)
        mlab.STRICT["value"], bemio_compat.H5_OUTPUT_DIR["value"], bemio_compat.PLOT["value"] = saved
    ns["__translation__"] = tr
    return ns


# ---------------------------------------------------------------------------------------------
def _parse_objref(s):
    m = re.fullmatch(r"\s*([A-Za-z]\w*)\s*\(\s*(\d+)\s*\)\s*", s or "")
    if not m:
        return None
    return m.group(1), int(m.group(2))


def _resolve_path(v, case_dir: Path):
    if not isinstance(v, (str, os.PathLike)):
        return v
    s = str(v)
    if s in ("", "NONE", "NOT DEFINED") or "*" in s or os.path.isabs(s):
        return v
    return str((case_dir / s).resolve()) if not s.startswith("~") else os.path.expanduser(s)


def _resolve_files(obj, case_dir: Path):
    for f in FILE_FIELDS:
        if f == "outputDir":
            continue
        if isinstance(obj, dict):
            if f in obj:
                obj[f] = _resolve_list(obj[f], case_dir)
        elif hasattr(obj, f):
            try:
                setattr(obj, f, _resolve_list(getattr(obj, f), case_dir))
            except AttributeError:
                pass


def _resolve_list(v, case_dir):
    if isinstance(v, (list, tuple)):
        return type(v)(_resolve_path(x, case_dir) for x in v)
    return _resolve_path(v, case_dir)


def apply_slx_topology(model, objects: dict, warn: list | None = None):
    """Set ``.type/.base/.follower`` of constraint/pto/mooring/cable objects from a parsed
    :class:`~wecsim.io.slx.SlxModel`. Body references become 1-based body numbers, the world is
    ``'world'``; a connection to another connector (chained joints, cables) is kept as its
    WEC-Sim name (e.g. ``'constraint(2)'``)."""
    warn = warn if warn is not None else []

    def conv(ref):
        if ref is None or ref == "world":
            return ref
        r = _parse_objref(ref)
        if r and r[0] == "body":
            return r[1]
        return ref

    seen = set()
    for c in model.connections:
        if c.object is None:
            continue
        r = _parse_objref(c.object)
        if r is None:
            warn.append(f"{c.block}: cannot interpret mask value {c.object!r}")
            continue
        kind, k = r
        lst = objects.get(kind)
        obj = None
        if lst is not None and 1 <= k <= len(lst):
            obj = lst[k - 1]
        if obj is None:
            warn.append(f"{c.object} ({c.type}) is in the Simulink model but not defined in the "
                        "input file")
            continue
        seen.add((kind, k))
        try:
            obj.type = c.type
            if kind == "cable":
                # cableClass keeps base/follower as structs of the attached constraints
                continue
            if kind != "mooring" or c.base is not None:
                obj.base = conv(c.base) if c.base is not None else getattr(obj, "base", None)
            obj.follower = conv(c.follower)
        except AttributeError:
            pass
    for kind in ("constraint", "pto", "mooring", "cable"):
        for k, obj in enumerate(objects.get(kind) or [], 1):
            if obj is not None and (kind, k) not in seen:
                warn.append(f"{kind}({k}) is defined in the input file but has no block in the "
                            "Simulink model")
    return warn


def load_wecsim_case(case_dir, input_file: str = "wecSimInputFile.m", slx=None, *,
                     strict: bool = True, apply_topology: bool = True,
                     variables: dict | None = None, generate_h5: bool = True) -> dict:
    """Translate and execute a WEC-Sim input file, returning the WEC-Sim objects.

    Returns ``dict(simu, waves, body, constraint, pto, mooring, cable, ptoSim, mcr, slx,
    warnings, namespace, code, issues)`` where ``body``/``pto``/... are plain 0-based Python
    lists (``case['body'][0]`` is MATLAB ``body(1)``). Relative file names (h5File,
    geometryFile, simMechanicsFile, moorDynInputFile, ...) are resolved against ``case_dir``.
    The Simulink model (``slx`` or ``simu.simMechanicsFile``) is parsed with
    :func:`wecsim.io.slx.read_slx` and each constraint/pto/mooring/cable gets
    ``.type/.base/.follower`` from it.

    ``strict=False`` turns untranslatable statements into warnings instead of errors.
    ``variables`` pre-defines workspace variables the input file expects (e.g. set by a driver
    script before ``wecSim`` is called, like ``enable_convolution`` in Radiation_Force_Options).
    ``generate_h5`` (default True): when a referenced BEMIO ``.h5`` file is missing and a
    ``bemio*.m`` script sits next to it, run that script first (see
    :func:`wecsim.io.hydro_gen.generate_hydro_data`).
    """
    from .slx import read_slx

    case_dir = Path(case_dir).resolve()
    inp = case_dir / input_file
    variables = dict(variables or {})
    gen_runs = []
    if generate_h5:
        from .hydro_gen import generate_hydro_data
        gen_runs = generate_hydro_data(case_dir)
    tr = translate(inp, search_dirs=[case_dir], namespace=variables)
    ns: dict = {"__name__": "__wecsim_input__", **variables}
    old_strict = mlab.STRICT["value"]
    mlab.STRICT["value"] = strict
    cwd = os.getcwd()
    caught: list = []
    try:
        os.chdir(case_dir)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            exec(compile(tr.code, str(inp) + ".py", "exec"), ns)
        caught = [str(x.message) for x in w]
    finally:
        os.chdir(cwd)
        mlab.STRICT["value"] = old_strict

    def as_list(v):
        if v is None:
            return []
        if isinstance(v, list):
            return list(v)
        return [v]

    out = {
        "simu": ns.get("simu"),
        "waves": ns.get("waves"),
        "body": as_list(ns.get("body")),
        "constraint": as_list(ns.get("constraint")),
        "pto": as_list(ns.get("pto")),
        "mooring": as_list(ns.get("mooring")),
        "cable": as_list(ns.get("cable")),
        "ptoSim": as_list(ns.get("ptoSim")),
        "windTurbine": as_list(ns.get("windTurbine")),
        "mcr": ns.get("mcr"),
    }
    warn = list(caught) + [str(i) for i in tr.issues]
    for key in ("simu", "waves"):
        if out[key] is not None:
            _resolve_files(out[key], case_dir)
    for key in ("body", "mooring", "cable", "ptoSim"):
        for o in out[key]:
            if o is not None:
                _resolve_files(o, case_dir)
    if generate_h5:
        from .hydro_gen import generate_hydro_data
        dirs = set()
        for b in out["body"]:
            for h in (getattr(b, "h5File", None) or []) if isinstance(getattr(b, "h5File", None), list) else []:
                if isinstance(h, str) and h and not os.path.isfile(h):
                    dirs.add(Path(h).parent)
        for d in sorted(dirs):
            for s in sorted(d.glob("bemio*.m")):
                gen_runs += generate_hydro_data(s)
    for r in gen_runs:
        if r.status == "failed":
            warn.append(f"bemio: {r}")
    if out["simu"] is not None:
        try:
            out["simu"].caseDir = str(case_dir)
        except AttributeError:
            pass
    # Simulink topology
    model = None
    slx_path = None
    if slx is not None:
        slx_path = Path(slx)
        if not slx_path.is_absolute():
            slx_path = case_dir / slx_path
    elif out["simu"] is not None:
        smf = getattr(out["simu"], "simMechanicsFile", None)
        if isinstance(smf, str) and smf not in ("", "NOT DEFINED"):
            slx_path = Path(smf)
    if slx_path is not None:
        if not slx_path.is_file() and slx_path.suffix.lower() not in (".slx", ".mdl"):
            # Simulink resolves a model name without extension (simu.simMechanicsFile = 'Model')
            for ext in (".slx", ".mdl"):
                if slx_path.with_name(slx_path.name + ext).is_file():
                    slx_path = slx_path.with_name(slx_path.name + ext)
                    break
        if slx_path.is_file():
            model = read_slx(slx_path)
            warn.extend(f"slx: {w}" for w in model.warnings)
            if apply_topology:
                apply_slx_topology(model, out, warn)
        else:
            warn.append(f"Simulink model {slx_path} not found")
    out.update(slx=model, warnings=warn, namespace=ns, code=tr.code, issues=tr.issues,
               bemio_runs=gen_runs)
    return out
