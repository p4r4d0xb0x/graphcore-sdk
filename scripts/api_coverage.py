#!/usr/bin/env python3
"""Poplar 3.3.0 public API coverage gate for rust/api-manifest.d/<lib>.toml.

Scans every public declaration of the seven Poplar libraries under the SDK
include tree (experimental/ included) and checks that each has exactly one row
in its per-library fragment with a status.

Extraction is a stdlib-only token scanner: libclang is not importable on the
host (checked: `import clang.cindex` fails), so no C++ parser is used. The
method and its blind spots are documented in rust/api-manifest.d/README.md.

Usage:
  python3 api_coverage.py         check only; exit 0 iff unmapped == 0, stale == 0, invalid == 0
  python3 api_coverage.py --sync  add missing rows (pre-filled), refresh scanned fields,
                                  drop stale rows; manual status/reason/note are preserved
"""

import argparse
import json
import os
import re
import subprocess
import sys

SDK_ROOT = os.environ.get('POPLAR_SDK_ENABLED') or '/opt/poplar'
SDK_INCLUDE = os.path.join(SDK_ROOT, 'include')
SDK_LIB = os.path.join(SDK_ROOT, 'lib')
LIBRARIES = ('poplar', 'popops', 'poplin', 'popnn', 'poprand', 'poputil', 'popsparse')
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FRAGMENTS = os.path.normpath(os.path.join(HERE, '..', 'api-manifest.d'))

STATUSES = ('wrapped', 'excluded', 'deferred', 'pending')
REASON_REQUIRED = ('excluded', 'deferred')
FIELDS = ('key', 'header', 'qualified', 'kind', 'signature', 'line', 'status', 'reason', 'note')

INTERNAL_NS = ('internal', 'detail', 'impl')
PRIVATE_IMPL_NAMES = ('getImpl', 'getPImpl')
# Device-side headers (vertex/codelet sources). None exist in the 3.3.0 include tree
# (grep: no __device__, no Vertex compute() declarations), so the list is empty.
DEVICE_SIDE_HEADERS = ()

REASON_NOT_API = 'not API: internal/detail namespace'
REASON_PRIVATE = 'not API: private implementation accessor (getImpl/getPImpl)'
REASON_DEVICE = 'device-side C++/popc, not expressible in Rust'
REASON_F64 = ('f64 element API: poplar/Type.hpp declares no DOUBLE element type '
              '(DOUBLE appears only in a doc comment, line 29)')
NOTE_NON_IPU = 'feature non-ipu-targets'
NOTE_MACRO = 'macro-generated: invocation scanned, expansion not scanned; expand by hand'

# Non-IPU target entry points (pre-fill rule: pending under feature non-ipu-targets).
NON_IPU_MEMBERS = (
    ('Device', 'createCPUDevice'),
    ('Device', 'createSimulatorDevice'),
    ('Target', 'createCPUTarget'),
    ('Target', 'createIPUTarget'),
    ('Target', 'createVirtualTarget'),
)

# Declarations already bridged by poplar-sys/shim/*.cc (cxx bridge in poplar-sys/src/lib.rs).
# (owner qualified name, signature regex, shim function). The owner is a class (its members match
# by prefix) or a free-function qualified name; the signature regex selects the exact overload.
# Matching rows are pre-filled `wrapped` only on first insertion; manual edits are preserved.
BRIDGES = (
    # Opaque cxx types declared in poplar-sys/src/lib.rs.
    ('poplar::Device', r'^class Device$', 'opaque type Device'),
    ('poplar::Target', r'^class Target$', 'opaque type Target'),
    ('poplar::OptionFlags', r'^class OptionFlags$', 'opaque type OptionFlags'),
    ('poplar::Graph', r'^class Graph$', 'opaque type Graph'),
    ('poplar::Tensor', r'^class Tensor$', 'opaque type Tensor'),
    ('poplar::ComputeSet', r'^class ComputeSet$', 'opaque type ComputeSet'),
    ('poplar::VertexRef', r'^class VertexRef$', 'opaque type VertexRef'),
    ('poplar::DataStream', r'^class DataStream$', 'opaque type DataStream'),
    ('poplar::program::Sequence', r'^class Sequence$', 'opaque type Sequence'),
    ('poplar::Engine', r'^class Engine$', 'opaque type Engine'),
    # Device / target / profile (device.cc, graph.cc, profile.cc).
    ('poplar::Device', r'^unsigned getId \(\) const$', 'device_id'),
    ('poplar::Device', r'^bool isAttached \(\) const$', 'device_is_attached'),
    ('poplar::Device', r'^const Target & getTarget \(\) const$', 'device_target'),
    ('poplar::Device', r'^bool attach \(\) const$', 'device_attach'),
    ('poplar::Device', r'^void detach \(\) const$', 'device_detach'),
    ('poplar::DeviceManager', r'^DeviceManager createDeviceManager \(\)$', 'get_device, device_count'),
    ('poplar::DeviceManager', r'^Device getDevice \(unsigned, const OptionFlags &\) const$', 'get_device'),
    ('poplar::DeviceManager', r'^std :: size_t getNumDevices \(\) const$', 'device_count'),
    ('poplar::Target', r'^StringRef getTargetArchString \(\) const$', 'target_arch'),
    ('poplar::Target', r'^unsigned getNumIPUs \(\) const$', 'target_num_ipus'),
    ('poplar::Target', r'^unsigned getTilesPerIPU \(\) const$', 'target_tiles_per_ipu'),
    ('poplar::Target', r'^unsigned getBytesPerTile \(\) const$', 'target_bytes_per_tile'),
    ('poplar::OptionFlags', r'^OptionFlags \(\)$', 'new_option_flags'),
    ('poplar::OptionFlags', r'^void set \(StringRef, StringRef\)$', 'option_flags_set'),
    ('poplar::printGraphSummary', r'^void printGraphSummary \(std :: ostream &, const std :: string &, const OptionFlags &\)$',
     'print_graph_summary_stdout'),
    # Graph construction, variables, host streams, codelets, compute sets and vertices (graph.cc).
    ('poplar::Graph', r'^Graph \(const Device &, replication_factor\)$', 'graph_new'),
    ('poplar::Graph', r'^Tensor addVariable \(const Type &, ArrayRef < std :: size_t >, const DebugContext &\)$',
     'graph_add_variable, graph_add_variable_typed'),
    ('poplar::Graph', r'^void setTileMapping \(const Tensor &, unsigned\)$', 'graph_set_tile_mapping'),
    ('poplar::Graph', r'^void setTileMapping \(VertexRef, unsigned\)$', 'graph_set_vertex_tile'),
    ('poplar::Graph', r'^void createHostWrite \(StringRef, const Tensor &, bool\)$', 'graph_create_host_write'),
    ('poplar::Graph', r'^void createHostRead \(StringRef, const Tensor &, bool\)$', 'graph_create_host_read'),
    ('poplar::Graph', r'^bool addCodelets \(StringRef, CodeletFileType, StringRef, StringRef\)$', 'graph_add_codelets'),
    ('poplar::Graph', r'^ComputeSet addComputeSet \(const DebugContext &\)$', 'graph_add_compute_set'),
    ('poplar::Graph', r'^VertexRef addVertex \(ComputeSet, StringRef\)$', 'graph_add_vertex'),
    ('poplar::Graph', r'^void connect \(FieldRef, const Tensor &\)$', 'graph_connect_vertex'),
    ('poplar::Graph', r'^void connect \(FieldRef, ArrayRef < Tensor >\)$', 'graph_connect_list'),
    ('poplar::Graph', r'^DataStream addHostToDeviceFIFO \(StringRef, const Type &, std :: size_t, ReplicatedStreamMode, const OptionFlags &\)$',
     'graph_add_host_to_device_fifo, graph_add_host_to_device_fifo_typed'),
    ('poplar::Graph', r'^DataStream addDeviceToHostFIFO \(StringRef, const Type &, std :: size_t, const OptionFlags &\)$',
     'graph_add_device_to_host_fifo, graph_add_device_to_host_fifo_typed'),
    # Programs (graph.cc sequence_* helpers).
    ('poplar::program::Sequence', r'^Sequence \(const DebugContext &\)$', 'sequence_new'),
    ('poplar::program::Sequence', r'^void add \(const Program &\)$',
     'sequence_add_copy, sequence_add_execute, sequence_copy_from_stream, sequence_copy_to_stream'),
    ('poplar::program::Copy', r'^Copy \(Tensor, Tensor, bool, const DebugContext &\)$', 'sequence_add_copy'),
    ('poplar::program::Copy', r'^Copy \(const DataStream &, Tensor, bool, const DebugContext &\)$', 'sequence_copy_from_stream'),
    ('poplar::program::Copy', r'^Copy \(Tensor, const DataStream &, bool, const DebugContext &\)$', 'sequence_copy_to_stream'),
    ('poplar::program::Execute', r'^Execute \(ComputeSet, const DebugContext &\)$', 'sequence_add_execute'),
    # Engine (graph.cc, callback.cc).
    ('poplar::Engine', r'^Engine \(const Graph &, program :: Program, const OptionFlags &, ProgressFunc, const DebugContext &\)$',
     'engine_compile'),
    ('poplar::Engine', r'^void load \(const Device &\)$', 'engine_load'),
    ('poplar::Engine', r'^void run \(unsigned, const std :: string &\)$', 'engine_run'),
    ('poplar::Engine', r'^void writeTensor \(StringRef, const void \*, const void \*\)$',
     'engine_write_f32, engine_write_bytes'),
    ('poplar::Engine', r'^void readTensor \(StringRef, void \*, void \*\)$', 'engine_read_f32, engine_read_bytes'),
    ('poplar::Engine', r'^void connectStream \(StringRef, void \*, void \*\)$',
     'engine_connect_stream_f32, engine_connect_stream_bytes'),
    ('poplar::Engine', r'^void connectStreamToCallback \(StringRef, StreamCallbackHandle\)$', 'engine_connect_stream_callback'),
    # PopLibs entry points (popops.cc).
    ('popops::addCodelets', r'^void addCodelets \(poplar :: Graph &\)$', 'add_codelets'),
    ('popops::add', r'^poplar :: Tensor add \(poplar :: Graph &, const poplar :: Tensor &, const poplar :: Tensor &, '
                    r'poplar :: program :: Sequence &, const poplar :: DebugContext &, const poplar :: OptionFlags &\)$',
     'add'),
)

SPECIFIERS = ('inline', 'static', 'virtual', 'explicit', 'constexpr', 'consteval',
              'extern', 'friend', '__inline', '__forceinline')
FUNDAMENTAL = ('void', 'bool', 'char', 'short', 'int', 'long', 'float', 'double',
               'signed', 'unsigned', 'wchar_t', 'char16_t', 'char32_t', 'char8_t', 'auto')
CV_KEYWORDS = ('const', 'volatile', 'struct', 'class', 'typename', 'enum', 'union')
CLASS_KEYWORDS = ('class', 'struct', 'union')
ACCESS = ('public', 'private', 'protected')

_COMMENT_OR_LITERAL = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S)
_TOKEN = re.compile(r"[A-Za-z_]\w*|\d[\w.']*|::|->|\.\.\.|\"\"|''|\S")
_IDENT = re.compile(r'[A-Za-z_]\w*$')
_MACRO = re.compile(r'[A-Z][A-Z0-9_]*$')
_F64 = re.compile(r'<\s*double\s*>')
_FRAG_LINE = re.compile(r'^([a-z_]+)\s*=\s*(.+?)\s*$')


def _clean_lines(text):
    """Blank comments and literals (keeping line numbers) and drop preprocessor lines."""
    def blank(m):
        s = m.group(0)
        if s.startswith('//'):
            return ''
        if s.startswith('/*'):
            return re.sub(r'[^\n]', ' ', s)
        return '""' if s.startswith('"') else "''"

    text = _COMMENT_OR_LITERAL.sub(blank, text)
    out = []
    cont = False
    for line in text.split('\n'):
        if cont or line.lstrip().startswith('#'):
            cont = line.rstrip().endswith('\\')
            out.append('')
        else:
            out.append(line)
    return out


def _tokens(lines):
    toks = []
    for no, line in enumerate(lines, 1):
        for m in _TOKEN.finditer(line):
            toks.append((m.group(0), no))
    return toks


def _texts(seq):
    return [t for t, _ in seq]


def _paren_depth(stmt):
    return sum(1 for t, _ in stmt if t == '(') - sum(1 for t, _ in stmt if t == ')')


def _match_forward(texts, i, open_t, close_t):
    depth = 0
    for j in range(i, len(texts)):
        if texts[j] == open_t:
            depth += 1
        elif texts[j] == close_t:
            depth -= 1
            if depth == 0:
                return j
    return None


def _skip_template(seq):
    texts = _texts(seq)
    if len(texts) > 1 and texts[0] == 'template' and texts[1] == '<':
        j = _match_forward(texts, 1, '<', '>')
        if j is not None:
            return seq[j + 1:]
    return seq


def _strip_attrs(seq):
    """Remove [[...]], __attribute__(...), __declspec(...) and alignas(...)."""
    texts = _texts(seq)
    out = []
    i = 0
    while i < len(seq):
        t = texts[i]
        if t == '[' and i + 1 < len(seq) and texts[i + 1] == '[':
            j = i + 2
            while j + 1 < len(seq) and not (texts[j] == ']' and texts[j + 1] == ']'):
                j += 1
            i = j + 2
            continue
        if t in ('__attribute__', '__declspec', 'alignas') and i + 1 < len(seq) and texts[i + 1] == '(':
            j = _match_forward(texts, i + 1, '(', ')')
            i = (j + 1) if j is not None else len(seq)
            continue
        out.append(seq[i])
        i += 1
    return out


def _param_paren(texts):
    """Index of the parameter-list '(' at angle depth 0, or None (variables, '=' initialisers)."""
    angle = 0
    for j, t in enumerate(texts):
        if t == '<':
            angle += 1
        elif t == '>' and angle:
            angle -= 1
        elif angle == 0 and t == '(':
            return j
        elif angle == 0 and t == '=':
            return None
    return None


def _top_colon(texts):
    depth = 0
    for j, t in enumerate(texts):
        if t in ('(', '<', '['):
            depth += 1
        elif t in (')', '>', ']'):
            depth = max(0, depth - 1)
        elif t == ':' and depth == 0:
            return j
    return None


def _cut_default(p):
    depth = 0
    for j, t in enumerate(p):
        if t in ('(', '<', '[', '{'):
            depth += 1
        elif t in (')', '>', ']', '}'):
            depth = max(0, depth - 1)
        elif t == '=' and depth == 0:
            return p[:j]
    return p


def _strip_name(p):
    """Drop a trailing parameter name so signatures are independent of parameter naming."""
    if len(p) < 2 or p[-1] == '...':
        return p
    last, prev = p[-1], p[-2]
    if not _IDENT.match(last) or last in FUNDAMENTAL or last in CV_KEYWORDS:
        return p
    if prev in ('::', '<', ',', '(') or prev in CV_KEYWORDS:
        return p
    return p[:-1]


def _split_params(texts):
    if not texts or texts == ['void']:
        return []
    parts, cur, depth = [], [], 0
    for t in texts:
        if t in ('(', '<', '[', '{'):
            depth += 1
        elif t in (')', '>', ']', '}'):
            depth = max(0, depth - 1)
        if t == ',' and depth == 0:
            parts.append(cur)
            cur = []
        else:
            cur.append(t)
    parts.append(cur)
    out = []
    for p in parts:
        p = _strip_name(_cut_default(p))
        if p:
            out.append(' '.join(p))
    return out


def _typedef_name(texts):
    if '(' in texts:
        i = texts.index('(')
        if i + 2 < len(texts) and texts[i + 1] == '*' and _IDENT.match(texts[i + 2]):
            return texts[i + 2]
        return None
    if texts and _IDENT.match(texts[-1]):
        return texts[-1]
    return None


class _Scope(object):
    def __init__(self, kind, name='', access='public', visible=False, internal=False):
        self.kind = kind
        self.name = name
        self.access = access
        self.visible = visible
        self.internal = internal


class _Scanner(object):
    """Walks one header's token stream, tracking namespace/class/body scopes."""

    def __init__(self, header):
        self.header = header
        self.decls = []
        self.macros = []
        self.unparsed = []
        self.imbalance = False
        self.trailing = False
        self.stack = [_Scope('ns', visible=True)]

    def _path(self):
        return [s.name for s in self.stack if s.kind in ('ns', 'class') and s.name]

    def _internal(self):
        return any(s.internal for s in self.stack)

    def _member_visible(self):
        top = self.stack[-1]
        return top.kind in ('ns', 'class') and top.visible and (top.kind == 'ns' or top.access == 'public')

    def _ns_path(self):
        return [s.name for s in self.stack if s.kind == 'ns' and s.name]

    def _decl(self, kind, parts, sig, line, path=None):
        base = self._path() if path is None else path
        return {
            'header': self.header,
            'qualified': '::'.join(base + parts),
            'name': parts[-1],
            'kind': kind,
            'signature': sig,
            'line': line,
            'internal': self._internal(),
        }

    def _record(self, kind, parts, sig, line):
        if self._member_visible():
            self.decls.append(self._decl(kind, parts, sig, line))

    def run(self, toks):
        stmt = []
        i = 0
        n = len(toks)
        while i < n:
            t, ln = toks[i]
            i += 1
            top = self.stack[-1]
            if top.kind == 'skip':
                if t == '{':
                    self.stack.append(_Scope('skip'))
                elif t == '}':
                    self.stack.pop()
                continue
            if t == '}':
                if len(self.stack) > 1:
                    self.stack.pop()
                stmt = []
                continue
            if t == '{' and (_paren_depth(stmt) > 0 or (stmt and stmt[-1][0] == '=')):
                # Brace initialiser inside a declaration (e.g. `= {}` default argument): swallow it.
                depth = 1
                while i < n and depth:
                    u = toks[i][0]
                    i += 1
                    if u == '{':
                        depth += 1
                    elif u == '}':
                        depth -= 1
                stmt.append(('{}', ln))
                continue
            if t == '{':
                self._open(stmt)
                stmt = []
                continue
            if t == ';':
                self._statement(stmt)
                stmt = []
                continue
            if t == ':' and top.kind == 'class' and len(stmt) == 1 and stmt[0][0] in ACCESS:
                top.access = stmt[0][0]
                stmt = []
                continue
            stmt.append((t, ln))
            if t == ')' and self._macro_done(stmt):
                # Macro-generated declarations are not expanded; the invocation itself is a row.
                self.macros.append(stmt[0][0])
                self._record('macro-invocation', [stmt[0][0]], ' '.join(_texts(stmt)), stmt[0][1])
                stmt = []
        self.imbalance = len(self.stack) != 1
        self.trailing = bool(stmt)

    @staticmethod
    def _macro_done(stmt):
        texts = _texts(stmt)
        if len(texts) < 3 or texts[1] != '(' or not _MACRO.match(texts[0]):
            return False
        depth = 0
        for t in texts[1:]:
            if t == '(':
                depth += 1
            elif t == ')':
                depth -= 1
        return depth == 0

    def _open(self, stmt):
        top = self.stack[-1]
        seq = _skip_template(_strip_attrs(stmt))
        texts = _texts(seq)
        if not texts:
            self.stack.append(_Scope('skip'))
            return
        line = seq[0][1]
        if 'namespace' in texts[:2]:
            names = [t for t in texts[texts.index('namespace') + 1:] if t not in ('::', '{')]
            internal = top.internal or any(n in INTERNAL_NS for n in names)
            self.stack.append(_Scope('ns', '::'.join(names), visible=top.visible, internal=internal))
            return
        if texts[:2] == ['extern', '""']:
            self.stack.append(_Scope('ns', '', visible=top.visible, internal=top.internal))
            return
        if 'enum' in texts[:2]:
            rest = texts[texts.index('enum') + 1:]
            rest = [t for t in rest if t not in ('class', 'struct')]
            name = next((t for t in rest if t == ':' or t == '{' or _IDENT.match(t)), None)
            if name and _IDENT.match(name):
                enum_kw = 'enum class ' if 'class' in texts else 'enum '
                self._record('enum', [name], enum_kw + name, line)
            self.stack.append(_Scope('skip'))
            return
        if texts[0] in CLASS_KEYWORDS and _param_paren(texts) is None:
            head = texts[1:]
            for stop in (':', '<'):
                # Cut at the base list and at template arguments, so `struct hash<X>` is named `hash`.
                if stop in head:
                    head = head[:head.index(stop)]
            cands = [t for t in head if _IDENT.match(t) and t not in ('final', 'alignas')]
            if not cands:
                self.stack.append(_Scope('skip'))
                return
            name = cands[-1]
            self._record('class', [name], texts[0] + ' ' + name, line)
            access = 'private' if texts[0] == 'class' else 'public'
            visible = top.visible and (top.kind == 'ns' or top.access == 'public')
            self.stack.append(_Scope('class', name, access, visible, top.internal or name in INTERNAL_NS))
            return
        if _param_paren(texts) is not None or 'operator' in texts:
            self._function(seq, is_def=True)
        self.stack.append(_Scope('skip'))

    def _statement(self, stmt):
        seq = _skip_template(_strip_attrs(stmt))
        if not seq:
            return
        texts = _texts(seq)
        line = seq[0][1]
        head = texts[0]
        if head == 'friend':
            # Friend functions are public namespace-scope functions; friend classes are not API rows.
            if not ('class' in texts[:2] or 'struct' in texts[:2]):
                self._function(seq, is_def=False)
            return
        if not self._member_visible():
            return
        if head in ('static_assert', 'namespace'):
            return
        if head == 'using':
            if '=' in texts and len(texts) > 1 and _IDENT.match(texts[1]):
                self._record('type-alias', [texts[1]], ' '.join(texts), line)
            return
        if head == 'typedef':
            name = _typedef_name(texts[1:])
            if name:
                self._record('type-alias', [name], ' '.join(texts), line)
            return
        if head in CLASS_KEYWORDS + ('enum',) and _param_paren(texts) is None:
            return
        if _param_paren(texts) is None and 'operator' not in texts:
            if 'extern' in texts:
                self._variable(texts, line)
            return
        self._function(seq, is_def=False)

    def _variable(self, texts, line):
        head = []
        for t in texts:
            if t in ('=', '['):
                break
            head.append(t)
        idents = [t for t in head if _IDENT.match(t) and t not in SPECIFIERS]
        if not idents:
            return
        name = idents[-1]
        self._record('variable', [name], ' '.join(t for t in head if t != 'extern'), line)

    def _function(self, seq, is_def):
        top = self.stack[-1]
        friend = bool(seq) and seq[0][0] == 'friend'
        if friend:
            seq = seq[1:]
        texts = _texts(seq)
        cut = _top_colon(texts)
        if cut is not None:
            seq = seq[:cut]
            texts = texts[:cut]
        line = seq[0][1] if seq else 0
        spec = []
        if 'operator' in texts:
            o = texts.index('operator')
            if texts[o + 1:o + 3] == ['(', ')']:
                p = o + 3
                name = 'operator()'
            else:
                if '(' not in texts[o + 1:]:
                    self.unparsed.append(' '.join(texts))
                    return
                p = texts.index('(', o + 1)
                opname = texts[o + 1:p]
                name = 'operator' + (' ' if _IDENT.match(opname[0]) else '') + ''.join(opname)
            name_start = o
        else:
            p = _param_paren(texts)
            if p is None:
                return
            ni = p - 1
            if ni >= 0 and texts[ni] == '>':
                depth, k = 0, ni
                while k >= 0:
                    if texts[k] == '>':
                        depth += 1
                    elif texts[k] == '<':
                        depth -= 1
                        if depth == 0:
                            break
                    k -= 1
                if k < 1:
                    self.unparsed.append(' '.join(texts))
                    return
                spec = texts[k + 1:ni]
                ni = k - 1
            if ni < 0 or not _IDENT.match(texts[ni]):
                self.unparsed.append(' '.join(texts))
                return
            name = texts[ni]
            name_start = ni
            if ni >= 1 and texts[ni - 1] == '~':
                name = '~' + name
                name_start = ni - 1
        q = name_start
        while q >= 2 and texts[q - 1] == '::' and _IDENT.match(texts[q - 2]):
            q -= 2
        qual = [texts[j] for j in range(q, name_start) if texts[j] != '::']
        if is_def and qual and not spec:
            return  # out-of-class definition of an already declared member
        close = _match_forward(texts, p, '(', ')')
        if close is None:
            self.unparsed.append(' '.join(texts))
            return
        params = _split_params(texts[p + 1:close])
        trailer = [t for t in texts[close + 1:] if t not in ('override', 'final')]
        ret = [t for t in texts[:q] if t not in SPECIFIERS]
        name_text = name + ('<' + ' '.join(spec) + '>' if spec else '')
        sig = ' '.join(ret + [name_text, '(' + ', '.join(params) + ')'] + trailer)
        if friend:
            # A friend function is declared in the enclosing namespace, whatever the access label.
            if top.visible:
                self.decls.append(self._decl('free-function', qual + [name], sig, line, path=self._ns_path()))
            return
        if qual:
            kind = 'member-function'
        elif top.kind == 'class':
            if name.startswith('~'):
                kind = 'destructor'
            elif name == top.name:
                kind = 'constructor'
            else:
                kind = 'member-function'
        else:
            kind = 'free-function'
        self._record(kind, qual + [name], sig, line)


def scan_library(include_dir, lib):
    """Return (declarations, notes) for one library, scanning every .hpp (experimental/ included)."""
    root = os.path.join(include_dir, lib)
    headers = []
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            if f.endswith('.hpp'):
                headers.append(os.path.join(dp, f))
    decls, notes = [], []
    for path in sorted(headers):
        rel = os.path.relpath(path, include_dir)
        with open(path, encoding='utf-8', errors='replace') as fh:
            text = fh.read()
        sc = _Scanner(rel)
        sc.run(_tokens(_clean_lines(text)))
        decls.extend(sc.decls)
        if sc.macros:
            notes.append('%s: macro-like statements skipped: %s' % (rel, ', '.join(sorted(set(sc.macros)))))
        if sc.unparsed:
            notes.append('%s: UNPARSED function-like statements: %d (e.g. %s)' % (
                rel, len(sc.unparsed), sc.unparsed[0][:120]))
        if sc.imbalance or sc.trailing:
            notes.append('%s: brace/statement imbalance at end of header' % rel)
    return decls, notes


def build_rows(decls):
    seen = {}
    rows = []
    for d in decls:
        base = '%s|%s|%s' % (d['header'], d['qualified'], d['signature'])
        n = seen.get(base, 0) + 1
        seen[base] = n
        row = {
            'key': base if n == 1 else '%s#%d' % (base, n),
            'header': d['header'],
            'qualified': d['qualified'],
            'kind': d['kind'],
            'signature': d['signature'],
            'line': d['line'],
            '_name': d['name'],
            '_internal': d['internal'],
        }
        rows.append(row)
    return rows


def _is_non_ipu(row):
    parts = row['qualified'].split('::')
    if 'IPUModel' in parts:
        return True
    return len(parts) >= 2 and (parts[-2], parts[-1]) in NON_IPU_MEMBERS


def prefill(row):
    """Return (status, reason, note) for a row that has no manual decision yet."""
    parts = row['qualified'].split('::')
    if row['_internal'] or any(p in INTERNAL_NS for p in parts[:-1]):
        return 'excluded', REASON_NOT_API, ''
    if row['_name'] in PRIVATE_IMPL_NAMES:
        return 'excluded', REASON_PRIVATE, ''
    if row['header'] in DEVICE_SIDE_HEADERS:
        return 'excluded', REASON_DEVICE, ''
    if row['kind'] == 'macro-invocation':
        return 'pending', '', NOTE_MACRO
    if _is_non_ipu(row):
        return 'pending', '', NOTE_NON_IPU
    if _F64.search(row['signature']):
        return 'excluded', REASON_F64, ''
    for owner, sig_re, shim in BRIDGES:
        # `owner` is a class (its members match by prefix) or a free-function qualified name.
        if (row['qualified'] == owner or row['qualified'].startswith(owner + '::')) \
                and re.search(sig_re, row['signature']):
            return 'wrapped', '', 'shim: ' + shim
    return 'pending', '', ''


def read_fragment(path):
    if not os.path.exists(path):
        return []
    rows = []
    cur = None
    with open(path, encoding='utf-8') as fh:
        for no, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if line == '[[decl]]':
                cur = {}
                rows.append(cur)
                continue
            m = _FRAG_LINE.match(line)
            if not m or cur is None:
                raise ValueError('%s:%d: unsupported manifest line' % (path, no))
            value = m.group(2)
            cur[m.group(1)] = json.loads(value) if value.startswith('"') else int(value)
    return rows


def render_fragment(lib, rows):
    out = [
        '# Poplar 3.3.0 public API manifest, library "%s" (generated by rust/scripts/api_coverage.py).' % lib,
        '# Scanned fields (header, qualified, kind, signature, line) are refreshed by --sync.',
        '# status/reason/note are maintained by hand and preserved on re-run.',
        '# status: wrapped | excluded | deferred | pending; reason is required for excluded and deferred.',
        '',
    ]
    for r in rows:
        out.append('[[decl]]')
        for f in FIELDS:
            v = r.get(f, '')
            out.append('%s = %s' % (f, str(int(v)) if f == 'line' else json.dumps(v)))
        out.append('')
    return '\n'.join(out) + '\n'


def merge(rows, existing):
    """Merge scanned rows with manual fragment rows by key. Returns (merged rows, stale keys, added count)."""
    ex = {}
    for r in existing:
        ex.setdefault(r.get('key'), r)
    scanned = set(r['key'] for r in rows)
    merged = []
    added = 0
    for row in rows:
        prev = ex.get(row['key'])
        if prev is None:
            status, reason, note = prefill(row)
            added += 1
        else:
            status, reason, note = prev.get('status', ''), prev.get('reason', ''), prev.get('note', '')
        out = {f: row.get(f, '') for f in FIELDS}
        out.update({'status': status, 'reason': reason, 'note': note})
        merged.append(out)
    stale = [k for k in ex if k not in scanned]
    return merged, stale, added


def evaluate(rows, existing):
    scanned = set(r['key'] for r in rows)
    ex = {}
    invalid = []
    for r in existing:
        k = r.get('key')
        if k in ex:
            invalid.append('duplicate key: ' + str(k))
        ex[k] = r
    counts = dict((s, 0) for s in STATUSES)
    unmapped = [r['key'] for r in rows if r['key'] not in ex]
    stale = [k for k in ex if k not in scanned]
    for k, r in ex.items():
        if k not in scanned:
            continue
        st = r.get('status')
        if st not in STATUSES or (st in REASON_REQUIRED and not str(r.get('reason', '')).strip()):
            invalid.append(k)
            continue
        counts[st] += 1
    return {'counts': counts, 'unmapped': unmapped, 'stale': stale, 'invalid': invalid, 'total': len(rows)}


_CXX_TEMPLATE_ARGS = re.compile(r'<[^<>]*>')


def nm_exports(sdk_lib):
    """Demangled, parameter-free names of defined symbols in the seven SDK libraries (informational)."""
    names = set()
    for lib in LIBRARIES:
        path = os.path.join(sdk_lib, 'lib%s.so' % lib)
        try:
            out = subprocess.run(['nm', '-DC', '--defined-only', path], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, universal_newlines=True, check=False).stdout
        except OSError:
            return None
        for line in out.splitlines():
            parts = line.split(' ', 2)
            if len(parts) != 3:
                continue
            name = parts[2].split('(', 1)[0]
            for _ in range(3):
                name = _CXX_TEMPLATE_ARGS.sub('', name)
            names.add(name.strip())
    return names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--include', default=SDK_INCLUDE, help='SDK include root (default: %(default)s)')
    ap.add_argument('--sdk-lib', default=SDK_LIB, help='SDK lib dir for the nm cross-check')
    ap.add_argument('--fragments', default=DEFAULT_FRAGMENTS, help='fragment directory')
    ap.add_argument('--sync', action='store_true', help='write fragments (add/refresh/prune), then check')
    ap.add_argument('--no-nm', action='store_true', help='skip the nm cross-check')
    ap.add_argument('--show', type=int, default=10, help='max keys listed per problem class')
    args = ap.parse_args(argv)

    exports = None if args.no_nm else nm_exports(args.sdk_lib)
    all_ok = True
    results = []
    notes_all = []
    for lib in LIBRARIES:
        decls, notes = scan_library(args.include, lib)
        notes_all.extend(notes)
        rows = build_rows(decls)
        path = os.path.join(args.fragments, lib + '.toml')
        existing = read_fragment(path)
        if args.sync:
            merged, stale, added = merge(rows, existing)
            os.makedirs(args.fragments, exist_ok=True)
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(render_fragment(lib, sorted(merged, key=lambda r: (r['header'], r['line'], r['key']))))
            print('sync %s: wrote %d rows (added %d, pruned %d stale)' % (lib, len(merged), added, len(stale)))
            existing = [dict(r) for r in read_fragment(path)]
        ev = evaluate(rows, existing)
        nm_hit = nm_miss = None
        if exports is not None:
            nm_hit = nm_miss = 0
            for r in rows:
                if r['kind'] in ('free-function', 'member-function', 'constructor', 'destructor', 'variable'):
                    if r['qualified'] in exports:
                        nm_hit += 1
                    else:
                        nm_miss += 1
        results.append((lib, ev, nm_hit, nm_miss, rows))
        if ev['unmapped'] or ev['stale'] or ev['invalid']:
            all_ok = False

    cols = ('total', 'wrapped', 'excluded', 'deferred', 'pending', 'unmapped', 'stale', 'invalid')
    print('Poplar 3.3.0 public API coverage (include: %s)' % args.include)
    print('%-10s %s  nm-exported  nm-not-exported' % ('library', ' '.join('%9s' % c for c in cols)))
    tot = dict((c, 0) for c in cols)
    for lib, ev, nh, nm_m, _rows in results:
        vals = [ev['total'], ev['counts']['wrapped'], ev['counts']['excluded'], ev['counts']['deferred'],
                ev['counts']['pending'], len(ev['unmapped']), len(ev['stale']), len(ev['invalid'])]
        for c, v in zip(cols, vals):
            tot[c] += v
        nm_txt = '%11s %15s' % ('-', '-') if nh is None else '%11d %15d' % (nh, nm_m)
        print('%-10s %s  %s' % (lib, ' '.join('%9d' % v for v in vals), nm_txt))
    print('%-10s %s' % ('TOTAL', ' '.join('%9d' % tot[c] for c in cols)))

    for lib, ev, _nh, _nm, _rows in results:
        for label, items in (('UNMAPPED', ev['unmapped']), ('STALE', ev['stale']), ('INVALID', ev['invalid'])):
            for k in items[:args.show]:
                print('%s %s: %s' % (label, lib, k))
            if len(items) > args.show:
                print('%s %s: ... %d more' % (label, lib, len(items) - args.show))
    for n in notes_all[:args.show * 3]:
        print('NOTE ' + n)
    if len(notes_all) > args.show * 3:
        print('NOTE ... %d more' % (len(notes_all) - args.show * 3))
    if exports is None and not args.no_nm:
        print('NOTE nm unavailable: symbol cross-check skipped')

    pending = tot['pending']
    if all_ok and tot['unmapped'] == 0 and tot['stale'] == 0 and tot['invalid'] == 0:
        print('RESULT: PASS (unmapped=0 stale=0 invalid=0; pending=%d reported separately)' % pending)
        return 0
    print('RESULT: FAIL (unmapped=%d stale=%d invalid=%d)' % (tot['unmapped'], tot['stale'], tot['invalid']))
    return 1


if __name__ == '__main__':
    sys.exit(main())
