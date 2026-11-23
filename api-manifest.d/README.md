# api-manifest.d — Poplar 3.3.0 public API coverage

One fragment per SDK library: `poplar`, `popops`, `poplin`, `popnn`, `poprand`, `poputil`, `popsparse`.
Each `<lib>.toml` lists every public declaration found by `../scripts/api_coverage.py` under
`<sdk>/include/<lib>/` (including `experimental/`; `<sdk>` is `$POPLAR_SDK_ENABLED`, default `/opt/poplar`), with one row per declaration.

## Usage

```sh
python3 scripts/api_coverage.py            # check: exit 0 iff unmapped == 0, stale == 0, invalid == 0
python3 scripts/api_coverage.py --sync     # add missing rows, refresh scanned fields, prune stale rows, then check
python3 scripts/api_coverage.py --no-nm    # skip the informational nm symbol cross-check
```

Run on the IPU host (the SDK headers live there). Python 3.8 stdlib only; no `clang` bindings are
installed (`import clang.cindex` fails), so extraction is a token scanner, not a C++ parser.

## Row format

```toml
[[decl]]
key = "poplar/Graph.hpp|poplar::Graph::addVariable|Tensor addVariable (const Type &, ArrayRef < std :: size_t >, const DebugContext &)"
header = "poplar/Graph.hpp"
qualified = "poplar::Graph::addVariable"
kind = "member-function"     # free-function | member-function | constructor | destructor | class | enum | type-alias | variable | macro-invocation
signature = "Tensor addVariable (const Type &, ArrayRef < std :: size_t >, const DebugContext &)"
line = 323                   # refreshed by --sync; not part of the key
status = "wrapped"           # wrapped | excluded | deferred | pending
reason = ""                  # required for excluded and deferred
note = "shim: graph_add_variable, graph_add_variable_typed"
```

- **key** = `header | qualified name | normalized signature`. Parameter names and default values are
  not part of the signature, so renaming a parameter does not break the key. A duplicate key within a
  header gets a `#n` suffix.
- **status / reason / note** are maintained by hand. `--sync` never overwrites them for an existing key.
- A new row gets a pre-filled status (rules below). Pre-fill is applied only on first insertion.

## Gate semantics

| Count | Meaning | Gating |
|---|---|---|
| unmapped | declaration scanned from a header but absent from its fragment | yes (must be 0) |
| stale | fragment row whose key is no longer scanned | yes (must be 0) |
| invalid | unknown status, or excluded/deferred without reason, or duplicate key | yes (must be 0) |
| pending | declared, not yet decided | reported only |
| nm-exported / nm-not-exported | informational: whether a function/variable's qualified name appears among the demangled defined symbols of the seven `lib*.so` | no |

## Pre-fill rules (first insertion only)

1. `internal` / `detail` / `impl` namespace (or any row inside one) → `excluded`, `not API: internal/detail namespace`.
2. `getImpl` / `getPImpl` → `excluded`, `not API: private implementation accessor (getImpl/getPImpl)`.
3. Device-side headers → `excluded`, `device-side C++/popc, not expressible in Rust`. The list
   (`DEVICE_SIDE_HEADERS`) is empty: no `__device__`, Vertex `compute()` or codelet-source declarations
   exist in the 3.3.0 include tree.
4. Macro invocations whose expansion is not scanned → `pending`, note `macro-generated: ...`.
5. IPUModel, `Device::createCPUDevice`, `Device::createSimulatorDevice`, `Target::createCPUTarget`,
   `Target::createIPUTarget`, `Target::createVirtualTarget` → `pending`, note `feature non-ipu-targets`.
6. A `double` used as a template argument (`<double>`) → `excluded`, f64 element API. Verified by grep:
   `poplar/Type.hpp` has no `extern Type DOUBLE` (the `extern Type` declarations run from BOOL to FLOAT,
   lines 150–195); `DOUBLE` appears only in a doc comment at line 29. Scalar `double` parameters are not element APIs and stay `pending`.
7. A signature matching a bridge in `BRIDGES` (`api_coverage.py`) → `wrapped`, note `shim: <function>`.
   The bridge table mirrors `poplar-sys/shim/*.cc` at the time of this manifest (graph.cc, device.cc,
   profile.cc, callback.cc, popops.cc). Each entry names the owner and a signature regex selecting the overload.
8. Everything else → `pending`.

## Extraction method

1. Strip comments and string/char literals (line numbers kept); drop preprocessor directives, including
   continuation lines. Both branches of `#if` are scanned.
2. Tokenise per line. Track a scope stack: namespace, class/struct (with access label), enum body, and
   skipped bodies. Only namespace-scope and public class-member declarations are recorded.
3. Statements end at `;`. Bodies `{...}` are skipped after their head is recorded. Brace initialisers
   inside an open parameter list (e.g. `= {}`) are swallowed as one token.
4. A function is a head containing a parameter list at angle-depth 0. Name = identifier before the
   parameter `(`; `operator X` and `~Dtor` handled; qualifiers `Ns::Cls::` are kept for out-of-class
   definitions; the template argument list is kept for specialisations (`checkTypes<double>`).
5. Attributes `[[...]]`, `__attribute__`, `__declspec`, `alignas` are removed. A constructor
   initialiser list (`: x(0)`) is cut before the body.
6. Free `friend` functions are recorded as namespace-scope free functions; friend classes are not.
7. Namespace-scope `extern` variables are recorded (`variable`), e.g. `poplar::FLOAT`.

## Blind spots and how they are handled

| Blind spot | Handling |
|---|---|
| Function-like macros generate declarations (`POPLAR_DECLARE_EQUIV_TYPE` in Type.hpp, `POPLIBS_DEFINE_EXPR_*` in Expr.hpp, `DEF_NONLINEARITY` in NonLinearity.hpp) | Each invocation is a `macro-invocation` row (pending, note). The generated overloads must be added by hand if they are needed. |
| Template bodies and implicit instantiations | Only declared signatures are rows; no instantiation is expanded. Primary templates appear once. |
| Out-of-class definitions of already declared members | Skipped (the in-class declaration is the row). Specialisations with explicit `<args>` are kept. |
| Non-extern namespace constants and data members | Not rows (not declarations of functions/types as specified). |
| Function-pointer typedefs | Recorded as `type-alias` only when the alias name is recognised; otherwise skipped. |
| Parameter names, default values | Ignored in `signature`; they do not affect the key. |
| Private/protected members, private nested classes | Not rows. |
| Overload resolution, ADL, `#include` order, `#if` configuration | Not evaluated; both branches are scanned, so a conditional declaration is a row even if it is inactive. |
| Macros that expand to a leading return type (`GC_DEPRECATED Target createIPUTarget`) | The macro token stays in `signature`; the name is still correct. |
| Symbol existence | The nm cross-check is informational only (inline/template/header-only functions are never exported). |

Parser warnings print as `NOTE` lines (macro-like statements skipped, unparsed statements, brace imbalance).
At the time of the first sync there were no unparsed statements and no brace imbalance.

## Current status (0.1.0)

2 728 declarations: 2 322 wrapped, 406 excluded (each with a reason), 0 deferred, 0 pending.
Per library: poplar 1230 (961/269), popops 724 (693/31), poplin 183 (163/20), popnn 229 (223/6),
poprand 10 (10/0), poputil 183 (124/59), popsparse 169 (148/21) as declarations (wrapped/excluded).

## Verification performed (first sync)

The numbers below describe the first sync of the manifest, before the wrappers were completed.


- At the final sync: 2 728 declarations scanned, 53 wrapped, 78 excluded, 0 deferred, 2 597 pending
  (pending rows were not individually reviewed; deciding them is out of scope for this tooling).
- Independent spot check (random 3 headers per library, plain regex over raw text): every
  name-level declaration present; the only differences were a private `Quarter::pack` (correctly not a row)
  and false positives from function bodies and macro bodies.
- Gate behaviour: a stale row fails the check (exit 1); `--sync` prunes it and keeps a manual
  `deferred`/reason edit on another row.
