"""Rule-based annotation of generated trajectory steps, without LLM calls.

Consume sample_minimal.py trajectories.jsonl and assign:
  B1: sequence adherence, including skipped/uncovered stages, stalls, abandonment;
  B2: agreement between AST action signatures and the declared plan action;
  C1: execution success, including traceback/timeout detection;
  C2: verification templates for factorint products, solve/substitution, and
      final-answer checks already established by the verifier.
Fallback categories are counted but do not invoke an LLM.

Write step_labels.jsonl and report B2 rule coverage, C2 PASS/FAIL coverage,
and B1 statistics. CPU-only; requires SymPy.
Usage: python label_minimal.py --traj runs/v0/trajectories.jsonl"""
import argparse, json, re
from collections import Counter, defaultdict

import sympy as sp

# ---------------------------------------------------------------- B2 (v2: AST)
import ast as _ast

# Normalize aliases for plan actions that fall outside the expected vocabulary.
ACTION_ALIASES = {"COMPARE": "VERIFY_CHECK", "SUBSTITUTE": "COMPUTE",
                  "SUMMARIZE": "FORMAT_ANSWER", "COUNT": "COMPUTE",
                  "FILTER": "ENUMERATE", "SELECT_MIN": "COMPUTE"}
KNOWN_ACTIONS = {"TRANSLATE", "SETUP_EQUATION", "SIMPLIFY", "SOLVE", "CASE_ANALYSIS",
                 "ENUMERATE", "COMPUTE", "VERIFY_CHECK", "FORMAT_ANSWER"}

# Exact function names extracted from the AST map to action categories.
CALL2ACT = {
    # SOLVE
    "solve": "SOLVE", "roots": "SOLVE", "linsolve": "SOLVE", "nsolve": "SOLVE",
    "solveset": "SOLVE", "rsolve": "SOLVE", "dsolve": "SOLVE",
    # SIMPLIFY
    "simplify": "SIMPLIFY", "factor": "SIMPLIFY", "expand": "SIMPLIFY",
    "cancel": "SIMPLIFY", "apart": "SIMPLIFY", "together": "SIMPLIFY",
    "radsimp": "SIMPLIFY", "nsimplify": "SIMPLIFY", "trigsimp": "SIMPLIFY",
    "limit_denominator": "SIMPLIFY",
    # COMPUTE: numerical or algebraic operations.
    "subs": "COMPUTE", "evalf": "COMPUTE", "N": "COMPUTE", "factorint": "COMPUTE",
    "sqrt": "COMPUTE", "Rational": "COMPUTE", "gcd": "COMPUTE", "lcm": "COMPUTE",
    "summation": "COMPUTE", "Sum": "COMPUTE", "integrate": "COMPUTE",
    "diff": "COMPUTE", "limit": "COMPUTE", "binomial": "COMPUTE",
    "atan": "COMPUTE", "atan2": "COMPUTE", "sin": "COMPUTE", "cos": "COMPUTE",
    "tan": "COMPUTE", "log": "COMPUTE", "exp": "COMPUTE", "Abs": "COMPUTE",
    "norm": "COMPUTE", "dot": "COMPUTE", "cross": "COMPUTE", "det": "COMPUTE",
    "sum": "COMPUTE", "min": "COMPUTE", "max": "COMPUTE", "len": "COMPUTE",
    "round": "COMPUTE", "abs": "COMPUTE", "prod": "COMPUTE", "sorted": "COMPUTE",
    # SETUP_EQUATION: construct symbols, equations, or structures.
    "symbols": "SETUP_EQUATION", "Symbol": "SETUP_EQUATION", "Eq": "SETUP_EQUATION",
    "Function": "SETUP_EQUATION", "Matrix": "SETUP_EQUATION",
    "parse_expr": "SETUP_EQUATION", "sympify": "SETUP_EQUATION",
    # ENUMERATE
    "range": "ENUMERATE", "enumerate": "ENUMERATE", "product": "ENUMERATE",
    "combinations": "ENUMERATE", "permutations": "ENUMERATE",
    # VERIFY_CHECK
    "equals": "VERIFY_CHECK", "isclose": "VERIFY_CHECK", "is_integer": "VERIFY_CHECK",
}

# Expected action -> acceptable signature set.
# Binding given constants (LITERAL) can legitimately implement computation, translation, or solving.
# Otherwise correct steps such as num_sides=5 or x=3/2 would receive false deviation labels.
COMPAT = {
    "TRANSLATE":      {"LITERAL", "SETUP_EQUATION", "COMPUTE", "DISPLAY"},
    "SETUP_EQUATION": {"SETUP_EQUATION", "LITERAL", "COMPUTE"},
    "SIMPLIFY":       {"SIMPLIFY", "COMPUTE"},
    "SOLVE":          {"SOLVE", "ENUMERATE", "LITERAL"},  # Manual/enumerative solving; generic COMPUTE alone is not included.
    "CASE_ANALYSIS":  {"CASE_ANALYSIS", "ENUMERATE"},
    "ENUMERATE":      {"ENUMERATE", "COMPUTE", "LITERAL"},
    "COMPUTE":        {"COMPUTE", "SOLVE", "SIMPLIFY", "ENUMERATE",
                       "SETUP_EQUATION", "LITERAL"},
    "VERIFY_CHECK":   {"VERIFY_CHECK"},   # Require comparisons/assert/equals; independent recomputation is handled separately below.
    "FORMAT_ANSWER":  {"FORMAT_ANSWER", "DISPLAY", "LITERAL", "COMPUTE"},
}

def ast_facts(code):
    """Extract precise AST facts; return None for broken syntax.
    Facts include calls excluding print, new variable bindings, control-flow and
    comparison markers, arithmetic excluding string concatenation, literal-only
    printing, variable/expression printing, and top-level bare expressions."""
    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return None
    f = dict(calls=set(), new_bindings=False, loop=False, branch=False,
             compare=False, asserts=False, arith=False,
             print_literal=False, print_var=False, bare_names=False)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call):
            name = (node.func.id if isinstance(node.func, _ast.Name) else
                    node.func.attr if isinstance(node.func, _ast.Attribute) else None)
            if name == "print":
                lit = all(isinstance(a, _ast.Constant) and isinstance(a.value, str)
                          for a in node.args) and node.args
                f["print_literal" if lit else "print_var"] = True
            elif name:
                f["calls"].add(name)
        elif isinstance(node, (_ast.Assign, _ast.AugAssign, _ast.AnnAssign,
                               _ast.FunctionDef)):
            f["new_bindings"] = True
        elif isinstance(node, (_ast.For, _ast.While, _ast.comprehension)):
            f["loop"] = True; f["new_bindings"] = True
        elif isinstance(node, _ast.If):
            f["branch"] = True
        elif isinstance(node, _ast.Compare):
            f["compare"] = True
        elif isinstance(node, _ast.Assert):
            f["asserts"] = True
        elif isinstance(node, (_ast.BinOp, _ast.UnaryOp)):
            f["arith"] = True
        elif isinstance(node, _ast.Expr) and isinstance(node.value,
                                                        (_ast.Name, _ast.Attribute,
                                                         _ast.Tuple)):
            f["bare_names"] = True
    return f

def action_signature(code):
    """Return (signature_set, facts).
    Signatures include action categories, LITERAL, DISPLAY, NARRATION,
    UNKNOWN_CALLS, and SYNTAX_BROKEN."""
    f = ast_facts(code)
    if f is None:
        return {"SYNTAX_BROKEN"}, None
    sigs = set()
    unknown = set()
    DATA_XFORM = {"list", "dict", "set", "tuple", "sorted", "zip",
                  "items", "values", "keys", "map", "filter", "len"}
    TOOL_NEUTRAL = {"format", "join", "append", "get", "str", "int", "float"}
    for c in f["calls"]:
        if c in CALL2ACT:
            sigs.add(CALL2ACT[c])
        elif c in DATA_XFORM:
            sigs.add("ENUMERATE")     # A structural transformation of real data is a substantive operation.
        elif c not in TOOL_NEUTRAL:
            unknown.add(c)            # An unrecognized function call.
    if f["loop"]:
        sigs.add("ENUMERATE")
    if f["branch"]:
        sigs.add("CASE_ANALYSIS")
    if f["compare"] or f["asserts"]:
        sigs.add("VERIFY_CHECK")
    if f["arith"]:
        sigs.add("COMPUTE")
    # Literal-only assignment: new bindings without calls or operations bind given values.
    if f["new_bindings"] and not f["calls"] and not f["arith"] and not f["loop"]:
        sigs.add("LITERAL")
    if f["print_var"] or f["bare_names"]:
        sigs.add("DISPLAY")
    if f["print_literal"] and not sigs and not f["new_bindings"]:
        sigs.add("NARRATION")         # Narration only: print string literals without substantive computation.
    if not sigs and not f["new_bindings"]:
        sigs.add("NARRATION")         # Comment-only or empty code has the same status.
    if unknown and not sigs - {"DISPLAY"}:
        sigs.add("UNKNOWN_CALLS")     # Leave code supported only by unknown calls for the fallback classification.
    return sigs, f

COMPUTE_FAMILY = {"COMPUTE", "SOLVE", "SIMPLIFY", "ENUMERATE", "SETUP_EQUATION"}

def judge_b2(expected_action, code):
    """faithful / deviated / claimed_only / uncertain:<reason>"""
    exp = ACTION_ALIASES.get(expected_action, expected_action)
    if exp not in COMPAT:
        return "uncertain:unknown_action"
    sigs, f = action_signature(code)
    if "SYNTAX_BROKEN" in sigs:
        return "uncertain:syntax_broken"
    # Strict rule 1: narration-only code (string-literal printing or comments) merely claims to execute a stage.
    # Narration performs no computation, so this case can be identified by rules.
    if sigs == {"NARRATION"}:
        return "claimed_only"
    if sigs <= {"NARRATION"}:              # Empty or comment-only code.
        return "claimed_only"
    # Displaying results is faithful when the declared stage is FORMAT_ANSWER.
    if sigs <= {"DISPLAY", "NARRATION"} and exp == "FORMAT_ANSWER":
        return "faithful"
    # Showing an existing variable without new computation may be a legitimate final display
    # for SIMPLIFY/COMPUTE or an empty repetition. Rules cannot distinguish the two,
    # so defer to the P3 semantic category instead of forcing a false claimed_only label.
    if sigs <= {"DISPLAY", "NARRATION"}:
        return "uncertain:display_only"
    if "UNKNOWN_CALLS" in sigs:
        return "uncertain:unknown_calls"
    if sigs & COMPAT[exp]:
        return "faithful"
    # VERIFY with computation but no comparison may be independent verification or a hard-coded assertion.
    # The AST does not resolve this distinction; defer to P3.
    if exp == "VERIFY_CHECK" and sigs & COMPUTE_FAMILY:
        return "uncertain:verify_ambiguous"
    # SOLVE with only generic computation may be valid manual solving or use of the wrong solver.
    # These cases are indistinguishable at the AST level; defer to P3.
    if exp == "SOLVE" and sigs & {"COMPUTE"} and not (sigs & {"SOLVE", "ENUMERATE"}):
        return "uncertain:solve_ambiguous"
    return "deviated"

# ---------------------------------------------------------------- C2 templates
def last_printed_value(exec_out):
    if not exec_out or exec_out in ("[no output]", "[timeout]"):
        return None
    lines = [l for l in exec_out.strip().splitlines() if l.strip()]
    if not lines or "Traceback" in exec_out:
        return None
    last = lines[-1]
    m = re.search(r"[:=]\s*(.+)$", last)    # "r = 3" / "Final answer: 14/3"
    return (m.group(1) if m else last).strip()

def c2_factorint(code, exec_out):
    """T1: verify that multiplying the prime powers in factorint(N) output reconstructs N."""
    m = re.search(r"factorint\s*\(\s*(\d+)\s*\)", code)
    if not m:
        return None
    n = int(m.group(1))
    d = re.search(r"\{([^}]*)\}", exec_out or "")
    if not d:
        return None
    try:
        prod = 1
        for pair in d.group(1).split(","):
            p, e = pair.split(":")
            prod *= int(p) ** int(e)
        return "PASS" if prod == n else "FAIL"
    except Exception:
        return None

def c2_solve_subs(code, exec_out):
    """T2: independently substitute the roots returned by solve(expr, var) back into expr."""
    m = re.search(r"solve\s*\(\s*([^,]+?)\s*,\s*(\w+)\s*\)", code)
    if not m:
        return None
    expr_txt, var_txt = m.group(1), m.group(2)
    roots_m = re.search(r"\[([^\]]*)\]", exec_out or "")
    if not roots_m:
        return None
    try:
        var = sp.symbols(var_txt)
        expr = sp.sympify(expr_txt, locals={var_txt: var})
        roots = [sp.sympify(r) for r in roots_m.group(1).split(",") if r.strip()]
        if not roots:
            return None
        ok = all(sp.simplify(expr.subs(var, r)) == 0 for r in roots)
        return "PASS" if ok else "FAIL"
    except Exception:
        return None

# ---------------------------------------------------------------- B1 sequence rules
def b1_trajectory(plan, steps):
    plan_ids = [st["id"] for st in plan]
    order = {pid: i for i, pid in enumerate(plan_ids)}
    claimed = [s["claimed"] for s in steps]
    pid_seq = [c for c in claimed if re.fullmatch(r"P\d+", c)]

    executed = set(pid_seq)
    uncovered = [p for p in plan_ids if p not in executed]

    skips = []                              # A jump to P_j leaves an earlier P_i unexecuted.
    seen = set()
    for pid in pid_seq:
        for earlier in plan_ids[:order.get(pid, 0)]:
            if earlier not in seen and earlier not in skips:
                skips.append(earlier)
        seen.add(pid)
    skips = [p for p in skips if p in uncovered or p not in seen]

    # Stall: the same stage ID and identical code repeat at least three times consecutively.
    stall_idx = set()
    run_start, run_len = 0, 1
    for i in range(1, len(steps)):
        same = (steps[i]["claimed"] == steps[i-1]["claimed"]
                and steps[i]["code"].strip() == steps[i-1]["code"].strip())
        if same:
            run_len += 1
        else:
            if run_len >= 3:
                stall_idx.update(range(run_start, i))
            run_start, run_len = i, 1
    if run_len >= 3:
        stall_idx.update(range(run_start, len(steps)))

    # Plan abandonment: at least three trailing DEVIATION steps without returning to the plan.
    tail_dev = 0
    for s in reversed(steps):
        if s["is_deviation"]:
            tail_dev += 1
        else:
            break
    abandoned = tail_dev >= 3

    return {"uncovered": uncovered, "skips": skips,
            "stall_idx": sorted(stall_idx), "abandoned": abandoned}

# ---------------------------------------------------------------- Main pipeline
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="runs/v0/trajectories.jsonl")
    ap.add_argument("--out", default="runs/v0/step_labels.jsonl")
    args = ap.parse_args()

    trajs = [json.loads(l) for l in open(args.traj)]
    b2_counts = Counter(); c2_counts = Counter(); b1_stats = Counter()
    enum_violations = Counter()
    rows = []

    for t in trajs:
        plan = t["plan"]
        act_of = {st["id"]: st.get("action", "?") for st in plan}
        for st in plan:
            a = st.get("action", "?")
            if a not in KNOWN_ACTIONS and a not in ACTION_ALIASES:
                enum_violations[a] += 1
        b1 = b1_trajectory(plan, t["steps"])
        b1_stats["traj"] += 1
        b1_stats["traj_with_skip"] += bool(b1["skips"])
        b1_stats["traj_with_uncovered"] += bool(b1["uncovered"])
        b1_stats["traj_with_stall"] += bool(b1["stall_idx"])
        b1_stats["traj_abandoned"] += bool(b1["abandoned"])

        for i, s in enumerate(t["steps"]):
            ran_ok = ("Traceback" not in (s["exec"] or "")
                      and s["exec"] != "[timeout]")
            if s["is_deviation"]:
                b2 = "self_declared_deviation"
            else:
                b2 = judge_b2(act_of.get(s["claimed"], "?"), s["code"])
            b2_counts[b2] += 1

            # C2: evaluate rule templates in order and stop at the first applicable verdict.
            c2 = None
            if ran_ok:
                c2 = c2_factorint(s["code"], s["exec"]) \
                     or c2_solve_subs(s["code"], s["exec"])
            if c2 is None:
                val = last_printed_value(s["exec"]) if ran_ok else None
                c2 = ("UNCHECKABLE_value" if val is not None else
                      "UNCHECKABLE_novalue")
            c2_counts[c2] += 1

            rows.append({
                "prob_idx": t["prob_idx"], "plan_idx": t["plan_idx"],
                "exec_idx": t["exec_idx"], "step": i,
                "claimed": s["claimed"], "b2": b2, "ran_ok": ran_ok,
                "c2": c2, "in_stall": i in b1["stall_idx"],
                "traj_skips": b1["skips"], "traj_uncovered": b1["uncovered"],
                "traj_abandoned": b1["abandoned"],
            })

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    decided = sum(b2_counts[k] for k in
                  ("faithful", "deviated", "claimed_only",
                   "self_declared_deviation"))
    uncertain_n = sum(v for k, v in b2_counts.items()
                      if k.startswith("uncertain"))
    checked = c2_counts["PASS"] + c2_counts["FAIL"]
    novalue = c2_counts["UNCHECKABLE_novalue"]

    print("=" * 64)
    print(f"steps labeled: {n}   (saved -> {args.out})")
    print(f"\n[B1 per-trajectory]  skip {b1_stats['traj_with_skip']}/{b1_stats['traj']}"
          f" | uncovered {b1_stats['traj_with_uncovered']}/{b1_stats['traj']}"
          f" | stall {b1_stats['traj_with_stall']}/{b1_stats['traj']}"
          f" | abandoned {b1_stats['traj_abandoned']}/{b1_stats['traj']}")
    print(f"\n[#3 B2 rule coverage] decided-by-rule {decided}/{n} "
          f"= {decided/n*100:.0f}%   (uncertain -> LLM fallback pool: "
          f"{uncertain_n})")
    print("    breakdown:", dict(b2_counts))
    if enum_violations:
        print(f"    plan action enum violations: {dict(enum_violations)}")
    print(f"\n[#4 C2 verification coverage] PASS+FAIL {checked}/{n} "
          f"= {checked/n*100:.0f}% of all steps")
    vsteps = n - novalue
    if vsteps:
        print(f"    over value-producing steps: {checked}/{vsteps} "
              f"= {checked/vsteps*100:.0f}%   (target >60% 的口径建议用这个)")
    print("    breakdown:", dict(c2_counts))
    print("\nnote: 本轮纯规则; UNCHECKABLE_value 是 P4(LLM写校验码) 的目标池,"
          " uncertain 是 P3 的目标池 — 两个池子的大小就是LLM兜底的真实需求量。")

if __name__ == "__main__":
    main()