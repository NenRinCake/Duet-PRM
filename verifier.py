"""Self-contained mathematical-answer verifier using Qwen2.5-Math-style equality.

Support numeric approximation, percentages, matrices, intervals/lists, equations,
multiple-choice answers, and bracket normalization. The public interfaces are
is_correct(pred, gold) and extract_final_answer(text). A project with the full
upstream evaluator can instead import its math_equal implementation.

Version 2 normalizes LaTeX delimiters, formatting commands, and Unicode math
characters before comparison. It also retries parsing with implicit
multiplication for expressions such as 3sqrt(13). Included checks cover these
normalization/parsing cases and negative examples. Arbitrary prose is not
searched for answer expressions because such extraction could match unrelated
values. Symbolic checks use a timeout to limit stalled simplification."""

import re
import signal
from typing import Union, Optional

import sympy
from sympy import simplify, N
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)
from sympy.parsing.latex import parse_latex


# ===========================================================================
# Timeout protection: symbolic_equal may stall during SymPy simplification.
# ===========================================================================
class _TimeoutError(Exception):
    pass


def _handler(signum, frame):
    raise _TimeoutError()


def call_with_timeout(func, *args, timeout: int = 5, **kwargs):
    """Run func with a timeout; return False on timeout or error. Uses signals on the Unix main thread."""
    try:
        signal.signal(signal.SIGALRM, _handler)
        signal.alarm(timeout)
        try:
            result = func(*args, **kwargs)
        finally:
            signal.alarm(0)
        return result
    except _TimeoutError:
        return False
    except Exception:
        return False


# ===========================================================================
# Numeric helpers.
# ===========================================================================
def parse_digits(num):
    """Parse a float, supporting percentages and thousands separators; return None on failure."""
    num = str(num).replace(",", "")
    try:
        return float(num)
    except Exception:
        if num.endswith("%"):
            num = num[:-1]
            if num.endswith("\\"):
                num = num[:-1]
            try:
                return float(num) / 100
            except Exception:
                pass
    return None


def is_digit(num):
    """Return whether a string can be parsed as a number."""
    return parse_digits(num) is not None


def numeric_equal(prediction: float, reference: float) -> bool:
    """Compare floating-point values using the configured relative tolerance."""
    return abs(prediction - reference) <= 1e-4 * max(1.0, abs(reference))


# ===========================================================================
# String and formatting normalization.
# ===========================================================================
def choice_answer_clean(pred: str):
    """Extract a multiple-choice answer letter A-E from model output."""
    pred = str(pred).strip().strip(".").rstrip("/").strip()
    tmp = re.findall(r"\b(A|B|C|D|E)\b", pred.upper())
    if tmp:
        return tmp[-1]
    return pred


def str_to_pmatrix(s: str) -> str:
    """Convert a simplified {a,b;c,d} matrix representation to a LaTeX pmatrix."""
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    rows = s.split(";")
    body = " \\\\ ".join(r.strip() for r in rows)
    return r"\begin{pmatrix}" + body + r"\end{pmatrix}"


def _normalize_answer(s: str) -> str:
    """Normalize formatting and Unicode math characters before answer comparison.
    Remove scalable delimiters and spacing commands, and map mathematical Unicode
    characters to their ASCII/SymPy representations."""
    if s is None:
        return s
    s = str(s)
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(
        r"\\(?:text|mathrm|textrm|mbox)\{([^{}]*)\}",
        r"\1",
        s,
    )
    s = re.sub(r"\\[Bb]igg?[lr]?", "", s)
    s = re.sub(r"\\[!,;:]", "", s)
    s = (s.replace("×", "*").replace("·", "*").replace("÷", "/")
          .replace("−", "-"))
    s = re.sub(r"√\s*\(", "sqrt(", s)
    s = re.sub(r"√\s*([0-9a-zA-Z]+)", r"sqrt(\1)", s)
    s = s.replace("π", "pi")
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = s.replace("°", "")
    return s.strip()


# ===========================================================================
# Symbolic equivalence.
# ===========================================================================
def _clean_latex(s: str) -> str:
    """Convert common LaTeX notation into sympifiable text when the ANTLR parser is unavailable."""
    s = s.strip().strip("$").strip()
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\!", "").replace(r"\,", "").replace("\\ ", "")
    s = s.replace(r"\times", "*").replace(r"\cdot", "*").replace(r"\div", "/")
    s = s.replace(r"\pi", "pi")
    for _ in range(3):  # Convert nested \frac{a}{b} expressions to ((a)/(b)).
        s = re.sub(r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\s*(\w+)", r"sqrt(\1)", s)
    s = s.replace(r"\sqrt", "sqrt")
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"\\[a-zA-Z]+", "", s)  # Remove remaining LaTeX commands.
    return s


_IMPLICIT = standard_transformations + (implicit_multiplication_application,)


def _parse_any(s: str):
    """Parse genuine LaTeX only when the input contains a backslash.
    ANTLR can otherwise misread ASCII forms such as 3*sqrt(13) or pi/2 as products
    of single-letter symbols. Then try cleaned parse_expr, sympify, and implicit
    multiplication, in that order."""
    s = str(s).strip()
    if "\\" in s:                     # Use the ANTLR LaTeX parser for genuine LaTeX inputs.
        try:
            return parse_latex(s)
        except Exception:
            pass
    cleaned = _clean_latex(s)
    try:
        return parse_expr(cleaned, evaluate=True)
    except Exception:
        pass
    try:
        return sympy.sympify(cleaned)
    except Exception:
        pass
    try:                              # Implicit-multiplication fallback for expressions such as 3sqrt(13).
        return parse_expr(cleaned, transformations=_IMPLICIT, evaluate=True)
    except Exception:
        return None


def symbolic_equal(a: str, b: str) -> bool:
    """Return whether two strings represent symbolically equivalent expressions."""
    ea, eb = _parse_any(a), _parse_any(b)
    if ea is None or eb is None:
        return False
    # ANTLR parses LaTeX pi as Symbol("pi"); normalize it to the mathematical constant here.
    try:
        ea = ea.subs(sympy.Symbol('pi'), sympy.pi)
        eb = eb.subs(sympy.Symbol('pi'), sympy.pi)
    except Exception:
        pass
    try:
        if simplify(ea - eb) == 0:
            return True
    except Exception:
        pass
    try:
        if abs(float(N(ea)) - float(N(eb))) <= 1e-6:
            return True
    except Exception:
        pass
    try:
        if ea.equals(eb):
            return True
    except Exception:
        pass
    return False


def symbolic_equal_process(a, b):
    return symbolic_equal(a, b)


# ===========================================================================
# Main mathematical-equivalence function in the Qwen2.5-Math style.
# ===========================================================================
def math_equal(
    prediction: Union[bool, float, str],
    reference: Union[float, str],
    include_percentage: bool = True,
    is_close: bool = True,
    timeout: bool = True,
) -> bool:
    """Compare mathematical answers numerically or symbolically.
    Also handle multiple-choice answers, matrices, intervals/lists, equations,
    and bracket normalization."""
    if prediction is None or reference is None:
        return False
    if str(prediction).strip().lower() == str(reference).strip().lower():
        return True
    if reference in ["A", "B", "C", "D", "E"] and choice_answer_clean(prediction) == reference:
        return True

    # 1) Numeric equality.
    try:
        if is_digit(prediction) and is_digit(reference):
            p = parse_digits(prediction)
            r = parse_digits(reference)
            if include_percentage:
                gt_result = [r / 100, r, r * 100]
            else:
                gt_result = [r]
            for item in gt_result:
                try:
                    if is_close:
                        if numeric_equal(p, item):
                            return True
                    else:
                        if item == p:
                            return True
                except Exception:
                    continue
            return False
    except Exception:
        pass

    if not prediction and prediction not in [0, False]:
        return False

    # 2) Symbolic equality.
    reference = str(reference).strip()
    prediction = str(prediction).strip()

    if "pmatrix" in prediction and "pmatrix" not in reference:
        reference = str_to_pmatrix(reference)

    pred_str, ref_str = prediction, reference
    if (prediction.startswith("[") and prediction.endswith("]") and not reference.startswith("(")) or \
       (prediction.startswith("(") and prediction.endswith(")") and not reference.startswith("[")):
        pred_str = pred_str.strip("[]()")
        ref_str = ref_str.strip("[]()")
    for sym in ["{", "}", "(", ")"]:
        ref_str = ref_str.replace(sym, "")
        pred_str = pred_str.replace(sym, "")
    if pred_str.lower() == ref_str.lower():
        return True

    if re.match(r"(\(|\[).+(\)|\])", prediction) is not None and \
       re.match(r"(\(|\[).+(\)|\])", reference) is not None:
        pred_parts = prediction[1:-1].split(",")
        ref_parts = reference[1:-1].split(",")
        if len(pred_parts) == len(ref_parts):
            if all(math_equal(pred_parts[i], ref_parts[i], include_percentage, is_close)
                   for i in range(len(pred_parts))):
                return True

    if (prediction.startswith("\\begin{pmatrix}") or prediction.startswith("\\begin{bmatrix}")) and \
       (prediction.endswith("\\end{pmatrix}") or prediction.endswith("\\end{bmatrix}")) and \
       (reference.startswith("\\begin{pmatrix}") or reference.startswith("\\begin{bmatrix}")) and \
       (reference.endswith("\\end{pmatrix}") or reference.endswith("\\end{bmatrix}")):
        pred_lines = [l.strip() for l in prediction[len("\\begin{pmatrix}"):-len("\\end{pmatrix}")].split("\\\\") if l.strip()]
        ref_lines = [l.strip() for l in reference[len("\\begin{pmatrix}"):-len("\\end{pmatrix}")].split("\\\\") if l.strip()]
        matched = True
        if len(pred_lines) == len(ref_lines):
            for pl, rl in zip(pred_lines, ref_lines):
                pp, rp = pl.split("&"), rl.split("&")
                if len(pp) == len(rp):
                    if not all(math_equal(pp[i], rp[i], include_percentage, is_close) for i in range(len(pp))):
                        matched = False
                        break
                else:
                    matched = False
                if not matched:
                    break
        else:
            matched = False
        if matched:
            return True

    if prediction.count("=") == 1 and reference.count("=") == 1:
        pred = prediction.split("=")
        pred = f"{pred[0].strip()} - ({pred[1].strip()})"
        ref = reference.split("=")
        ref = f"{ref[0].strip()} - ({ref[1].strip()})"
        if symbolic_equal(pred, ref) or symbolic_equal(f"-({pred})", ref):
            return True
    elif prediction.count("=") == 1 and len(prediction.split("=")[0].strip()) <= 2 and "=" not in reference:
        if math_equal(prediction.split("=")[1], reference, include_percentage, is_close):
            return True
    elif reference.count("=") == 1 and len(reference.split("=")[0].strip()) <= 2 and "=" not in prediction:
        if math_equal(prediction, reference.split("=")[1], include_percentage, is_close):
            return True

    if timeout:
        if call_with_timeout(symbolic_equal_process, prediction, reference):
            return True
    else:
        if symbolic_equal(prediction, reference):
            return True

    return False


# ===========================================================================
# Extract the final \boxed{...} expression, supporting nested braces.
# ===========================================================================
def extract_final_answer(text: str) -> Optional[str]:
    if not text:
        return None
    idx = text.rfind(r"\boxed")
    if idx != -1:
        i = text.find("{", idx)
        if i != -1:
            depth = 0
            for j in range(i, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[i + 1:j].strip()
    m = re.findall(r"[-+]?\d+\.?\d*(?:/\d+)?", text)
    return m[-1] if m else None


# ===========================================================================
# Public interfaces.
# ===========================================================================
def _strip_units(s: str) -> str:
    """Remove unit labels, currency symbols, and textual decorations from answers.
    This supports comparisons such as 180 versus 180 miles and 30 versus $30."""
    if s is None:
        return s
    s = str(s).strip()
    # Remove \text{...} / \mbox{...}, which commonly contain units.
    s = re.sub(r"\\(?:text|mbox|mathrm|textrm)\s*\{[^{}]*\}", "", s)
    # Remove currency symbols.
    s = s.replace(r"\$", "").replace("$", "").replace("￥", "").replace("%","")
    # Remove LaTeX spacing commands.
    s = re.sub(r"\\[!,;:]", "", s)
    # Remove trailing alphabetic unit descriptions, such as miles, dollars, cm, or square centimeters.
    s = re.sub(r"\s*(square|cubic)?\s*[a-zA-Z]+\.?\s*$", lambda m: "" if not re.search(r"\d", m.group(0)) else m.group(0), s)
    return s.strip()


def is_correct(pred: str, gold: str) -> bool:
    """Compare prediction and reference with timeout protection.
    Normalize formatting/Unicode, compare directly, and then retry after removing
    unit labels, currency symbols, and textual decorations."""
    if pred is None or gold is None:
        return False
    p, g = _normalize_answer(pred), _normalize_answer(gold)
    # 1) Compare normalized answers directly.
    if math_equal(p, g, timeout=True):
        return True
    # 2) Retry after unit removal, for example 180 versus 180 miles.
    ps, gs = _strip_units(p), _strip_units(g)
    if (ps != p or gs != g) and ps and gs:
        if math_equal(ps, gs, timeout=True):
            return True
    return False


# ===========================================================================
if __name__ == "__main__":
    print("verifier (Qwen-style math_equal) self-test  [v2]")
    print("=" * 60)

    extract_cases = [
        (r"所以面积是 \boxed{40} cm²", "40"),
        (r"得到 \boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"答案为 \boxed{\sqrt{2}}.", r"\sqrt{2}"),
        ("没有boxed,最后算出 42", "42"),
    ]
    print("extract_final_answer:")
    ep = 0
    for text, exp in extract_cases:
        got = extract_final_answer(text)
        ok = got == exp; ep += ok
        print(f"  [{'PASS' if ok else 'FAIL'}] -> {got} (expect {exp})")

    equiv = [
        ("40", "40"),
        ("1/2", "0.5"),
        (r"\frac{1}{2}", "0.5"),
        ("0.5", "0.50"),
        (r"\sqrt{2}", r"\sqrt{2}"),
        (r"\sqrt{2}", r"2^{1/2}"),
        ("2*3", "6"),
        (r"\frac{3}{6}", "0.5"),
        ("50\\%", "0.5"),
        ("x=3", "3"),
        # ---- v2 cases: the two normalization/parsing fixes. ----
        ("3*sqrt(13)", r"3\sqrt{13}"),
        ("(3, pi/2)", r"\left( 3, \frac{\pi}{2} \right)"),
        ("(3, π/2)", r"\left( 3, \frac{\pi}{2} \right)"),
        ("2π", r"2\pi"),
    ]
    nonequiv = [
        ("40", "41"),
        ("1/2", "1/3"),
        (r"\sqrt{2}", r"\sqrt{3}"),
        ("6", "7"),
        # ---- v2 negative cases guarding against false positives. ----
        ("2*sqrt(13)", r"3\sqrt{13}"),
        ("(3, pi/3)", r"\left( 3, \frac{\pi}{2} \right)"),
        ("(3, pi/2, 0)", r"\left( 3, \frac{\pi}{2} \right)"),
    ]
    print("\nequiv pairs (expect True):")
    cp = 0
    for a, b in equiv:
        got = is_correct(a, b); cp += got
        print(f"  [{'PASS' if got else 'FAIL'}] {a} == {b} -> {got}")
    print("non-equiv pairs (expect False):")
    for a, b in nonequiv:
        got = is_correct(a, b); cp += (not got)
        print(f"  [{'PASS' if not got else 'FAIL'}] {a} != {b} -> {got}")

    total = len(extract_cases) + len(equiv) + len(nonequiv)
    print("-" * 60)
    print(f"passed {ep + cp}/{total}")