"""Bounded interpreter for the two-register Python subset used by AgentCoder."""
import ast
import operator

BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
       ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge}


def integer(value):
    if type(value) is not int or abs(value) > 10**15:
        raise ValueError("expected an integer within ±10^15")
    return value


def expression(node):
    """Compile a small expression to pure functions. Never run model source."""
    if isinstance(node, ast.Constant):
        value = integer(node.value)
        return lambda env: value
    if isinstance(node, ast.Name) and node.id in ("s", "t", "x", "i"):
        return lambda env: env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = expression(node.operand)
        return lambda env: integer(-operand(env))
    if isinstance(node, ast.BinOp) and type(node.op) in BIN:
        left, right = expression(node.left), expression(node.right)
        op = BIN[type(node.op)]
        return lambda env: integer(op(left(env), right(env)))
    if (isinstance(node, ast.Compare) and len(node.ops) == 1
            and type(node.ops[0]) in CMP):
        left, right = expression(node.left), expression(node.comparators[0])
        op = CMP[type(node.ops[0])]
        return lambda env: op(left(env), right(env))
    if isinstance(node, ast.IfExp):
        test, yes, no = map(expression, (node.test, node.body, node.orelse))
        return lambda env: yes(env) if test(env) else no(env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        funcs = {"abs": (abs, 1), "max": (max, 2), "min": (min, 2)}
        if node.func.id in funcs:
            func, arity = funcs[node.func.id]
            if len(node.args) == arity:
                args = [expression(a) for a in node.args]
                return lambda env: integer(func(*(f(env) for f in args)))
    raise ValueError(f"unsupported expression: {ast.dump(node)[:150]}")


def program(plan):
    init, steps = plan["init"], plan["step"]
    if not isinstance(init, list) or len(init) != 2:
        raise ValueError("expected two initial values")
    if not isinstance(steps, list) or len(steps) != 2:
        raise ValueError("expected two update expressions")
    a, b = map(integer, init)
    updates = []
    for src in steps:
        if not isinstance(src, str) or len(src) > 240:
            raise ValueError("bad expression length")
        tree = ast.parse(src, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 80:
            raise ValueError("expression too large")
        expression(tree.body)
        updates.append(ast.unparse(tree.body))
    return (f"def solve(xs):\n    s, t = {a}, {b}\n"
            f"    for i, x in enumerate(xs):\n"
            f"        s, t = {updates[0]}, {updates[1]}\n    return s\n")


def parse_source(source):
    """Require the exact function skeleton, including the loop and return."""
    if not isinstance(source, str) or len(source) > 1400:
        raise ValueError("bad source length")
    tree = ast.parse(source)
    try:
        assign, loop, _ = tree.body[0].body
        [update] = loop.body
        plan = {"init": [ast.literal_eval(n) for n in assign.value.elts],
                "step": [ast.unparse(n) for n in update.value.elts]}
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("expected a two-register solve(xs) loop") from exc
    if ast.dump(tree) != ast.dump(ast.parse(program(plan))):
        raise ValueError("unexpected code outside the loop template")
    return plan


def simulate(plan, xs):
    program(plan)
    s, t = plan["init"]
    first, second = [expression(ast.parse(src, mode="eval").body) for src in plan["step"]]
    trace = []
    for i, x in enumerate(xs):
        env = {"s": s, "t": t, "x": integer(x), "i": i}
        s, t = integer(first(env)), integer(second(env))
        trace.append([i, x, s, t])
    return s, trace
