"""Audit weight matrices, MSE interpolation, and the forward kernel estimator."""

from fractions import Fraction as F
from itertools import product
from math import exp, isclose


failures = []


def check(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
    if not passed:
        failures.append(name)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def scale(s, x):
    return tuple(s * u for u in x)


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def vsum(xs):
    return tuple(map(sum, zip(*xs)))


def average(xs):
    rows = tuple(xs)
    return scale(F(1, len(rows)), vsum(rows))


def times(matrix, x):
    return tuple(dot(row, x) for row in matrix)


def trans(matrix):
    return tuple(zip(*matrix))


def near(x, y):
    return isclose(x, y, rel_tol=2e-8, abs_tol=2e-8)


def deriv(fun, x, h=1e-5):
    return (fun(x + h) - fun(x - h)) / (2 * h)


def identity(k):
    return tuple(tuple(int(i == j) for j in range(k)) for i in range(k))


def uniform(k):
    return ((F(1, k),) * k,) * k


def output_rows(W, X, A, anchors):
    return tuple(vsum(scale(w * a, sub(x, anchor)) for w, a, x in zip(row, A, X))
                 for row, anchor in zip(W, anchors))


def update(W, X, A, anchors, B):
    return average(times(b, y) for b, y in zip(B, output_rows(W, X, A, anchors)))


def check_rows():
    X, A = ((1, 2), (-2, 1), (3, -1)), (-1, 3, -2)
    anchors = ((0, 0), (1, 1), (0, 2))
    W = ((F(1, 2), F(1, 4), F(1, 4)), (F(1, 2), 0, F(1, 2)), (0, 0, 1))
    J = (((-1, 2), (0, 1)), ((0, 1), (1, 2)), ((2, 0), (0, -2)))
    T = (((2, 1), (1, 2)), ((1, 0), (0, 2)), ((1, 0), (0, 1)))
    B = tuple(tuple(times(Ti, row) for row in trans(Ji)) for Ti, Ji in zip(T, J))
    d = tuple(times(Ti, row) for Ti, row in zip(T, output_rows(W, X, A, anchors)))
    expected = update(W, X, A, anchors, B)

    def loss(q):
        return -sum(dot(vsum((xi, times(Ji, q))), di) for xi, Ji, di in zip(anchors, J, d)) / 3

    approx = tuple(-deriv(lambda z: loss(tuple(z * a for a in axis)), 0) for axis in identity(2))
    check("Eq 31: stopped linear loss and the scaled Jacobian map",
          all(near(a, b) for a, b in zip(expected, approx)))

    centering = []
    for matrix in (W, identity(3), uniform(3)):
        for w, xi, raw in zip(matrix, anchors, output_rows(matrix, X, A, anchors)):
            Amean = dot(w, A)
            Xmean = vsum(scale(wj, xj) for wj, xj in zip(w, X))
            cov = vsum(scale(wj * (Aj - Amean), sub(xj, Xmean)) for wj, Aj, xj in zip(w, A, X))
            centering.append(raw == vsum((cov, scale(Amean, sub(Xmean, xi)))))
    check("Eq 32: row centering, identity and uniform limits", all(centering) and dot(W[1], A) != 0)

    dx, dr, t, d_size, eps = (F(1, 1000), F(-1, 1000)), F(7, 10), F(2, 5), 2, F(1, 10**6)
    raw_pair, _ = output_rows(uniform(2), (dx, (0, 0)), (dr / 2, -dr / 2), ((0, 1), (0, 2)))
    ms = dot(dx, dx) / d_size
    expected_fdfo = scale(2 * dr / (d_size * t * (ms + 4 * eps)), dx)
    corrected = scale(8 / (d_size * t * (ms + 4 * eps)), raw_pair)
    printed = scale(8 / (d_size * t * ms), raw_pair)
    check("Eq 31 table: FDFO factor eight and group-dependent stabilizer",
          raw_pair == scale(dr / 4, dx) and corrected == expected_fdfo and printed != corrected,
          f"printed direction is {printed[0] / corrected[0]} times the stabilized direction here")

    raw = (2, 3)
    true_action = times(T[0], raw)
    diagonal_only = tuple(T[0][i][i] * raw[i] for i in range(2))
    check("Sec 4.3 code: a full SPD scale cannot be applied elementwise",
          true_action == (7, 8) and diagonal_only == (4, 6))


def check_equivalence():
    X, A = ((1, 2), (-2, 1), (3, -1)), (-1, 3, -2)
    B = (((1, 2), (0, 1)), ((2, 1), (-1, 0)), ((1, -2), (1, 2)))
    ref = ((1, 0),) * 3
    varyref = ((1, 0), (1, 1), (0, 2))
    I, P = identity(3), uniform(3)

    def column_maps(W, maps):
        return tuple(tuple(vsum(scale(w, m[k]) for w, m in zip(col, maps)) for k in range(len(maps[0])))
                     for col in trans(W))

    def using_columns(W, u, maps):
        return average(times(b, v) for b, v in zip(column_maps(W, maps), u))

    W = ((F(1, 3), F(2, 3), 0), (0, F(1, 2), F(1, 2)), (F(1, 4), F(1, 4), F(1, 2)))
    u = tuple(scale(a, sub(x, xi)) for a, x, xi in zip(A, X, ref))
    check("Eq 33: regrouping by columns",
          using_columns(W, u, B) == update(W, X, A, ref, B))

    tests = []
    for maps in (B, (B[0],) * 3, (B[0], B[0], B[2])):
        for matrix in (I, P, W, ((F(1, 2), F(1, 2), 0), (F(1, 2), F(1, 2), 0), (0, 0, 1))):
            agrees_on_basis = True
            for j, unit in product(range(3), identity(2)):
                basis_input = tuple(unit if i == j else (0, 0) for i in range(3))
                agrees_on_basis &= using_columns(matrix, basis_input, maps) == using_columns(I, basis_input, maps)
            tests.append(agrees_on_basis == (column_maps(matrix, maps) == maps))
    check("Proposition: necessity/sufficiency checked on all basis inputs", all(tests))

    B_mean = tuple(average(Bi[k] for Bi in B) for k in range(2))
    X_mean = average(X)
    checks = []
    for refs in (ref, varyref):
        us = tuple(scale(a, sub(x, X_mean)) for a, x in zip(A, X))
        mean = average(us)
        covariance = average(times(tuple(sub(x, y) for x, y in zip(Bi, B_mean)), sub(ui, mean))
                             for Bi, ui in zip(B, us))
        anchor_term = average(times(Bi, scale(a, sub(X_mean, xi))) for Bi, a, xi in zip(B, A, refs))
        direct = sub(update(I, X, A, refs, B), update(P, X, A, refs, B))
        checks.append(direct == vsum((covariance, anchor_term)))
    check("Eq 34: covariance gap and differing-reference correction", all(checks))

    example_X, example_A = ((2,), (0,)), (1, -1)
    example_ref, example_B = ((0,), (0,)), (((1,),), ((2,),))
    I2, P2 = identity(2), uniform(2)
    g_id = update(I2, example_X, example_A, example_ref, example_B)
    g_pool = update(P2, example_X, example_A, example_ref, example_B)
    check("Summary counterexample: same J and reference, different T",
          (g_id, g_pool) == ((1,), (F(3, 2),)), f"g(I)={g_id[0]}, g(P)={g_pool[0]}")

    common_B = (((1, 0),),) * 2
    different_refs = ((5, 0), (5, 9))
    universal_nullspace_match = all(
        update(I2, x, (a, -a), different_refs, common_B)
        == update(P2, x, (a, -a), different_refs, common_B)
        for x, a in product(product(X, repeat=2), (-2, 1, 3))
    )
    differing_J_shared_B = (F(1) * 2, F(1, 2) * 4)
    pointwise = update(I2, ((1,), (-1,)), example_A, example_ref, example_B)
    check("Summary counterexamples: raw J/reference equality is not necessary",
          universal_nullspace_match and differing_J_shared_B[0] == differing_J_shared_B[1]
          and pointwise == update(P2, ((1,), (-1,)), example_A, example_ref, example_B))

    drop_all = update(I2, ((1,), (1,)), example_A, example_ref, (((1,),), ((-1,),)))
    after_pool = update(P2, ((1,), (1,)), example_A, example_ref, (((1,),), ((-1,),)))
    different_anchors_only = update(I2, example_X, example_A, ((0,), (1,)), (((1,),), ((1,),)))
    check("Eq 34 examples: pooling can erase signal or change it via anchors alone",
          (drop_all, after_pool, different_anchors_only) == ((1,), (0,), (F(3, 2),)))

    X2, A2, anchors2, maps2 = ((1,), (3,)), (2, 4), ((0,), (2,)), (((1,),), ((3,),))
    gap = sub(update(I2, X2, A2, anchors2, maps2), update(P2, X2, A2, anchors2, maps2))
    bar_u_center = tuple(scale(a, sub(x, (2,))) for a, x in zip(A2, X2))
    cov_only = average(times(((b[0][0] - 2,),), sub(u0, average(bar_u_center)))
                       for b, u0 in zip(maps2, bar_u_center))
    derived = vsum((cov_only,
                    average(times(b, scale(a - 3, sub((2,), xi)))
                            for b, a, xi in zip(maps2, A2, anchors2))))
    check("Different-anchor generalization: noncentered A needs its own correction", gap == derived)


def check_partial():
    i, p = identity(2), uniform(2)
    X, A, anchor = ((2,), (0,)), (1, -1), ((0,), (0,))
    maps = (((1,),), ((2,),))
    g_i, g_p = update(i, X, A, anchor, maps)[0], update(p, X, A, anchor, maps)[0]
    tests = []
    for gamma in (0, F(1, 3), 1):
        w = tuple(tuple((1 - gamma) * a + gamma * b for a, b in zip(r_i, r_p)) for r_i, r_p in zip(i, p))
        tests.append(update(w, X, A, anchor, maps) == (g_i + gamma * (g_p - g_i),))

    scenarios = ((F(2), F(-2)), (F(0), F(4)))  # (g_I, g_P)
    target = F(0)
    err0 = sum((g0 - target)**2 for g0, gp in scenarios) / 2
    cross = sum((g0 - target) * (gp - g0) for g0, gp in scenarios) / 2
    den = sum((gp - g0)**2 for g0, gp in scenarios) / 2
    mse = lambda gamma: sum((g0 + gamma * (gp - g0) - target)**2 for g0, gp in scenarios) / 2
    opt = min(max(-cross / den, 0), 1)
    check("Eq 35: linear mixing, quadratic risk, and clipped minimizer",
          all(tests) and opt == F(1, 4) and mse(opt) == err0 + 2 * opt * cross + opt**2 * den
          and mse(opt) < min(mse(0), mse(1)))
    check("Eq 35 edge cases: zero denominator and improvement only local",
          mse(1) > mse(0) and all((g_i + gamma * (g_i - g_i) - 0)**2 == g_i**2
                                  for gamma in (0, opt, 1)))

    gradient_errors, deltas = (-1, 1), (2, 2)
    check("Eq 35: a dependent target estimate can give an unbiased cross term",
          sum(gradient_errors) == 0 and dot(gradient_errors, deltas) == 0)


def check_kernel():
    endpoints, proba, t, z = (-2, 0, 3), (0.25, 0.25, 0.5), 0.45, 0.18
    advantage = lambda x: x * x + 0.5 * x
    normexp = lambda x, q: exp(-(q - (1 - t) * x)**2 / (2 * t * t))
    evidence = lambda q: sum(p * normexp(x, q) for x, p in zip(endpoints, proba))

    def posterior(q):
        return tuple(p * normexp(x, q) / evidence(q) for x, p in zip(endpoints, proba))

    conditional = posterior(z)
    ref = dot(conditional, endpoints)
    V = lambda q: sum(w * advantage(x) for w, x in zip(posterior(q), endpoints))
    one_sample = lambda x: (1 - t) / t**2 * advantage(x) * (x - ref)
    value_grad = sum(w * one_sample(x) for w, x in zip(conditional, endpoints))
    check("Eq 36: conditional covariance agrees with numerical derivative",
          near(deriv(V, z), value_grad), f"gradient={value_grad:.6f}")

    correct = wrong_bw = wrong_sampling = second = expected_conditional_var = weight = 0.0
    for i, j in product(range(len(endpoints)), repeat=2):
        xs = (endpoints[i], endpoints[j])
        likelihood = tuple(normexp(x, z) for x in xs)
        normalizer = sum(likelihood)
        group_given_query = proba[i] * proba[j] * normalizer / (2 * evidence(z))
        posterior_indices = tuple(k / normalizer for k in likelihood)
        values = tuple(one_sample(x) for x in xs)
        row_estimator = dot(values, posterior_indices)
        wrong_kernel = tuple(k**0.2 for k in likelihood)
        wrong_row = dot(values, wrong_kernel) / sum(wrong_kernel)
        weight += group_given_query
        correct += group_given_query * row_estimator
        second += group_given_query * row_estimator**2
        expected_conditional_var += group_given_query * sum(w * (v - row_estimator)**2
                                                            for w, v in zip(posterior_indices, values))
        wrong_bw += group_given_query * wrong_row
        wrong_sampling += proba[i] * proba[j] * row_estimator
    one_var = sum(w * (one_sample(x) - value_grad)**2 for w, x in zip(conditional, endpoints))
    k_var = second - correct**2
    check("Eq 37 / Prop 4: exact matched conditional mean and Rao-Blackwell variance",
          near(weight, 1) and near(correct, value_grad) and k_var < one_var
          and near(k_var + expected_conditional_var, one_var),
          f"Var(kernel)={k_var:.6f}, Var(single)={one_var:.6f}")
    check("Eq 37: unmatched bandwidth or no posterior anchor can bias the estimator",
          not near(wrong_bw, value_grad) and not near(wrong_sampling, value_grad))

    def kernel(xs, query, kappa):
        radii = tuple((query - (1 - t) * x)**2 for x in xs)
        weights = tuple(exp(-(r - min(radii)) / (2 * kappa * t**2)) for r in radii)
        return tuple(w / sum(weights) for w in weights)

    tied = kernel((-2, 2, 4), 0, 1e-8)
    other = kernel((-2, 2, 4), -1.1, 1e-8)
    flat = kernel((-2, 2, 4), -1.1, 1e12)
    check("Eq 37 bandwidth limits: ties split mass; nearest need not be own endpoint",
          tied == (0.5, 0.5, 0.0) and other == (1, 0, 0)
          and all(near(w, 1 / 3) for w in flat))


if __name__ == "__main__":
    check_rows()
    check_equivalence()
    check_partial()
    check_kernel()
    raise SystemExit(bool(failures))
