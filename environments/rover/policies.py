"""Demonstration policies for the rover domain (visualization and tests only).

All follow the ``rollout`` signature ``policy_fn(params, key, obs, state)``.
The scripted policies read the privileged state (true POI positions), which a
learned policy must not:

* ``make_scripted_coalition_policy``: a generic team that fills POIs in index
  order and reassigns every rover whenever a POI is used up;
* ``make_route_policy``: each rover follows its own planned sequence of POIs
  (its route), passed as ``params``. ``plan_routes`` assigns rovers to the
  routes of a plan from the initial state, and ``planned_rollouts`` runs it.
  ``ROUTE_PLANS`` holds a hand-written plan for each rover env group.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment

from environments.rover.base import wrap_angle
from environments.rover.config import list_variants
from environments.rover.pois import unlocked
from environments.rover.rollout import rollout, rollout_reset

# Fraction of a POI's radius a route rover parks at, measured from the centre.
# Inside the radius with a margin, and close enough to the edge that the next
# leg starts nearly at the boundary.
PARK_DEPTH = 0.9

# Team plans per rover env group (conf/env/<name>.yaml): ``(route, n_rovers)``
# pairs, a route being POI indices in visiting order. A rover waits at a locked
# POI (see ``pois.unlocked``) until it unlocks. Each plan was the best of the
# candidates tried on 2026-11-04 (whole-team sequences, splits and orders); it
# is not proven optimal. Steps to solve are ``scripted_steps`` medians.
_TWO_PAIRS = (((0,), 2), ((1,), 2))
_TWO_EIGHTS = (((0,), 8), ((1,), 8))
_GRID_16 = (((10, 5, 2, 7, 15, 13, 8, 0, 1, 4, 9, 6, 3, 11, 14, 12), 1),)
# Couplings sum to 32 = 2 x 16 rovers, so two waves: 8 rovers on each centre POI
# next to the spawn box, then 4 per corner, each corner team leaving from the
# nearer centre POI.
_C844844 = (
    ((0, 2), 4),  # (10, 12) -> (5, 17)
    ((0, 1), 4),  # (10, 12) -> (15, 17)
    ((3, 5), 4),  # (10, 8)  -> (5, 3)
    ((3, 4), 4),  # (10, 8)  -> (15, 3)
)
ROUTE_PLANS = {
    # One pair (or eight) per POI. Ordered, the second team parks at the locked
    # POI and starts the step after the first is used up.
    "rover_4a_2poi_c2": _TWO_PAIRS,
    "rover_4a_2poi_c2_ord": _TWO_PAIRS,
    "rover_4a_2poi_c2_implicit": _TWO_PAIRS,  # 30 and 60 coupled steps, in parallel
    "rover_16a_2poi_c8": _TWO_EIGHTS,
    "rover_16a_2poi_c8_ord": _TWO_EIGHTS,
    # One team (the coupling is the whole team): only the order 0 -> 1 -> 2
    # uses every POI up within the episode (see the group's yaml). The `_ord`
    # group's order is the same 0-1-2, so the lock never binds.
    "rover_2a_3poi_c2_implicit": (((0, 1, 2), 2),),
    "rover_2a_3poi_c2_implicit_ord": (((0, 1, 2), 2),),
    # The same layout with one rover of coupling 1: the same route, without
    # waiting for a teammate.
    "rover_1a_3poi_c1_implicit012": (((0, 1, 2), 1),),
    "rover_1a_3poi_c1_implicit012_ord": (((0, 1, 2), 1),),
    # One team of 3. POIs 0 and 1 need 100 and 150 coupled steps, so neither is
    # ever used up and the team stays on the second POI of its route. POI 2
    # first (6.0 in 60 steps), then POI 1 (0.02 per step) beats POI 0 (0.01).
    # The `_ord` group's order (2, then 1, then 0) is this route.
    "rover_3a_3poi_c3_implicit": (((2, 1, 0), 3),),
    "rover_3a_3poi_c3_implicit_ord": (((2, 1, 0), 3),),
    # The same layout with one rover of coupling 1: the same route, without
    # waiting for teammates.
    "rover_1a_3poi_c1_implicit": (((2, 1, 0), 1),),
    "rover_1a_3poi_c1_implicit_ord": (((2, 1, 0), 1),),
    # One rover, 63 paying steps in every order, 37 left for travel: only the
    # shortest tour, 1 -> 0 -> 2 -> 3, fits (see the group's yaml).
    "rover_1a_4poi_c1_implicit": (((1, 0, 2, 3), 1),),
    # Its `_ord` order (1, then 0, 2, 3) is this route, so the lock never binds.
    "rover_1a_4poi_c1_implicit_ord": (((1, 0, 2, 3), 1),),
    # rover_1a_3poi_c1_implicit012's start (corner behind the spawn, then the
    # nearest POI) followed by long legs to far POIs: in index order the only
    # route that uses every POI up within the episode (see the groups' yaml).
    # Each `_ord` order is this route, so the lock never binds. With n rovers
    # every coupling is n, so the whole team takes the route together.
    **{
        f"rover_{n}a_{n_pois}poi_c{n}_implicit_{arena}{ordered}": ((tuple(range(n_pois)), n),)
        for n in (1, 2, 4, 6)
        for n_pois, arena in ((4, "20x20"), (6, "26x26"))
        for ordered in ("", "_ord")
    },
    # Grid: 320 paying steps cannot fit in 100, so visit the value-5 POIs
    # first, starting near the central spawn and taking short diagonal legs.
    # Tied best of nine candidate routes over 32 seeds. The remaining POIs
    # complete the plan's coverage but are not reached within the episode.
    "rover_1a_16poi_c1_grid": _GRID_16,
    # The ordered variant unlocks POIs in this same visiting order.
    "rover_1a_16poi_c1_grid_ord": _GRID_16,
    # Coupling requires the whole team at each POI, so all rovers follow
    # the single-rover route together, also matching the ordered variants.
    "rover_2a_16poi_c2_grid": ((_GRID_16[0][0], 2),),
    "rover_2a_16poi_c2_grid_ord": ((_GRID_16[0][0], 2),),
    "rover_4a_16poi_c4_grid": ((_GRID_16[0][0], 4),),
    "rover_4a_16poi_c4_grid_ord": ((_GRID_16[0][0], 4),),
    "rover_6a_16poi_c6_grid": ((_GRID_16[0][0], 6),),
    "rover_6a_16poi_c6_grid_ord": ((_GRID_16[0][0], 6),),
    # The coupling-4 corner needs every rover, so it goes first. Then three
    # rovers take the coupling-3 corner and one the coupling-1 corner, both next
    # to it; then two of the three take the coupling-2 corner, next to both.
    "rover_4a_4poi_c1234": (((3, 2, 1), 2), ((3, 2), 1), ((3, 0), 1)),
    # Strict order 0-1-2-3, one POI at a time. One rover works POI 0, then waits
    # at 3; a pair waits at 1, then joins the rover waiting at 2; those three
    # then join it at 3.
    "rover_4a_4poi_c1234_ord": (((0, 3), 1), ((1, 2, 3), 2), ((2, 3), 1)),
    # Two rings: inner POIs 0-2 pay 0.01 per step and are never used up within
    # the episode (100 coupled steps each); outer POIs 3-5 pay 1.0 in 5 steps
    # but lie 6 from the centre. One team parks on the lower-right inner POI
    # for the whole episode (POI 0 after it is never reached: the policy moves
    # on only when a POI is used up, but plan_routes needs every POI on some
    # route). The other uses up the right, left and bottom outer POIs, then
    # parks on the lower-left inner one. Best of all 1800 two-team plans
    # (16 seeds), tied with its rotations and mirror images; splitting the
    # outer POIs between the teams scores slightly less, the whole team of 6
    # together much less (see CLAUDE.md).
    "rover_6a_6poi_c3": (((2, 0), 3), ((3, 4, 5, 1), 3)),
    # Two rings, ordered outer first: POI 3, 4, 5 (orders 0-2), then inner POI 0
    # (order 3). POI 0 is never used up, so inner POIs 1 and 2 (orders 4, 5)
    # never unlock and the maximum is 3 plus POI 0's 0.01 per step. One team
    # uses up POI 3; the other waits at POI 4 and works it the step POI 3 runs
    # out, then parks on POI 0 (locked until POI 5 is used up) for the rest of
    # the episode; the first team drives from POI 3 to POI 5. Routes end on a
    # POI that never pays or is never reached (2 and 1) because plan_routes
    # needs every POI on some route. Best of all 1944 whole-team and two-team
    # plans (16 seeds), with its equivalent variants.
    "rover_6a_6poi_c3_ord": (((3, 5, 2), 3), ((4, 0, 1), 3)),
    # Under `_ord` the left corners (order 2) wait for the right ones (order 1).
    "rover_16a_6poi_c844844": _C844844,
    "rover_16a_6poi_c844844_ord": _C844844,
    # Cannot collect the maximum 10: the POIs need 100, 150 and 60 coupled
    # steps, and two teams of 3 supply at most 200 in 100 steps. One team takes
    # POI 2 (0.1 per step), then POI 0; the other works POI 1 (0.02 per step)
    # for the whole episode. Under `_ord` (POI 2, then 1, then 0) the same plan
    # is best (6.44 of 10, 18 plans searched): the second team waits at POI 1
    # until POI 2 is used up, and POI 0 never unlocks (POI 1 is never used up).
    "rover_6a_3poi_c3_implicit": (((2, 0), 3), ((1,), 3)),
    "rover_6a_3poi_c3_implicit_ord": (((2, 0), 3), ((1,), 3)),
    # Plus layout, coupling 2 at every team size: the whole team on one route.
    # Unordered, the centre (half the value, next to the spawn) first, then
    # the ring clockwise: best of three whole-team routes over 1000 seeds
    # (2 rovers: step 170-175, against 188-200 for the centre last). `_ord`
    # takes its enforced clockwise order (top, right, bottom, left, then the
    # centre). With more rovers, splitting into pairs (up to 5 POIs at once
    # unordered) would finish sooner; not searched.
    **{
        f"rover_{n}a_5poi_c2_30x30{ordered}": ((route, n),)
        for n in (2, 4, 6, 8, 10, 12)
        for ordered, route in (("", (4, 0, 1, 2, 3)), ("_ord", (0, 1, 2, 3, 4)))
    },
}
# More rovers than the coupling needs (2026-12-01): `rover_<n>a_<family>_gs`
# and `_hidden_gs` are `rover_<n0>a_<family>`'s groups with n = n0 + 1 .. n0 + 3
# rovers and every coupling kept. The whole team takes the source's route
# together: a rover beyond the coupling adds nothing to a POI's payout, so it
# collects what the source team does. Splitting the team (possible once
# n >= 2 x coupling) could collect more on the grid; not searched. These
# families have no base group with the larger team, so their plans are keyed by
# the `_gs` and `_hidden_gs` groups themselves.
MORE_ROVER_FAMILIES = {  # family: rovers in its source group (= its coupling)
    "3poi_c1_implicit012": 1,
    "3poi_c2_implicit": 2,
    "4poi_c1_implicit_20x20": 1,
    "4poi_c2_implicit_20x20": 2,
    "6poi_c1_implicit_26x26": 1,
    "6poi_c2_implicit_26x26": 2,
    "16poi_c1_grid": 1,
    "16poi_c2_grid": 2,
}
# The family name of the larger teams, where it differs from the source's.
# rover_2a_3poi_c2_implicit's take "implicit012", as its 1-rover version
# rover_1a_3poi_c1_implicit012 does: rover_3a_3poi_c3_implicit is another layout.
MORE_ROVER_NAMES = {"3poi_c2_implicit": "3poi_c2_implicit012"}
ROUTE_PLANS.update({
    f"rover_{n}a_{MORE_ROVER_NAMES.get(family, family)}{suffix}":
        ((ROUTE_PLANS[f"rover_{n0}a_{family}"][0][0], n),)
    for family, n0 in MORE_ROVER_FAMILIES.items()
    for n in range(n0 + 1, n0 + 4)
    for suffix in ("_gs", "_hidden_gs")
})
# Suffixes that change what the rovers sense or what the critic reads, never
# the task, so a group carrying one uses its parent's plan. These rovers read
# the true state, so neither changes their route:
# - `_hidden`: an `_ord_hidden` group uses its `_ord` group's plan (same task),
#   and a plain `_hidden` group (`enforce_order: false`, so the order locks
#   nothing) its unordered group's;
# - `_gs` (global state published): `<name>_gs` uses `<name>`'s.
# Stripped last to first: `<name>_hidden_gs` -> `<name>_hidden` -> `<name>`.
_SENSING_SUFFIXES = ("_gs", "_hidden")


def plan_parent(variant):
    """The group whose plan (and return floor) ``variant`` shares: ``variant``
    without its ``_gs``, then its ``_hidden`` suffix."""
    for suffix in _SENSING_SUFFIXES:
        variant = variant.removesuffix(suffix)
    return variant


ROUTE_PLANS.update({
    variant: ROUTE_PLANS[plan_parent(variant)]
    for variant in list_variants()
    if variant not in ROUTE_PLANS and plan_parent(variant) in ROUTE_PLANS
})


def random_policy(params, key, obs, state):
    """Uniform random ``[turn, speed]`` actions."""
    return jax.random.uniform(key, (obs.shape[0], 2), minval=-1.0, maxval=1.0)


def _steer(env, pos, heading, waypoint):
    """Turn toward ``waypoint`` and drive at a speed that stops on it.

    Returns ``(turn, speed, dist)``: ``turn`` in [-1, 1] (0 once within 1e-3 of
    the waypoint); ``speed`` as a fraction of ``max_speed``, slowed while the
    rover still faces away after this step's turn; the distance to the waypoint.
    """
    delta = waypoint - pos
    dist = jnp.linalg.norm(delta, axis=-1)
    error = wrap_angle(jnp.arctan2(delta[:, 1], delta[:, 0]) - heading)
    turn = jnp.clip(error / env.max_turn, -1.0, 1.0)
    turn = jnp.where(dist < 1e-3, 0.0, turn)
    residual = error - turn * env.max_turn  # heading error after this step's turn
    speed = jnp.clip(dist / env.max_speed, 0.0, 1.0) * jnp.maximum(jnp.cos(residual), 0.0)
    return turn, speed, dist


def _unit(v):
    """Rows of ``v`` scaled to unit length; a zero row stays zero."""
    norm = jnp.linalg.norm(v, axis=-1, keepdims=True)
    return v / jnp.maximum(norm, 1e-9)


def _approach_point(centre, depth, pos):
    """The point ``depth`` from ``centre`` nearest ``pos``, or ``pos`` itself
    when the rover is already deeper than that."""
    offset = pos - centre
    dist = jnp.linalg.norm(offset, axis=-1, keepdims=True)
    return centre + jnp.minimum(dist, depth[:, None]) * _unit(offset)


def make_scripted_coalition_policy(env):
    """A scripted team that forms coalitions to meet each POI's coupling.

    Available POIs (budget left and unlocked, see ``pois.unlocked``) are
    filled in index order: rovers 0..c0-1 go to the first one, the next c1
    rovers to the second, and so on; rovers left over join the first available
    POI. When a POI is used up the assignment is recomputed, so a team too
    small to cover every POI at once covers them in sequence, and POIs with a
    consumption order are worked in that order.
    Each rover turns toward its target and drives at a speed that stops it on
    the target, slowing while it is still facing away.
    """

    def policy(params, key, obs, state):
        pois = state.pois
        pos, heading = state.rovers.position, state.rovers.heading
        available = (pois.remaining > 0) & unlocked(pois)
        need = jnp.where(available, pois.coupling, 0)
        cum = jnp.cumsum(need)  # (P,)
        rank = jnp.arange(pos.shape[0])
        first_block = jnp.argmax(rank[:, None] < cum[None, :], axis=1)  # first True
        target = jnp.where(rank < cum[-1], first_block, jnp.argmax(available))

        turn, speed, _ = _steer(env, pos, heading, pois.position[target])
        speed = jnp.where(available.any(), speed, 0.0)
        return jnp.stack([turn, 2.0 * speed - 1.0], axis=-1)

    return policy


def make_route_policy(env, park_depth=PARK_DEPTH):
    """Rovers that each follow a planned route of POIs.

    ``params`` is an ``(n_agents, K)`` int array: row r lists rover r's POIs in
    visiting order (pad a short route by repeating its last POI). A rover's
    current target is the first POI of its route with budget left, so the
    policy needs no memory: it advances when the target is used up.

    Toward its target a rover drives radially to the point ``park_depth *
    radius`` from the centre (the nearest such point, so it enters the radius
    as early as it can). Once inside it slides, still inside, to the point at
    that depth facing the route's next POI, and turns in place to face that
    POI, so the next leg starts at the edge and needs no turning. While its
    target still has budget it never makes a move that would leave the radius.
    With no POI left on its route it stops.
    """

    def policy(routes, key, obs, state):
        pois = state.pois
        pos, heading = state.rovers.position, state.rovers.heading
        rows = jnp.arange(pos.shape[0])
        left = pois.remaining[routes] > 0  # (A, K)
        k = jnp.argmax(left, axis=1)  # first route entry with budget left
        has_target = left.any(axis=1)
        later = left & (jnp.arange(routes.shape[1])[None, :] > k[:, None])
        has_next = later.any(axis=1)
        target = routes[rows, k]
        next_centre = pois.position[routes[rows, jnp.argmax(later, axis=1)]]

        centre, radius = pois.position[target], pois.radius[target]
        depth = park_depth * radius
        dist_centre = jnp.linalg.norm(pos - centre, axis=-1)
        inside = dist_centre <= radius
        park = centre + depth[:, None] * _unit(next_centre - centre)
        waypoint = jnp.where(
            (inside & has_next)[:, None], park, _approach_point(centre, depth, pos)
        )
        turn, speed, dist = _steer(env, pos, heading, waypoint)

        # Parked: face the next POI, so the next leg needs no turning.
        parked = dist < 1e-3
        face = next_centre - pos
        face_error = wrap_angle(jnp.arctan2(face[:, 1], face[:, 0]) - heading)
        turn = jnp.where(parked & has_next, jnp.clip(face_error / env.max_turn, -1.0, 1.0), turn)
        speed = jnp.where(parked, 0.0, speed)

        # Never leave the radius of a target that still needs this rover: if
        # the move (as env.move applies it) would end outside, only turn.
        new_heading = heading + turn * env.max_turn
        step = speed[:, None] * env.max_speed * jnp.stack(
            [jnp.cos(new_heading), jnp.sin(new_heading)], axis=-1
        )
        new_pos = jnp.clip(pos + step, 0.0, jnp.asarray(env.world_size))
        new_dist = jnp.linalg.norm(new_pos - centre, axis=-1)
        exits = inside & (new_dist > 0.999 * radius) & (new_dist > dist_centre)
        speed = jnp.where(exits, 0.0, speed)

        turn = jnp.where(has_target, turn, 0.0)
        speed = jnp.where(has_target, speed, 0.0)
        return jnp.stack([turn, 2.0 * speed - 1.0], axis=-1)

    return policy


def entry_steps(env, rovers, pois, park_depth=PARK_DEPTH):
    """``(n_agents, n_pois)`` steps each rover needs, alone, to get inside each
    POI's radius under ``make_route_policy``'s approach; ``inf`` if it cannot
    within ``env.max_steps``.

    Rovers do not interact, so a team's arrival time at a POI is the maximum of
    its members' entries.
    """
    n_agents, n_pois = rovers.position.shape[0], pois.position.shape[0]
    flat = jax.tree.map(lambda x: jnp.repeat(x, n_pois, axis=0), rovers)
    centre = jnp.tile(pois.position, (n_agents, 1))
    radius = jnp.tile(pois.radius, n_agents)
    depth = park_depth * radius

    def body(carry, t):
        rov, entered = carry
        turn, speed, _ = _steer(env, rov.position, rov.heading,
                                _approach_point(centre, depth, rov.position))
        rov, _ = env.move(rov, jnp.stack([turn, 2.0 * speed - 1.0], axis=-1))
        inside = jnp.linalg.norm(rov.position - centre, axis=-1) <= radius
        entered = jnp.where((entered == 0) & inside, t, entered)
        return (rov, entered), None

    entered0 = jnp.zeros(n_agents * n_pois, jnp.int32)
    (_, entered), _ = jax.lax.scan(body, (flat, entered0), jnp.arange(1, env.max_steps + 1))
    steps = jnp.where(entered > 0, entered, jnp.inf)
    return steps.reshape(n_agents, n_pois)


def plan_routes(env, state, teams, park_depth=PARK_DEPTH, entry=None):
    """Assign rovers to the routes of a team plan; returns ``(n_agents, K)``.

    ``teams``: ``(route, n_rovers)`` pairs (see ``ROUTE_PLANS``). The sizes must
    sum to ``n_agents``, and every POI must be visited by at least its coupling.

    The assignment minimizes the latest entry into a first POI (computed with
    ``entry_steps``, so it is exact for this controller): the first coupled
    step cannot come before every member of the team is inside. Among the
    assignments achieving that, it minimizes the summed distance from each
    rover to its parking point at its first POI, which sends rovers to the
    side of the POI facing their next leg. Runs on the host (scipy); pass a
    precomputed ``entry_steps`` array as ``entry`` to skip that call.
    """
    slots = [tuple(int(p) for p in route) for route, size in teams for _ in range(int(size))]
    if len(slots) != env.n_agents:
        raise ValueError(f"team sizes sum to {len(slots)}, env has {env.n_agents} rovers")
    coupling = np.asarray(state.pois.coupling)
    visits = np.zeros(len(coupling), int)
    for route in slots:
        visits[list(set(route))] += 1
    if np.any(visits < coupling):
        raise ValueError(
            f"POIs {np.flatnonzero(visits < coupling).tolist()} get fewer rovers "
            f"({visits[visits < coupling].tolist()}) than their coupling"
        )
    width = max(len(route) for route in slots)
    padded = np.asarray([route + route[-1:] * (width - len(route)) for route in slots])

    if entry is None:
        entry = entry_steps(env, state.rovers, state.pois, park_depth)
    cost = np.asarray(entry)[:, padded[:, 0]]  # (rovers, slots)
    position = np.asarray(state.pois.position)
    pos = np.asarray(state.rovers.position)
    first, second = position[padded[:, 0]], position[padded[:, min(1, width - 1)]]
    heading = second - first
    norm = np.linalg.norm(heading, axis=-1, keepdims=True)
    heading = np.where(norm > 0, heading / np.maximum(norm, 1e-9), 0.0)
    park = first + park_depth * np.asarray(state.pois.radius)[padded[:, 0], None] * heading
    slide = np.linalg.norm(pos[:, None, :] - park[None, :, :], axis=-1)

    def assign(limit):
        penalty = np.where(cost > limit, 1e6, 0.0) + slide
        rows, cols = linear_sum_assignment(penalty)
        return cols, bool(np.all(cost[rows, cols] <= limit))

    candidates = np.unique(cost[np.isfinite(cost)])
    if candidates.size == 0 or not assign(candidates[-1])[1]:
        raise ValueError("no assignment gets every rover into its first POI in time")
    lo, hi = 0, candidates.size - 1
    while lo < hi:  # smallest feasible latest-entry step
        mid = (lo + hi) // 2
        if assign(candidates[mid])[1]:
            hi = mid
        else:
            lo = mid + 1
    cols, _ = assign(candidates[lo])
    return padded[cols]


def planned_rollouts(env, keys, teams, park_depth=PARK_DEPTH):
    """For each key, plan routes from the initial state of ``rollout(env, _,
    key)`` and run ``make_route_policy`` on them.

    Returns ``(Trajectory, routes)`` with a leading ``len(keys)`` axis on both.
    The rollouts are one vmapped call; only the assignment loops on the host.
    """
    states = jax.jit(jax.vmap(lambda k: rollout_reset(env, k)[1]))(keys)
    entries = np.asarray(jax.jit(jax.vmap(
        lambda s: entry_steps(env, s.rovers, s.pois, park_depth)
    ))(states))
    states = jax.tree.map(np.asarray, states)
    routes = np.stack([
        plan_routes(env, jax.tree.map(lambda x: x[i], states), teams, park_depth, entries[i])
        for i in range(len(keys))
    ])
    policy = make_route_policy(env, park_depth)
    trajs = jax.jit(jax.vmap(lambda k, r: rollout(env, policy, k, r)))(keys, jnp.asarray(routes))
    return trajs, routes
