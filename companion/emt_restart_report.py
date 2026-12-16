"""Score the EMT restarts using the same gate, threshold ranges and walk as in the original EMT screen."""

import argparse
from collections import Counter
import math
from pathlib import Path

from . import emt_checks as h
from . import emt_restart as runs


def key(row):
    return tuple(str(row[k]) for k in h.KEYS)


def cases():
    originals = {key(r): r for r in h.read_csv(h.FITS) if r["front"] == "fast-ls"}
    for src, dest, indices in runs.affected():
        point, design, seed, arm = src.relative_to(runs.ARCHIVE / "cells").parts
        original = originals[point, design, arm, str(int(seed[4:]))]
        assert original["outcome"] == "ambiguous"
        leaf = dest
        number = 1
        while (runs.folder(dest, number + 1) / "best.json").exists():
            number += 1
            leaf = runs.folder(dest, number)
        yield original, src, dest, indices, number, runs.read(leaf / "best.json")


def score(workers, fresh_graphs=False):
    import numpy as np
    from . import emt as c
    from topological_validation.distinguishability import coordinates_region
    from topological_validation.fast_ls import fit_gates

    c.TMP = runs.OUT
    c.TIMING = c.TMP / "timing.jsonl"
    c.MORSE = c.TMP / ("recomputed-morse-level3" if fresh_graphs else "morse-level3")
    c.MORSE.mkdir(exist_ok=True, parents=True)
    cache = runs.DATA / "graphs.json"
    if cache.exists() and not fresh_graphs:
        for index, record in runs.read(cache).items():
            path = c.MORSE / f"{index}.json"
            if not path.exists():
                runs.write(path, record)
    results, used = [], set()
    for old, src, dest, indices, number, best in cases():
        req = runs.read(src / "profile-request.json")
        previous, truth = int(old["estimate_region"]), int(old["truth_region"])
        q = np.asarray(best["coordinates"])
        cov = np.asarray(best["covariance"]["dispersion_fisher"]).reshape(len(q), len(q), order="F")
        assert np.isfinite(cov).all() and np.allclose(cov, cov.T)
        region = coordinates_region(c.backend(), q)
        assert region is not None and min(w.value(q) for w in c.walls(region)) > 0
        fit = dict(
            best=best,
            dof=best["dof"],
            trajectory_count=len(req["log_initial_conditions"]),
            observed_species=req["observed_species"],
            sigma_available=best["fit_gate_ratio"] is not None,
        )
        gate = fit_gates(fit, times=c.TIMES[old["design"]])["chi2_noise_aware"]
        with np.load(src / "dataset.npz") as data:
            unsupported = c.supported(q, data["observed"], [c.HIDDEN] if old["arm"] == "hidden" else [], best)
        results.append((old, src, dest, number, best, q, cov, region, gate, unsupported))
        used.update((previous, region, truth))
        print(key(old), region, "gate", gate, "unsupported", unsupported, flush=True)
    c.ensure_morse(used, workers)
    fits, walls, trials, rounds, endpoints = [], [], [], [], {}
    for old, src, dest, number, best, q, cov, region, gate, unsupported in results:
        prior = runs.read(src / "profile.json")
        req = runs.read(src / "profile-request.json")
        original = int(old["estimate_region"])
        info, past, truth = (c.morse_info(i) for i in (region, original, int(old["truth_region"])))
        assert h.counts(past) == old["EIM"] and int(past["signature"] == truth["signature"]) == int(
            old["signature_match"]
        )
        status, reached = "not-run", []
        if gate and not unsupported:
            while True:
                status, reached, missing = c.walk(region, q, cov)
                used.update(reached)
                if status != "pending":
                    break
                c.ensure_morse(missing, workers)
        correct = info["signature"] == truth["signature"]
        outcome = (
            "fit-gate"
            if not gate
            else "unsupported"
            if unsupported
            else "ambiguous"
            if status != "constant"
            else "certified-right"
            if correct
            else "certified-wrong"
        )
        common = h.case(old)
        first = runs.read(dest / "best.json")
        control = runs.read(dest / "original.json")
        fits.append(
            dict(
                **common,
                old_rss=prior["estimate_rss"],
                old_wall_min=min(w["wall_rss"] for w in prior["inequalities"]),
                continued_rss=control["rss"],
                released_rss=first["rss"],
                final_rss=best["rss"],
                gain=(prior["estimate_rss"] - best["rss"]) / req["s2"],
                dof=best["dof"],
                s2=best["s2"],
                rounds=number,
                converged=int(best["converged"]),
                ic_bounds=best["ic_at_bounds"],
                kinetic_bounds=len(best["at_bounds"]),
                gate=int(gate),
                unsupported=" ".join(unsupported),
                walk=status,
                visited=len(reached),
                outcome=outcome,
                old_region=original,
                region=region,
                graph_changed=int(info["signature"] != past["signature"]),
                old_graph_match=old["signature_match"],
                graph_match=int(correct),
                old_EIM=old["EIM"],
                EIM=h.counts(info),
                truth_EIM=old["truth_EIM"],
                old_counts_match=old["phenotype_match"],
                counts_match=int(h.counts(info) == old["truth_EIM"]),
            )
        )
        print(
            key(old),
            old["EIM"],
            h.counts(info),
            "graph change",
            fits[-1]["graph_changed"],
            status,
            flush=True,
        )
        oriented = c.across(region)
        inequalities = {w.label: w for w in c.walls(region)}
        wald = c.wald(original, q, cov)
        points = dict(best=keep(best), walls=[])
        for k in range(1, number + 1):
            directory = runs.folder(dest, k)
            baseline = runs.read(directory / "best.json")
            polish = runs.read(directory / "refine.json")
            round_walls = [runs.read(p) for p in sorted((directory / "profiles").glob("*.json"))]
            revised = [w for w in round_walls if w["path"] == "tight"]
            unmodified = [
                runs.read(directory / "profiles-before-precision" / f"{w['index']:02}.json")
                if w["path"] == "tight"
                else w
                for w in round_walls
            ]
            assert len(round_walls) == len(prior["inequalities"])
            rounds.append(
                dict(
                    **common,
                    round=k,
                    starts=len(list((directory / "restart").glob("*.json"))),
                    rss=baseline["rss"],
                    s2=baseline["s2"],
                    source=baseline["source"],
                    standard_convergence=int(baseline["converged"]),
                    tighter_convergence=int(polish["converged"]),
                    tighter_iterations=polish["iterations"],
                    tighter_stop=polish["message"],
                    region=coordinates_region(c.backend(), baseline["coordinates"]),
                    solves=len(round_walls),
                    feasible=sum(w["rss"] is not None for w in round_walls),
                    initial_negative=sum((w["delta"] or 0) < 0 for w in unmodified),
                    precision_continuations=len(revised),
                    negative=sum((w["delta"] or 0) < 0 for w in round_walls),
                )
            )
            for path in sorted((directory / "restart").glob("*.json")):
                record = runs.read(path)
                for t in record["trials"]:
                    trials.append(
                        dict(
                            **common,
                            round=k,
                            label=record["label"],
                            pass_name=t["damping"],
                            rss=t["rss"],
                            iterations=t["iterations"],
                            converged=int(t["converged"]),
                        )
                    )
        for i, prior_wall in enumerate(prior["inequalities"], 1):
            original_wall = runs.read(
                dest / ("restart" if prior_wall["chi2_drop"] < 0 else "prior") / f"{i:02}.json"
            )
            assert abs(original_wall["delta_rss"]) <= 1e-8 and original_wall["max_abs_delta_q"] <= 1e-7
            fresh = [
                runs.read(runs.folder(dest, k) / "profiles" / f"{i:02}.json") for k in range(1, number + 1)
            ]
            initial = [
                runs.read(runs.folder(dest, k) / "profiles-before-precision" / f"{i:02}.json")
                if w["path"] == "tight"
                else w
                for k, w in enumerate(fresh, 1)
            ]
            label = prior_wall["label"]
            assert all(w["label"] == label for w in fresh) and original_wall["label"] == label
            entries = [original_wall["replay"]] + fresh
            j, winner = min(
                ((j, w) for j, w in enumerate(entries) if w["rss"] is not None),
                key=lambda pair: pair[1]["rss"],
            )
            assert abs(fresh[-1]["estimate_rss"] - best["rss"]) < 1e-8
            d = (winner["rss"] - best["rss"]) / best["s2"]
            reverse = " < ".join(reversed(label.split(" < ")))
            local = label if label in inequalities else reverse if reverse in inequalities else None
            points["walls"].append(dict(**keep(winner), label=label, index=i))
            walls.append(
                dict(
                    **common,
                    label=label,
                    old_D=prior_wall["chi2_drop"],
                    archived_rss=original_wall["replay"]["rss"],
                    replay_rss_error=original_wall["delta_rss"],
                    replay_max_q_error=original_wall["max_abs_delta_q"],
                    first_D=initial[0]["delta"],
                    second_D=initial[1]["delta"] if number >= 2 else None,
                    fresh_rss=fresh[-1]["rss"],
                    new_path=fresh[-1]["path"],
                    best_round=j,
                    best_path=winner["path"] if j else original_wall["path"],
                    wall_rss=winner["rss"],
                    converged=int(winner["converged"]),
                    final_D=d,
                    root=math.sqrt(d) if d >= 0 else None,
                    wald_z=wald[label],
                    orientation=local,
                    mapped_neighbor=oriented.get(local),
                )
            )
        endpoints["/".join(key(old))] = points
    directory = runs.OUT / "report"
    directory.mkdir(exist_ok=True, parents=True)
    for name, rows in [("fits", fits), ("profiles", walls), ("trials", trials), ("rounds", rounds)]:
        h.write_csv(directory / f"{name}.csv", rows)
    runs.write(directory / "endpoints.json", endpoints)
    initial = runs.OUT / "pre-precision" / "graphs.json"
    if initial.exists():
        used.update(map(int, runs.read(initial)))
        c.ensure_morse(used, workers)
    runs.write(
        directory / "graphs.json",
        {
            i: {k: c.morse_info(i)[k] for k in ("region", "signature", "phenotypes")}
            for i in sorted(used)
        },
    )
    check(directory)


def keep(point):
    return {k: point[k] for k in ("u", "log_initial_conditions", "rss")}


def check(directory):
    fits, walls, trials = (h.read_csv(directory / f"{name}.csv") for name in ("fits", "profiles", "trials"))
    rounds = h.read_csv(directory / "rounds.csv")
    endpoints = runs.read(directory / "endpoints.json")
    graphs = runs.read(directory / "graphs.json")
    refs = {(key(row), row["label"]): row for row in h.read_csv(h.PROFILES) if int(row["baseline_failed"])}
    assert len(fits) == 6 and len(walls) == len(refs) == 61
    assert {(key(r), r["label"]) for r in walls} == set(refs)
    assert len([t for t in trials if t["round"] == "1"]) == 58
    for f in fits:
        group = [w for w in walls if key(f) == key(w)]
        history = [r for r in rounds if key(r) == key(f)]
        assert len(history) == int(f["rounds"])
        assert history[0]["rss"] == f["released_rss"] and history[-1]["rss"] == f["final_rss"]
        assert int(history[0]["starts"]) == sum(float(w["old_D"]) < 0 for w in group)
        for a, b in zip(history, history[1:]):
            assert a["negative"] == b["starts"] and float(b["rss"]) <= float(a["rss"])
        for step in history:
            starts = [x for x in trials if key(x) == key(f) and x["round"] == step["round"]]
            assert len(starts) == 2 * int(step["starts"])
            assert all(float(step["rss"]) <= float(x["rss"]) + 1e-9 for x in starts if x["rss"])
        points = endpoints["/".join(key(f))]
        assert points["best"]["rss"] == float(f["final_rss"])
        assert [(p["label"], p["rss"]) for p in points["walls"]] == [
            (w["label"], float(w["wall_rss"])) for w in group
        ]
        before, after = graphs[f["old_region"]], graphs[f["region"]]
        assert h.counts(after) == f["EIM"] and h.counts(before) == f["old_EIM"]
        assert int(after["signature"] != before["signature"]) == int(f["graph_changed"])
        final = float(f["final_rss"])
        s2 = float(f["s2"])
        assert math.isclose(s2, final / int(f["dof"])) and final <= float(f["old_wall_min"])
        assert final <= float(f["continued_rss"]) and final <= float(f["released_rss"])
        assert math.isclose(
            float(f["gain"]), (float(f["old_rss"]) - final) * int(f["dof"]) / float(f["old_rss"])
        )
        for row in group:
            ref = refs[key(f), row["label"]]
            assert abs(float(row["old_D"]) - float(ref["delta"])) < 1e-7
            assert abs(float(row["archived_rss"]) - float(ref["wall_rss"])) <= 1e-8
            d = (float(row["wall_rss"]) - final) / s2
            assert abs(d - float(row["final_D"])) < 1e-7
            assert float(row["wall_rss"]) <= min(float(row["archived_rss"]), float(row["fresh_rss"] or "inf"))
            if d < 0:
                assert not row["root"]
            else:
                assert math.isclose(float(row["root"]) ** 2, d, abs_tol=1e-10)
        print(
            key(f),
            "gain",
            round(float(f["gain"]), 3),
            "min D",
            min(float(w["final_D"]) for w in group),
            f["outcome"],
        )
    for field in ("outcome", "graph_changed", "counts_match", "old_counts_match"):
        print(field, Counter(f[field] for f in fits))
    print(
        "walls",
        len(walls),
        "mapped",
        sum(bool(w["mapped_neighbor"]) for w in walls),
        "converged",
        sum(int(w["converged"]) for w in walls),
        "negative",
        sum(float(w["final_D"]) < 0 for w in walls),
    )
    print(
        "Changed marker counts",
        sum(f["old_EIM"] != f["EIM"] for f in fits),
        "changed region",
        sum(f["old_region"] != f["region"] for f in fits),
    )
    if (directory / "continuations.csv").exists():
        extra = h.read_csv(directory / "continuations.csv")
        assert sum(int(r["precision_continuations"]) for r in rounds) == sum(
            int(r["retained"]) for r in extra
        )
        assert all((float(w["study_D"]) < 0) == (float(w["tighter_D"]) < 0) for w in extra)
        print(
            "Tighter continuations",
            len(extra),
            "lower than the reference",
            sum(float(w["study_D"]) < 0 for w in extra),
        )
    if (directory / "verification.csv").exists():
        precise = h.read_csv(directory / "verification.csv")
        assert [(key(w), w["label"]) for w in precise] == [(key(w), w["label"]) for w in walls]
        assert all(
            float(w["wall_error"]) <= 1e-8 and float(w["best_rss"]) < float(w["old_rss"]) for w in precise
        )
        assert all((float(a["delta"]) < 0) == (float(b["final_D"]) < 0) for a, b in zip(precise, walls))
        print(
            "Tighter integration, negative",
            sum(float(w["delta"]) < 0 for w in precise),
            "max change in D",
            max(abs(float(a["delta"]) - float(b["final_D"])) for a, b in zip(precise, walls)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score", action="store_true", help="rebuild the tables and recompute missing graphs"
    )
    parser.add_argument(
        "--fresh-graphs", action="store_true", help="compute graph signatures without the saved records"
    )
    parser.add_argument("--out", type=Path, default=runs.OUT)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    runs.OUT = args.out.resolve()
    runs.ARCHIVE = args.archive.resolve() if args.archive else runs.OUT / "inputs"
    if args.score:
        score(args.workers, args.fresh_graphs)
    else:
        check(runs.DATA)
