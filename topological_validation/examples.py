"""Networks, edge order, logic and generating parameters."""

from __future__ import annotations

import numpy as np

from .model import Edge, RegulatoryModel, RegulatoryParameters, product_logic


def toggle_switch() -> tuple[RegulatoryModel, RegulatoryParameters]:
    edges = (
        Edge(1, 0, False, "y_to_x"),
        Edge(0, 1, False, "x_to_y"),
    )
    model = RegulatoryModel(
        node_names=("x", "y"),
        edges=edges,
        logic=(product_logic((0,)), product_logic((1,))),
        network_spec="x : ~y\ny : ~x\n",
        target_region=4,
        name="toggle_switch",
    )
    parameters = RegulatoryParameters.from_arrays(
        low=[1.0, 1.0],
        high=[5.0, 5.0],
        theta=[3.0, 3.0],
        gamma=[1.0, 1.0],
        hill_exponent=6.0,
        ramp_width=0.1,
    )
    return model, parameters


def mixed_2() -> tuple[RegulatoryModel, RegulatoryParameters]:
    edges = (
        Edge(0, 0, True, "x_to_x"),
        Edge(1, 0, True, "y_to_x"),
        Edge(0, 1, False, "x_to_y"),
        Edge(1, 1, True, "y_to_y"),
    )
    model = RegulatoryModel(
        node_names=("x", "y"),
        edges=edges,
        logic=(product_logic((0, 1)), product_logic((2,), (3,))),
        network_spec="x : x+y\ny : (~x)y\n",
        target_region=712,
        name="mixed_2",
    )
    parameters = RegulatoryParameters.from_arrays(
        low=[1.0, 1.0, 1.0, 1.0],
        high=[4.0, 2.0, 2.0, 4.0],
        theta=[4.0, 1.5, 2.5, 3.0],
        gamma=[1.0, 1.0],
        hill_exponent=17.0,
        ramp_width=0.1,
    )
    return model, parameters


def repressilator() -> tuple[RegulatoryModel, RegulatoryParameters]:
    # z->x, x->y, y->z
    edges = (
        Edge(2, 0, False, "z_to_x"),
        Edge(0, 1, False, "x_to_y"),
        Edge(1, 2, False, "y_to_z"),
    )
    model = RegulatoryModel(
        node_names=("x", "y", "z"),
        edges=edges,
        logic=(product_logic((0,)), product_logic((1,)), product_logic((2,))),
        network_spec="x : ~z\ny : ~x\nz : ~y\n",
        target_region=13,
        name="repressilator",
    )
    # Widest-gap design: every region inequality holds with ratio at least 3.1.
    parameters = RegulatoryParameters.from_arrays(
        low=[0.32, 0.32, 0.32],
        high=[3.2, 3.2, 3.2],
        theta=[1.0, 1.0, 1.0],
        gamma=[1.0, 1.0, 1.0],
        hill_exponent=5.0,
        ramp_width=0.05,
    )
    return model, parameters


def mixed_3() -> tuple[RegulatoryModel, RegulatoryParameters]:
    edges = (
        Edge(0, 0, True, "x_to_x"),
        Edge(1, 0, False, "y_to_x"),
        Edge(2, 0, False, "z_to_x"),
        Edge(0, 1, False, "x_to_y"),
        Edge(1, 1, True, "y_to_y"),
        Edge(1, 2, False, "y_to_z"),
        Edge(2, 2, True, "z_to_z"),
    )
    model = RegulatoryModel(
        node_names=("x", "y", "z"),
        edges=edges,
        logic=(
            product_logic((0,), (1,), (2,)),
            product_logic((3,), (4,)),
            product_logic((5,), (6,)),
        ),
        network_spec="x : (x)(~y)(~z)\ny : (~x)(y)\nz : (~y)(z)\n",
        target_region=2_472_287,
        name="mixed_3",
    )
    # Widest-gap design: every region inequality holds with ratio at least 1.76.
    parameters = RegulatoryParameters.from_arrays(
        low=[0.56, 1.8, 0.18, 0.52, 0.19, 0.22, 0.22],
        high=[5.6, 5.6, 5.6, 1.9, 5.2, 1.0, 4.6],
        theta=[1.0, 1.4, 2.2, 3.2, 0.72, 5.2, 0.46],
        gamma=[1.0, 1.0, 1.0],
        hill_exponent=32.0,
        ramp_width=[0.05, 0.07, 0.11, 0.16, 0.036, 0.26, 0.023],  # 5% of theta
    )
    return model, parameters


def emt() -> tuple[RegulatoryModel, RegulatoryParameters]:
    """Six-species EMT model. Here target_region indexes the essential graph."""

    names = ("TGFb", "miR200", "Snail1", "Ovol2", "Zeb1", "miR34a")
    signed_edges = (
        ("miR200", "TGFb", False),
        ("Ovol2", "TGFb", False),
        ("Snail1", "miR200", False),
        ("Zeb1", "miR200", False),
        ("Snail1", "Snail1", False),
        ("miR34a", "Snail1", False),
        ("TGFb", "Snail1", True),
        ("Zeb1", "Ovol2", False),
        ("miR200", "Zeb1", False),
        ("Ovol2", "Zeb1", False),
        ("Snail1", "Zeb1", True),
        ("Snail1", "miR34a", False),
        ("Zeb1", "miR34a", False),
    )
    edges = tuple(
        Edge(names.index(source), names.index(target), activating, f"{source}_to_{target}")
        for source, target, activating in signed_edges
    )
    model = RegulatoryModel(
        node_names=names,
        edges=edges,
        logic=(
            product_logic((0,), (1,)),
            product_logic((2,), (3,)),
            product_logic((4,), (5,), (6,)),
            product_logic((7,)),
            product_logic((8,), (9,), (10,)),
            product_logic((11,), (12,)),
        ),
        network_spec=(
            "TGFb   : (~miR200)(~Ovol2) : M E\n"
            "miR200 : (~Snail1)(~Zeb1) : M E\n"
            "Snail1 : (~Snail1)(~miR34a)(TGFb) : M E\n"
            "Ovol2  : (~Zeb1) : M E\n"
            "Zeb1   : (~miR200)(~Ovol2)(Snail1) : M E\n"
            "miR34a : (~Snail1)(~Zeb1) : M E\n"
        ),
        target_region=7_314_075_446,
        name="emt",
        edge_blowup="none",
    )
    # Half-lives in hours: TGFb from the model value 0.9/h (Hong et al. 2015), the
    # microRNAs 24 h (Kingston and Bartel 2019), SNAIL1 25 min (Zhou et al. 2004),
    # OVOL2 8 h (Zhang et al. 2022), ZEB1 2.5 h (Chen et al. 2015; Abshire et al. 2016).
    half_life = np.array([np.log(2) / 0.9, 24.0, 25.0 / 60.0, 8.0, 2.5, 24.0])
    gamma = np.log(2) / half_life
    threshold_products = np.array([0.32, 6.3, 0.35, 0.42, 0.21, 0.52, 3.1, 0.13, 3.2, 5.0, 0.13, 0.16, 0.75])
    theta = threshold_products / gamma[[edge.source for edge in edges]]
    parameters = RegulatoryParameters.from_arrays(
        low=[0.32, 0.31, 0.32, 0.32, 0.28, 1.7, 0.13, 4.0, 0.13, 0.75, 0.18, 0.22, 0.22],
        high=[3.2, 2.9, 3.2, 3.1, 0.47, 7.9, 0.57, 7.9, 0.42, 7.5, 0.32, 1.0, 1.1],
        theta=theta,
        gamma=gamma,
        hill_exponent=15.0,
        ramp_width=0.05 * theta,
    )
    return model, parameters


BUILDERS = {
    "toggle": toggle_switch,
    "repressilator": repressilator,
    "mixed-2": mixed_2,
    "mixed-3": mixed_3,
    "emt": emt,
}
