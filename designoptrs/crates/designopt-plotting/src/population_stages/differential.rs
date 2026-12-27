// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Replay differential evolution from retained decisions. The mutation rule determines
//! which random sources contribute, which pairs form differences and where the step starts.

use super::{
    DONOR_NOTE, LegendSymbol, PanelContent, PopulationStageRecord, RECOMBINATION_NOTE, RingRole,
    all_rows, connector_sample, masked, row, styles, traced_target,
};
use crate::{Result, field::number_text, frame::Shape, invalid};

/// SaDE stores five random rows even for rules that use only three or four.
const STRATEGIES: [(&str, usize, &str); 4] = [
    ("DE/rand/1/bin", 3, "$v=p_{r1}+F(p_{r2}-p_{r3})$"),
    (
        "DE/rand-to-best/2/bin",
        4,
        "$v=p_t+F\\,[(p_b-p_t)+(p_{r1}-p_{r2})+(p_{r3}-p_{r4})]$",
    ),
    (
        "DE/rand/2/bin",
        5,
        "$v=p_{r1}+F\\,[(p_{r2}-p_{r3})+(p_{r4}-p_{r5})]$",
    ),
    (
        "DE/current-to-rand/1",
        3,
        "$v=p_t+K(p_{r1}-p_t)+F(p_{r2}-p_{r3})$",
    ),
];

/// The rank-directed and current-to-rand rules start at the target.
fn target_base(strategy: usize) -> bool {
    matches!(strategy, 1 | 3)
}

/// Retained F and CR alone are also possible under fixed control.
pub(super) fn adaptive(record: &PopulationStageRecord<'_>) -> bool {
    matches!(record, PopulationStageRecord::DifferentialEvolution { strategy_indices, adaptation, .. }
        if strategy_indices.is_some() || adaptation.is_some_and(|a| a.member_mutation_factors.is_some()))
}

/// A missing list of forced coordinates says nothing about the crossover policy.
fn whole_vector(record: &PopulationStageRecord<'_>) -> bool {
    matches!(record, PopulationStageRecord::DifferentialEvolution {
        strategy_indices: None, forced_coordinates: Some(forced), ..
    } if forced.iter().all(Option::is_none))
}

/// Check aligned rows and reject inconsistent decisions before using any index.
pub(super) fn check(record: &PopulationStageRecord<'_>) -> Result<()> {
    let PopulationStageRecord::DifferentialEvolution {
        starting_population,
        donor_indices,
        strategy_indices,
        starting_best_index,
        donor_coordinates,
        forced_coordinates,
        adaptation,
        donor_vectors,
        trial_vectors,
        accepted,
        ..
    } = *record
    else {
        unreachable!()
    };
    let (n, d) = starting_population.dim();
    let sade = strategy_indices.is_some();
    let whole = whole_vector(record);
    let adaptive = adaptive(record);
    if donor_indices.dim() != (n, if sade { 5 } else { 3 })
        || donor_vectors.dim() != (n, d)
        || trial_vectors.dim() != (n, d)
        || accepted.len() != n
        || donor_coordinates.is_some_and(|mask| mask.dim() != (n, d))
        || forced_coordinates.is_some_and(|forced| forced.len() != n)
    {
        return Err(invalid(
            "differential evolution needs one row per member and three donor indices per row, or five for SaDE",
        ));
    }
    if donor_indices.iter().any(|&i| i >= n) || starting_best_index.is_some_and(|i| i >= n) {
        return Err(invalid(
            "donor indices and starting_best_index must refer to the starting population",
        ));
    }
    if let Some(strategies) = strategy_indices {
        if strategies.len() != n || strategies.iter().any(|&i| i >= 4) {
            return Err(invalid(
                "strategy_indices must contain one index from 0 to 3 per member",
            ));
        }
        if strategies.contains(&1) && starting_best_index.is_none() {
            return Err(invalid(
                "DE/rand-to-best/2/bin requires starting_best_index",
            ));
        }
    }
    if let Some(a) = adaptation {
        let members = a.member_mutation_factors.is_some();
        if a.mutation_factors.len() != n
            || a.crossover_probabilities.len() != n
            || a.member_mutation_factors.is_some_and(|v| v.len() != n)
            || a.member_crossover_probabilities
                .is_some_and(|v| v.len() != n)
            || a.attraction_factors.is_some_and(|v| v.len() != n)
            || members != a.member_crossover_probabilities.is_some()
            || (members && (sade || whole))
            || (!sade && (a.strategy_probabilities.is_some() || a.attraction_factors.is_some()))
        {
            return Err(invalid(
                "adaptation must match the differential evolution control and member count",
            ));
        }
        if a.strategy_probabilities.is_some_and(|p| {
            p.iter().any(|v| !(0.0..=1.0).contains(v))
                || (p.iter().sum::<f64>() - 1.0).abs() > 1e-12
        }) {
            return Err(invalid(
                "strategy probabilities must be nonnegative and sum to one",
            ));
        }
    }
    for (i, &won) in accepted.iter().enumerate() {
        let skipped = strategy_indices.is_some_and(|s| s[i] == 3);
        if adaptive {
            let ids = donor_indices.row(i);
            if ids
                .iter()
                .enumerate()
                .any(|(j, &index)| index == i || ids.iter().take(j).any(|&other| other == index))
            {
                return Err(invalid(
                    "adaptive donor indices must be distinct and exclude the target",
                ));
            }
        }
        if let Some(forced) = forced_coordinates {
            match forced[i] {
                Some(j) if j >= d || skipped || donor_coordinates.is_some_and(|m| !m[(i, j)]) => {
                    return Err(invalid("forced coordinate must select a donor coordinate"));
                }
                None if !skipped && !whole => {
                    return Err(invalid("binomial crossover requires a forced coordinate"));
                }
                _ => {}
            }
        }
        if let Some(mask) = donor_coordinates {
            let count = mask.row(i).iter().filter(|&&b| b).count();
            if (skipped && count != d)
                || (whole && count != 0 && count != d)
                || (adaptive && count == 0)
            {
                return Err(invalid(
                    "donor_coordinates contradict the recorded crossover",
                ));
            }
        }
        // A forced coordinate and the current-to-rand rule still specify donor
        // coordinates when the full source mask is unavailable.
        let forced = forced_coordinates.and_then(|rows| rows[i]);
        let matches_trial = |j: usize, expected: f64| {
            let actual = trial_vectors[(i, j)];
            actual == expected || (actual.is_nan() && expected.is_nan())
        };
        let consistent = if let Some(mask) = donor_coordinates {
            (0..d).all(|j| {
                let source = if mask[(i, j)] {
                    donor_vectors
                } else {
                    starting_population
                };
                matches_trial(j, source[(i, j)])
            })
        } else if skipped || whole {
            (0..d).all(|j| matches_trial(j, donor_vectors[(i, j)]))
                || (whole && (0..d).all(|j| matches_trial(j, starting_population[(i, j)])))
        } else if adaptive || forced.is_some() {
            (0..d).all(|j| {
                matches_trial(j, donor_vectors[(i, j)])
                    || (forced != Some(j) && matches_trial(j, starting_population[(i, j)]))
            })
        } else {
            // Records with no crossover evidence can include missing plot coordinates.
            true
        };
        if !consistent {
            return Err(invalid(
                "trial_vectors contradict the recorded coordinate sources",
            ));
        }
        if let Some(a) = adaptation {
            let cr = a.crossover_probabilities[i];
            if !a.mutation_factors[i].is_finite()
                || (skipped && !cr.is_nan())
                || (!skipped && !(0.0..=1.0).contains(&cr))
                || (skipped
                    && a.attraction_factors
                        .is_some_and(|k| !(0.0..=1.0).contains(&k[i])))
            {
                return Err(invalid("trial controls contradict the recorded strategy"));
            }
            if won
                && (a
                    .member_mutation_factors
                    .is_some_and(|m| m[i] != a.mutation_factors[i])
                    || a.member_crossover_probabilities.is_some_and(|m| m[i] != cr))
            {
                return Err(invalid("an accepted jDE trial must pass on both controls"));
            }
        }
    }
    Ok(())
}

/// Keep the explanatory text true for the complete generation, including mixed strategies.
pub(super) fn notes(record: &PopulationStageRecord<'_>) -> Vec<String> {
    if adaptive(record) {
        let mut lines =
            vec!["$p_i$ is member $i$. The donor is $v$ projected onto the domain.".into()];
        if matches!(
            record,
            PopulationStageRecord::DifferentialEvolution {
                strategy_indices: Some(_),
                ..
            }
        ) {
            lines.push("Only current-to-rand skips binomial crossover.".into());
        }
        return lines;
    }
    let rule = if whole_vector(record) {
        "Whole-vector crossover takes either the complete donor or the complete target."
    } else if matches!(
        record,
        PopulationStageRecord::DifferentialEvolution {
            forced_coordinates: Some(_),
            ..
        }
    ) {
        RECOMBINATION_NOTE
    } else {
        "Each trial coordinate comes from the donor vector or the target."
    };
    vec![DONOR_NOTE.into(), rule.into()]
}

/// Report the strategy and controls of the highlighted target only.
pub(super) fn title(record: &PopulationStageRecord<'_>) -> Vec<String> {
    let PopulationStageRecord::DifferentialEvolution {
        donor_indices,
        strategy_indices,
        starting_best_index,
        donor_coordinates,
        adaptation,
        accepted,
        ..
    } = *record
    else {
        unreachable!()
    };
    let t = traced_target(accepted);
    let outcome = if accepted[t] { "accepted" } else { "rejected" };
    let ids = donor_indices.row(t);
    // Equal donor and target values do not tell us which one supplied a coordinate.
    let sources = donor_coordinates
        .map(|mask| {
            let mask = mask.row(t);
            if mask.len() == 2 {
                let [first, second] = [0, 1].map(|j| if mask[j] { "donor" } else { "target" });
                format!("Trial $x_1$ from {first}, $x_2$ from {second}")
            } else if mask.iter().all(|&v| v) {
                "Trial takes every coordinate from the donor.".into()
            } else if mask.iter().all(|&v| !v) {
                "Trial takes every coordinate from the target.".into()
            } else {
                let donor = mask
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v)
                    .map(|(i, _)| (i + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "Trial coordinates from the donor: {donor}. The others come from the target."
                )
            }
        })
        .unwrap_or_else(|| "Trial coordinate sources were not recorded.".into());
    if !adaptive(record) {
        let [r1, r2, r3] = [0, 1, 2].map(|j| ids[j] + 1);
        let mut lines = vec![format!(
            "highlighted: target {}; donor members r1, r2, r3 = {r1}, {r2}, {r3}; trial {outcome}",
            t + 1
        )];
        lines.push(sources);
        return lines;
    }
    let method = if strategy_indices.is_some() {
        "SaDE"
    } else {
        "jDE"
    };
    let strategy = strategy_indices.map_or(0, |s| s[t]);
    let (name, count, rule) = STRATEGIES[strategy];
    let mut lines = vec![format!(
        "{method}, target t={}, {name}, trial {outcome}",
        t + 1
    )];
    let mut members = (0..count)
        .map(|j| format!("r{}={}", j + 1, ids[j] + 1))
        .collect::<Vec<_>>();
    if strategy == 1 {
        members.push(format!("best b={}", starting_best_index.unwrap() + 1));
    }
    lines.push(members.join(", "));
    if let Some(a) = adaptation {
        let mut controls = Vec::new();
        if let Some(p) = a.strategy_probabilities {
            controls.push(format!(
                "Strategy probability = {}",
                number_text(p[strategy])
            ));
        }
        controls.push(format!("F = {}", number_text(a.mutation_factors[t])));
        if strategy != 3 {
            controls.push(format!(
                "CR = {}",
                number_text(a.crossover_probabilities[t])
            ));
        } else if let Some(k) = a.attraction_factors {
            controls.push(format!("K = {}", number_text(k[t])));
        }
        if strategy_indices.is_none() {
            controls.push(
                if accepted[t] {
                    "strict improvement, F and CR kept for the next iteration"
                } else {
                    "Trial controls discarded"
                }
                .into(),
            );
        }
        lines.push(controls.join(", "));
    }
    lines.push(rule.into());
    if strategy == 3 {
        lines.push("Trial = donor (no crossover)".into());
    } else {
        lines.push(sources);
    }
    lines
}

/// Build the four differential evolution panels from one frozen starting population.
pub(super) fn panels<'a>(
    record: &PopulationStageRecord<'a>,
    adaptive: bool,
    has_sade: bool,
) -> Vec<PanelContent<'a>> {
    let PopulationStageRecord::DifferentialEvolution {
        starting_population: current,
        donor_indices,
        strategy_indices,
        starting_best_index,
        donor_vectors: donors,
        trial_vectors: trials,
        accepted,
        ..
    } = *record
    else {
        unreachable!()
    };
    let n = current.nrows();
    let strategy = |i: usize| strategy_indices.map_or(0, |s| s[i]);
    let count = |i| STRATEGIES[strategy(i)].1;
    let base = |i| {
        if target_base(strategy(i)) {
            row(current, i)
        } else {
            row(current, donor_indices[(i, 0)])
        }
    };
    let members = |i| {
        (0..count(i))
            .map(|j| row(current, donor_indices[(i, j)]))
            .collect::<Vec<_>>()
    };
    // Four active sources make two pairs. Three or five start with an unpaired row.
    let pairs = |i| {
        let points = members(i);
        if adaptive {
            points[points.len() % 2..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| vec![p[1], p[0]])
                .collect::<Vec<_>>()
        } else {
            vec![vec![points[0], points[1], points[2], points[0]]]
        }
    };
    let mut is_donor = vec![false; n];
    for i in 0..n {
        for j in 0..count(i) {
            is_donor[donor_indices[(i, j)]] = true;
        }
    }
    let selected = masked(current, &is_donor, true);
    let sample = connector_sample(n);
    let selection = sample.iter().copied().flat_map(pairs).collect();
    let donor_lines = sample
        .iter()
        .map(|&i| vec![base(i), row(donors, i)])
        .collect();
    let recombination = sample
        .iter()
        .filter(|&&i| strategy(i) != 3)
        .map(|&i| vec![row(current, i), row(trials, i)])
        .collect();
    let target = traced_target(accepted);
    let rule = strategy(target);
    let target_row = row(current, target);
    let trial_row = row(trials, target);
    let donor_row = row(donors, target);
    let mut sources = members(target)
        .into_iter()
        .enumerate()
        .map(|(i, point)| (point, format!("r{}", i + 1)))
        .collect::<Vec<_>>();
    let mut differences = if adaptive {
        pairs(target)
    } else {
        vec![vec![sources[2].0, sources[1].0]]
    };
    if rule == 1 {
        let best = row(current, starting_best_index.unwrap());
        sources.push((best, "best".into()));
        differences.insert(0, vec![target_row, best]);
    } else if rule == 3 {
        differences.insert(0, vec![target_row, sources[0].0]);
    }

    let mut selection_panel = PanelContent::new();
    selection_panel.layer("population member", all_rows(current), styles::member());
    selection_panel.layer(
        if adaptive {
            "source for any target"
        } else {
            "selected donor member"
        },
        selected.clone(),
        styles::selected(1.3),
    );
    selection_panel.connectors.push((
        if adaptive {
            "random difference pairs"
        } else {
            "donor members, joined"
        },
        false,
        selection,
    ));
    selection_panel.links = pairs(target);
    selection_panel.rings.push((
        target_row,
        if adaptive {
            "target".into()
        } else {
            format!("target {}", target + 1)
        },
    ));
    selection_panel.rings.extend(sources.iter().cloned());
    selection_panel.stacks = vec![("members", all_rows(current))];
    selection_panel.extras = vec![
        ("highlighted target", LegendSymbol::Ring(RingRole::Target)),
        (
            if adaptive {
                "contributing members"
            } else {
                "donor members of the target"
            },
            LegendSymbol::Ring(RingRole::Member),
        ),
        (
            if adaptive {
                "pairs for this target"
            } else {
                "members for this target"
            },
            LegendSymbol::Links { dashed: false },
        ),
    ];

    let mut donor_panel = PanelContent::new();
    donor_panel.layer("population member", all_rows(current), styles::member());
    donor_panel.layer(
        if adaptive {
            "source for any target"
        } else {
            "selected donor member"
        },
        selected,
        styles::selected(1.3),
    );
    donor_panel.layer("donor vector", all_rows(donors), styles::star(2.0, 1.0));
    donor_panel.connectors.push((
        if adaptive {
            "base to donor"
        } else {
            "base member $x_{r1}$ to its donor vector"
        },
        false,
        donor_lines,
    ));
    donor_panel.stacks = vec![("members", all_rows(current)), ("donors", all_rows(donors))];
    donor_panel.step = Some((base(target), donor_row));
    donor_panel.links = differences;
    donor_panel.dashed_links = true;
    if target_base(rule) {
        donor_panel.rings.push((target_row, "target (base)".into()));
    } else if adaptive {
        sources[0].1 = "r1 (base)".into();
    }
    donor_panel.rings.extend(sources);
    donor_panel.rings.push((donor_row, "donor".into()));
    if adaptive {
        donor_panel
            .extras
            .push(("contributing members", LegendSymbol::Ring(RingRole::Member)));
        if has_sade {
            donor_panel
                .extras
                .push(("target as base", LegendSymbol::Ring(RingRole::Target)));
        }
    }
    donor_panel.extras.extend([
        (
            if adaptive {
                "highlighted donor"
            } else {
                "donor vector of the target"
            },
            LegendSymbol::Ring(RingRole::Donor),
        ),
        (
            if adaptive {
                "step from base"
            } else {
                "step of the target: $x_{r1}$ to its donor vector"
            },
            LegendSymbol::Step,
        ),
        (
            if adaptive {
                "differences"
            } else {
                "difference $x_{r3}$ to $x_{r2}$"
            },
            LegendSymbol::Links { dashed: true },
        ),
    ]);

    let trace = |panel: &mut PanelContent<'a>| {
        panel.links = vec![vec![target_row, trial_row]];
        panel.rings = vec![(target_row, "target".into()), (trial_row, "trial".into())];
        panel.extras = vec![
            ("highlighted target", LegendSymbol::Ring(RingRole::Target)),
            ("highlighted trial", LegendSymbol::Ring(RingRole::Trial)),
        ];
    };
    let mut recombination_panel = PanelContent::new();
    recombination_panel.layer("target vector", all_rows(current), styles::member());
    recombination_panel.layer("donor vector", all_rows(donors), styles::star(2.0, 0.45));
    recombination_panel.layer("trial vector", all_rows(trials), styles::candidate());
    recombination_panel.connectors.push((
        if adaptive {
            "crossover trials"
        } else {
            "target to its trial vector"
        },
        false,
        recombination,
    ));
    trace(&mut recombination_panel);
    recombination_panel
        .rings
        .insert(1, (donor_row, "donor".into()));
    recombination_panel.extras.insert(
        1,
        ("highlighted donor", LegendSymbol::Ring(RingRole::Donor)),
    );
    recombination_panel
        .extras
        .push(("target to trial", LegendSymbol::Links { dashed: false }));
    recombination_panel.stacks = vec![
        ("targets", all_rows(current)),
        ("donors", all_rows(donors)),
        ("trials", all_rows(trials)),
    ];
    if rule == 3 {
        recombination_panel.links.clear();
    }

    let won = accepted.iter().filter(|&&a| a).count();
    let mut survivor_panel = PanelContent::new();
    survivor_panel.layer(
        "target kept",
        masked(current, accepted, false),
        styles::fate(Shape::Circle, 1.0, true),
    );
    survivor_panel.layer(
        "trial rejected",
        masked(trials, accepted, false),
        styles::fate(Shape::Triangle, 1.2, false),
    );
    survivor_panel.layer(
        "target replaced",
        masked(current, accepted, true),
        styles::fate(Shape::Circle, 1.0, false),
    );
    survivor_panel.layer(
        "trial accepted",
        masked(trials, accepted, true),
        styles::fate(Shape::Triangle, 1.2, true),
    );
    survivor_panel.counts = Some([n - won, n - won, won, won]);
    survivor_panel.stacks = vec![
        (
            "kept",
            masked(current, accepted, false)
                .into_iter()
                .chain(masked(trials, accepted, true))
                .collect(),
        ),
        (
            "discarded",
            masked(current, accepted, true)
                .into_iter()
                .chain(masked(trials, accepted, false))
                .collect(),
        ),
    ];
    trace(&mut survivor_panel);
    survivor_panel.extras.push((
        "competing target and trial",
        LegendSymbol::Links { dashed: false },
    ));
    vec![
        selection_panel,
        donor_panel,
        recombination_panel,
        survivor_panel,
    ]
}
