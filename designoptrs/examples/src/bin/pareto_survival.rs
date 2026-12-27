//! Which five locations survive when one Pareto front has more than five designs?
//!
//! Minimize the distances from x to zero and one. Between these endpoints, moving
//! closer to one increases the distance to the other. The archive keeps all observed
//! tradeoffs. The population has only five places, so the search must split this front.
//! Each parent starts at or to the left of zero and has a different dominance rank.
//! The three rules therefore agree on parent tournaments. The same seed gives the
//! same children. Only the survivor selection changes in this generation.
//!
//! - Crowding distance keeps the endpoints and favors wide spans between a design's
//!   neighbors. Both objectives span the same interval on this straight front.
//! - Each design joins the niche of its nearest reference line through the normalized
//!   ideal point. Both intercepts equal one here. All five niches have candidates,
//!   so each contributes the design with the smallest perpendicular distance.
//! - The desired distances (0.3, 0.5) sum to less than one and cannot both be attained.
//!   The aspiration point favors the five nearest designs in scaled objective space.
//!   The scales are the spans over all parents and children, including dominated ones.
//!   The parent at -0.4 sets the second span to 1.4. The circle through the fifth
//!   survivor becomes an ellipse in raw units. With `epsilon = 0`, only duplicates
//!   lose priority through clearing. This front has none.
//!
//! The seed gives one exchange. Crowding keeps the wider span near x = 0.587.
//! The middle line favors x = 0.492. Both survive under the aspiration rule.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin pareto_survival`.
//! The run saves `pareto_survival.svg` and opens the figure index. Use `--no-show` to
//! suppress the window or `--no-save` to print and check the survivors without saving.

//!
//! Next, minimize the squared distances to (0, 0) and (1, 0). At each x, y = 0
//! minimizes both costs. Along the segment, reducing one cost increases the other.
//! The exact front satisfies sqrt(f1) + sqrt(f2) = 1. Its dominated area up to (1, 1)
//! is the integral of 2 sqrt(u) - u from zero to one, or 5/6. The area detects gaps.
//! The nondominated sorting genetic algorithm III uses 16 lines here. Try eight.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::{
    SvgPlot,
    style::{FONT_FAMILY, NEUTRAL_COLOR, item_color},
};
use designopt_point::multiobjective::reference_directions;
use designopt_point::population::{
    ParetoIteration, ParetoSearchOptions, ParetoSurvival, pareto_search,
};
use ndarray::{Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::fmt::Write;

/// Solve one generation from five parents with distinct dominance ranks.
fn generation(rule: ParetoSurvival, directions: &Array2<f64>) -> Result<ParetoIteration> {
    let parents = array![[-0.4], [-0.3], [-0.2], [-0.1], [0.0]];
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0].abs(), (1.0 - x[0]).abs()]);
    let mut options = ParetoSearchOptions {
        survival: rule,
        population_size: 5,
        offspring_size: Some(20),
        max_iterations: 1,
        mutation_rate: 1.0,
        mutation_scale: 0.45,
        ..Default::default()
    };
    match rule {
        ParetoSurvival::Crowding | ParetoSurvival::AdaptiveGeometry => (),
        ParetoSurvival::ReferenceDirections => {
            options.reference_directions = Some(directions.clone())
        }
        ParetoSurvival::ReferencePoints => {
            options.aspiration_points = Some(array![[0.3, 0.5]]);
            options.epsilon = Some(0.0);
        }
    }
    let result = pareto_search(
        &mut objective,
        &DesignBox::new(array![-0.4], array![1.0])?,
        Some(parents.view()),
        &mut ChaCha8Rng::seed_from_u64(1297),
        &options,
        None,
    )?;
    result.history.into_iter().next().ok_or_else(|| {
        DesignOptError::Numerical("Pareto search did not complete a generation.".into())
    })
}

/// The front is ordered by location. Each interior design has a neighbor on either side.
fn neighbors(front: &[f64], x: f64) -> (f64, f64) {
    let i = front.partition_point(|&v| v < x);
    (front[i - 1], front[i + 1])
}

/// Euclidean distance after division by the two objective spans.
fn aspiration_distance(x: f64) -> f64 {
    (x - 0.3).hypot((1.0 - x - 0.5) / 1.4)
}

/// Compare the two interior designs exchanged by crowding and reference lines.
struct Comparison {
    front: Vec<f64>,
    survivors: [Vec<f64>; 3],
    wide: f64,
    close: f64,
    line_distance: f64,
    radius: f64,
}

/// Check that only survivor selection changed and that the recorded swap fits both rules.
fn compare(directions: &Array2<f64>) -> Result<Comparison> {
    let records = [
        generation(ParetoSurvival::Crowding, directions)?,
        generation(ParetoSurvival::ReferenceDirections, directions)?,
        generation(ParetoSurvival::ReferencePoints, directions)?,
    ];
    let [base, spread, focused] = &records;
    let children = &base.offspring.as_ref().unwrap().points;
    if records[1..].iter().any(|r| {
        r.pareto_objectives != base.pareto_objectives
            || r.offspring.as_ref().unwrap().points != children
    }) {
        return Err(DesignOptError::Numerical(
            "The runs need the same children and front.".into(),
        ));
    }
    let mut front = base.pareto_objectives.as_ref().unwrap().column(0).to_vec();
    front.sort_by(f64::total_cmp);
    let survivors = records.each_ref().map(|r| {
        let mut x = r.population.as_ref().unwrap().points.column(0).to_vec();
        x.sort_by(f64::total_cmp);
        x
    });
    let [crowding, lines, points] = &survivors;
    let mut niches = spread.niche_indices.clone().unwrap_or_default();
    niches.sort_unstable();
    if front.first() != Some(&0.0)
        || front.last() != Some(&1.0)
        || children.iter().filter(|&&x| x >= 0.0).count() + 1 != front.len()
        || niches != [0, 1, 2, 3, 4]
        || focused.cleared.as_deref() != Some(&[false; 5])
        || focused.preference_ranks.as_deref() != Some(&[1, 2, 3, 4, 5])
    {
        return Err(DesignOptError::Numerical(
            "Expected a distinct front spanning both endpoints, five occupied niches and five uncleared winners.".into(),
        ));
    }
    let unique = |a: &[f64], b: &[f64]| {
        a.iter()
            .copied()
            .filter(|x| !b.contains(x))
            .collect::<Vec<_>>()
    };
    let wide = unique(crowding, lines);
    let close = unique(lines, crowding);
    let (&[wide], &[close]) = (wide.as_slice(), close.as_slice()) else {
        return Err(DesignOptError::Numerical(
            "Expected one exchange between the first two rules.".into(),
        ));
    };
    let (a, b) = neighbors(&front, wide);
    let (c, d) = neighbors(&front, close);
    let middle = spread
        .niche_indices
        .as_ref()
        .unwrap()
        .iter()
        .position(|&i| i == 2)
        .unwrap();
    let line_distance = spread.niche_distances.as_ref().unwrap()[middle];
    let radius = points
        .iter()
        .copied()
        .map(aspiration_distance)
        .fold(0.0, f64::max);
    if b - a <= d - c
        || !points.contains(&wide)
        || !points.contains(&close)
        || spread.population.as_ref().unwrap().points[[middle, 0]] != close
        || line_distance >= middle_distance(wide)
        || front
            .iter()
            .any(|&x| (aspiration_distance(x) <= radius) != points.contains(&x))
    {
        return Err(DesignOptError::Numerical(
            "The recorded survivor choices disagree with the comparison.".into(),
        ));
    }
    Ok(Comparison {
        front,
        survivors,
        wide,
        close,
        line_distance,
        radius,
    })
}

/// On this front the projection onto the middle reference line is (0.5, 0.5).
fn middle_distance(x: f64) -> f64 {
    (x - 0.5).abs() * std::f64::consts::SQRT_2
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare three rules for selecting survivors from one Pareto front.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let directions = reference_directions(2, 4, None)?;
    explain_steps(&out, &directions)?;

    // Let the solver sample its own initial population for the full search.
    let domain = DesignBox::new(array![0., -0.5], array![1., 0.5])?;
    let mut distances = |x: ArrayView1<'_, f64>| {
        Ok(designopt_examples::pareto_search_demo::distance_objectives(
            x,
        ))
    };
    let mut search = designopt_point::population::ParetoProblem::new(&mut distances, &domain);
    let controls = ParetoSearchOptions {
        population_size: 16,
        survival: ParetoSurvival::ReferenceDirections,
        reference_directions: Some(reference_directions(2, 15, None)?),
        max_iterations: 20,
        ..Default::default()
    };
    let full = designopt_point::population::pareto_search_with_domain(
        &mut search,
        None,
        &mut ChaCha8Rng::seed_from_u64(7),
        &controls,
        &designopt_point::population::PopulationFeasibilityOptions::default(),
        None,
    )?;
    designopt_examples::pareto_search_demo::show_distance_archive(&out, &full)?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput, directions: &Array2<f64>) -> Result<()> {
    let study = compare(directions)?;
    say!(
        out,
        "The common archive holds {} tradeoffs.",
        study.front.len()
    );
    say!(out, "Surviving locations x in increasing order");
    for (name, members) in [
        "Crowding distance",
        "Reference directions",
        "Aspiration point",
    ]
    .iter()
    .zip(&study.survivors)
    {
        say!(out, "{name:22} {members:.3?}");
    }
    say!(
        out,
        "The wider neighbor span favors x = {:.3}. The middle line favors x = {:.3}.",
        study.wide,
        study.close
    );
    say!(
        out,
        "The fifth survivor lies {:.3} scaled units from (0.3, 0.5).",
        study.radius
    );
    if out.folder().is_some() {
        out.write_svg("pareto_survival.svg", &survival_svg(&study, directions))?;
    }
    Ok(())
}

/// Draw three equally scaled objective planes. The straight front maps x to (x, x) in screen units.
fn survival_svg(study: &Comparison, directions: &Array2<f64>) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let neutral = hex(NEUTRAL_COLOR);
    let title = format!("Which 5 of the {} tradeoffs survive?", study.front.len());
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="532" viewBox="0 0 1080 532">
<title>{title}</title><desc>Each panel marks the survivors on the same recorded front.</desc>
<rect width="1080" height="532" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="16" fill="#192b3e">
<text x="540" y="30" font-size="23">{title}</text>
<text transform="translate(22 286) rotate(-90)" font-size="17">Distance to one  |1 − x|</text>"##
    );
    let titles = [
        (
            "Crowding distance",
            "Keep both ends and prefer wider",
            "spans between neighboring designs.",
        ),
        (
            "Reference directions",
            "Group designs by their nearest line.",
            "Keep the closest design in each group.",
        ),
        (
            "Aspiration point",
            "Divide horizontal gaps by 1 and",
            "vertical gaps by 1.4. Keep the 5 nearest.",
        ),
    ];
    for (panel, (heading, first, second)) in titles.into_iter().enumerate() {
        let left = 68 + panel * 348;
        write!(svg,r##"<g transform="translate({left} 158)">
<text x="126" y="-89" font-size="19">{heading}</text>
<g fill="#364b62"><text x="126" y="-63">{first}</text><text x="126" y="-43">{second}</text></g>
<path d="M0 0H252V252H0Z M126 252v-5 M0 126h5" stroke="#d7dee6" fill="none"/>
<g font-size="15"><text y="275">0</text><text x="126" y="275">0.5</text><text x="252" y="275">1</text>
<g text-anchor="end"><text x="-12" y="257">0</text><text x="-12" y="131">0.5</text><text x="-12" y="5">1</text></g></g>
<text x="126" y="302" font-size="17">Distance to zero  |x|</text>"##).unwrap();
        let wide = study.wide;
        let close = study.close;
        if panel == 0 {
            let (a, b) = neighbors(&study.front, wide);
            let (c, d) = neighbors(&study.front, close);
            let (l, r) = (252. * a, 252. * b);
            write!(svg,r##"<path d="M{l:.2} {l:.2}V98H{r:.2}V{r:.2}" stroke="{blue}" stroke-width="1.5" fill="none"/>
<text x="164" y="92" fill="{blue}">Wider span</text>
<path d="M164 102L{w:.2} {w:.2}" stroke="{blue}" stroke-width="1.2"/>
<g text-anchor="end">
<text x="{cx:.2}" y="{cy:.2}">{close:.3}</text>
<text x="{wx:.2}" y="{wy:.2}" fill="{blue}">{wide:.3}</text></g>
<text x="172" y="20">Span in |x|</text>
<text x="172" y="41" fill="{blue}" font-weight="bold">{:.3} at x = {wide:.3}</text>
<text x="172" y="62">{:.3} at x = {close:.3}</text>"##,b-a,d-c,w=252.*wide,cx=252.*close-12.,cy=252.*close+10.,wx=252.*wide-12.,wy=252.*wide+10.).unwrap();
        } else if panel == 1 {
            for row in directions.rows() {
                write!(svg,r#"<path d="M0 252L{:.2} {:.2}" stroke="{purple}" stroke-width="1.7" stroke-dasharray="6 4"/>"#,252.*row[0],252.*(1.-row[1])).unwrap();
            }
            write!(
                svg,
                r##"<path d="M0 246l6 6 -6 6 -6 -6Z" fill="{purple}"/>
<text x="161" y="20">Distance to middle line</text>
<text x="166" y="41">{:.3} at x = {wide:.3}</text>
<text x="166" y="62" fill="{blue}" font-weight="bold">{:.3} at x = {close:.3}</text>
<path d="M166 73L134 117" stroke="#43556b" stroke-width="1.4"/>"##,
                middle_distance(wide),
                study.line_distance
            )
            .unwrap();
        } else {
            // The fifth selected distance is a circle radius in scaled coordinates.
            let nearest_excluded = study
                .front
                .iter()
                .copied()
                .filter(|x| !study.survivors[panel].contains(x))
                .min_by(|a, b| aspiration_distance(*a).total_cmp(&aspiration_distance(*b)))
                .expect("the recorded front has more than five designs");
            let outside = 252. * nearest_excluded;
            write!(
                svg,
                r##"<text x="79" y="15">Just outside</text>
<path d="M53 21L{outside:.2} {outside:.2}" stroke="#43556b" stroke-width="1.2"/>"##
            )
            .unwrap();
            let (rx, ry) = (study.radius * 252., study.radius * 252. * 1.4);
            write!(svg,r##"<ellipse cx="75.6" cy="126" rx="{rx:.2}" ry="{ry:.2}" stroke="{purple}" stroke-width="1.7" fill="#fbf1f7"/>
<path d="M75.6 115l2.8 7.5h8l-6.5 5 2.5 8 -6.8 -4.8 -6.8 4.8 2.5 -8 -6.5 -5h8Z" fill="{purple}"/>
<text x="75.6" y="155" fill="{purple}">(0.3, 0.5)</text>
<text x="200" y="99" fill="{blue}">Both survive</text>
<path d="M183 105L{a:.2} {a:.2} M195 105L{b:.2} {b:.2}" stroke="{blue}" stroke-width="1.2"/>"##,
                a = 252. * close, b = 252. * wide).unwrap();
            write!(svg,r##"
<g fill="{purple}"><text x="187" y="20">Fifth-nearest</text><text x="187" y="40">distance = {:.3}</text></g>
<path d="M169 45L{:.2} {:.2}" stroke="{purple}" stroke-width="1.4"/>"##,study.radius,75.6+rx*0.8,126.-ry*0.6).unwrap();
        }
        svg.push_str(r##"<path d="M0 0L252 252" stroke="#a3afbf" stroke-width="1.6"/>"##);
        for x in &study.front {
            let (fill, stroke, r) = if study.survivors[panel].contains(x) {
                (blue.as_str(), "white", 7)
            } else {
                ("white", neutral.as_str(), 5)
            };
            let at = x * 252.;
            write!(svg,r#"<circle cx="{at:.2}" cy="{at:.2}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>"#).unwrap();
        }
        svg.push_str("</g>");
    }
    write!(svg,r##"<g transform="translate(0 501)" text-anchor="start">
<circle cx="185" r="7" fill="{blue}"/><text x="198" y="5">Survivor</text>
<circle cx="294" r="5" fill="white" stroke="{neutral}" stroke-width="2"/><text x="307" y="5">Not selected</text>
<path d="M438 -6l6 6 -6 6 -6 -6Z" fill="{purple}"/><text x="451" y="5">Ideal point</text>
<path d="M566 0h32" stroke="{purple}" stroke-width="1.7" stroke-dasharray="6 4"/><text x="606" y="5">Reference line</text>
<path d="M754 -11l2.8 7.5h8l-6.5 5 2.5 8 -6.8 -4.8 -6.8 4.8 2.5 -8 -6.5 -5h8Z" fill="{purple}"/><text x="773" y="5">Aspiration point</text>
</g></g></svg>"##).unwrap();
    SvgPlot {
        svg,
        plotted: 3 * study.front.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
