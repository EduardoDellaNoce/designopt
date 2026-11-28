//! Named truss topologies and the study settings of the truss teaching studies.
//!
//! A truss topology is the layout of a truss: the node positions, the bars that connect the nodes
//! (the connectivity), the supports, and the loads. A support fixes a displacement coordinate of a
//! node at zero. A movable coordinate is a node coordinate that a design chooses. The base node
//! positions hold NaN there, as [`TrussApplicationDefinition`] expects. "Planar" topologies have two
//! coordinates per node and "spatial" topologies three. The number before `-bar` in a name counts the
//! bars. The number before `-coordinate` counts the movable coordinates, which are the design
//! variables of a movable-node study.
//!
//! The module has three catalogues:
//!
//! - [`truss_topology`] returns one of ten library topologies ([`TrussTopologyName::ALL`]): the base
//!   geometry, the start of the movable coordinates (`initial_design`), their design space, and two
//!   figure suggestions. Lengths are in metres and forces in newtons. The load is 60 kN downward at
//!   one node; the crane jib carries 12 kN at its tip.
//! - [`bar_property_truss_study`] returns one of eight fixed-node topologies
//!   ([`BarPropertyTrussStudyName::ALL`]) with the settings of the bar-property teaching study. Its
//!   design variables are the cross-section and the material of each bar.
//! - [`movable_node_truss_study`] returns one of seven movable-node topologies
//!   ([`MovableNodeTrussStudyName::ALL`]) in millimetres, with the bar properties, the units, two
//!   design spaces, and the settings of the movable-node teaching studies.
//!
//! The movable coordinates follow the node-major order of
//! [`evaluate_movable_node_truss`](crate::evaluate_movable_node_truss): all
//! coordinates of the first movable node in node-row order, then those of the next movable node.
//! `initial_design`, the design spaces, and the evaluator columns use this order. The supports are
//! zero prescribed displacements from [`prescribed_displacements_from_mask`].
//!
//! The catalogue values are teaching benchmarks, not optimized designs. Every entry is rigid at its
//! start, and every start lies inside its design spaces. The functions are infallible, because the
//! data is fixed; the tests build every entry.
//!
//! The study settings are plain values, because the truss crate does not depend on the SSO crate.
//! `trimming_passes` is therefore text with the spelling of the SSO `TrimmingPasses` names
//! (`single`, `reduced`, `full`). Convert it with `designopt_sso::TrimmingPasses::from_name`. The
//! truss crate never acts on it.
//!
//! `camera_position` is a viewpoint in data coordinates for spatial figures. No plotting code is in
//! this crate. Figure code converts the viewpoint to the view angles of its figure library. Let
//! `d = camera_position - target`, where `target` is the center of the bounding box of the plotted
//! nodes. Then the azimuth is `atan2(d_y, d_x)` and the elevation is `atan2(d_z, hypot(d_x, d_y))`.
//! The angles give the viewpoint exactly only with equal axis scaling, because a figure library
//! applies the view angles to the scaled plot box, not to data coordinates. With other scaling, the
//! view is an approximation. `figure_size_multiplier` scales a requested figure size for larger trusses.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use ndarray::{Array1, Array2};
use serde::Serialize;

use crate::{
    TrussAnalysisResult, TrussApplicationDefinition, TrussError, prescribed_displacements_from_mask,
};

/// Name of a library topology of [`truss_topology`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum TrussTopologyName {
    /// `2-bar-planar`: 3 nodes, 2 bars, no movable coordinate. Equals `two_bar_definition(-60000.0)`.
    #[serde(rename = "2-bar-planar")]
    TwoBarPlanar,
    /// `4-bar-planar`: 4 nodes, 4 bars, 2 movable coordinates.
    #[serde(rename = "4-bar-planar")]
    FourBarPlanar,
    /// `2-coordinate-planar`: 5 nodes, 6 bars, 2 movable coordinates.
    #[serde(rename = "2-coordinate-planar")]
    TwoCoordinatePlanar,
    /// `6-bar-planar`: 5 nodes, 6 bars, 4 movable coordinates.
    #[serde(rename = "6-bar-planar")]
    SixBarPlanar,
    /// `18-bar-planar`: 11 nodes, 18 bars, 16 movable coordinates.
    #[serde(rename = "18-bar-planar")]
    EighteenBarPlanar,
    /// `38-bar-planar`: 21 nodes, 38 bars, 36 movable coordinates.
    #[serde(rename = "38-bar-planar")]
    ThirtyEightBarPlanar,
    /// `12-bar-spatial`: 7 nodes, 12 bars, 9 movable coordinates, size 2, with a camera position.
    #[serde(rename = "12-bar-spatial")]
    TwelveBarSpatial,
    /// `21-bar-spatial`: 10 nodes, 21 bars, 18 movable coordinates, size 3.
    #[serde(rename = "21-bar-spatial")]
    TwentyOneBarSpatial,
    /// `39-bar-spatial`: 16 nodes, 39 bars, 36 movable coordinates, size 4, with a camera position.
    #[serde(rename = "39-bar-spatial")]
    ThirtyNineBarSpatial,
    /// `crane-jib`: 151 nodes, 444 bars, 441 movable coordinates; 49 sections, about 50 m long.
    #[serde(rename = "crane-jib")]
    CraneJib,
}

impl TrussTopologyName {
    /// Every library name, in catalogue order.
    pub const ALL: [Self; 10] = [
        Self::TwoBarPlanar,
        Self::FourBarPlanar,
        Self::TwoCoordinatePlanar,
        Self::SixBarPlanar,
        Self::EighteenBarPlanar,
        Self::ThirtyEightBarPlanar,
        Self::TwelveBarSpatial,
        Self::TwentyOneBarSpatial,
        Self::ThirtyNineBarSpatial,
        Self::CraneJib,
    ];

    /// Return the stable name, for example `4-bar-planar`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::TwoBarPlanar => "2-bar-planar",
            Self::FourBarPlanar => "4-bar-planar",
            Self::TwoCoordinatePlanar => "2-coordinate-planar",
            Self::SixBarPlanar => "6-bar-planar",
            Self::EighteenBarPlanar => "18-bar-planar",
            Self::ThirtyEightBarPlanar => "38-bar-planar",
            Self::TwelveBarSpatial => "12-bar-spatial",
            Self::TwentyOneBarSpatial => "21-bar-spatial",
            Self::ThirtyNineBarSpatial => "39-bar-spatial",
            Self::CraneJib => "crane-jib",
        }
    }

    /// Read a stable name (see `name`). The name matches under the choice-name rule of `designopt_core::choice_names`. Return an input error that lists the valid names for any other text.
    pub fn from_name(name: &str) -> TrussAnalysisResult<Self> {
        Self::ALL
            .into_iter()
            .find(|topology| {
                designopt_core::choice_names::choice_name_matches(name, topology.name())
            })
            .ok_or_else(|| {
                TrussError::InvalidInput(format!(
                    "unknown truss topology {name:?}; use one of {}",
                    name_list(Self::ALL.map(Self::name))
                ))
            })
    }
}
designopt_core::assert_choice_names!(TrussTopologyName, name);

/// One library topology: geometry, movable-coordinate start, design space, and figure suggestions.
///
/// [`truss_topology`] returns this record. Lengths are in metres and forces in newtons.
/// The fields are public, so a hand-built record is not checked; the catalogue entries satisfy
/// the invariants stated on each field.
#[derive(Debug, Clone)]
pub struct TrussTopology {
    /// Library name.
    pub name: TrussTopologyName,
    /// Base geometry with NaN at the movable coordinates, zero prescribed displacements at the
    /// supported coordinates (NaN marks a free coordinate), loads, and zero-based connectivity.
    pub definition: TrussApplicationDefinition,
    /// Finite start of the movable coordinates, node-major; one value per NaN coordinate of the
    /// definition. Empty when no coordinate moves.
    pub initial_design: Array1<f64>,
    /// Bounds of the movable coordinates, in the order of `initial_design`.
    /// `None` exactly when no coordinate moves.
    pub design_space: Option<DesignBox>,
    /// Positive finite factor for a requested figure size.
    pub figure_size_multiplier: f64,
    /// Finite viewpoint in data coordinates for spatial figures, or `None` when the entry suggests
    /// none. The module documentation gives the conversion to view angles.
    pub camera_position: Option<[f64; 3]>,
}

/// Return a new record of one library truss topology.
///
/// Input: a library name. Output: the topology in metres and newtons. Every entry carries a 60 kN
/// downward load at one node, except the crane jib with 12 kN at its tip. `2-bar-planar` equals
/// `two_bar_definition(-60000.0)`.
///
/// The planar chains (`18-bar-planar`, `38-bar-planar`) repeat a square panel with a top and a
/// bottom node between two supports and a loaded tip. The spatial chains (`12-bar-spatial`,
/// `21-bar-spatial`, `39-bar-spatial`, `crane-jib`) repeat a triangular section of three nodes. Each
/// section adds three chords along the chain, three diagonals, and a ring of three bars. The crane
/// jib has 49 sections. The design space of a chain entry is the start plus and minus an offset per
/// coordinate, computed in double precision (so `1 - 0.9` gives `0.09999999999999998`).
/// `12-bar-spatial` and the small planar entries have literal bounds.
///
/// Evaluate an entry at its start with the movable-node evaluator:
///
/// ```
/// use designopt_truss::{
///     MovableNodeProperties, TrussTopologyName, evaluate_movable_node_truss, truss_topology,
/// };
/// use ndarray::Axis;
///
/// let topology = truss_topology(TrussTopologyName::FourBarPlanar);
/// assert_eq!(topology.initial_design.to_vec(), [1.0, 0.5]);
/// let designs = topology.initial_design.clone().insert_axis(Axis(0));
/// let properties = MovableNodeProperties::new(1e-4, 210e9);
/// let result = evaluate_movable_node_truss(designs.view(), &topology.definition, &properties)?;
/// assert_eq!(result.physical_feasibility[[0, 0]], f64::NEG_INFINITY); // Rigid at its start.
/// # Ok::<(), designopt_truss::TrussError>(())
/// ```
pub fn truss_topology(name: TrussTopologyName) -> TrussTopology {
    let layout = library_layout(name);
    let initial_design = movable_start(&layout.start_positions, &layout.movable_nodes);
    let design_space = (!layout.movable_nodes.is_empty()).then(|| {
        DesignBox::new(
            Array1::from(layout.lower.clone()),
            Array1::from(layout.upper.clone()),
        )
        .expect("catalogue bounds are valid")
    });
    TrussTopology {
        name,
        definition: definition(&layout, &layout.start_positions, layout.load, true),
        initial_design,
        design_space,
        figure_size_multiplier: layout.figure_size_multiplier,
        camera_position: layout.camera_position,
    }
}

/// Name of a fixed-node topology of [`bar_property_truss_study`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum BarPropertyTrussStudyName {
    /// `2-bar-planar`: library `2-bar-planar`.
    #[serde(rename = "2-bar-planar")]
    TwoBarPlanar,
    /// `4-bar-planar`: library `4-bar-planar` with node 1 at (1, 0), not at the library start (1, 0.5).
    #[serde(rename = "4-bar-planar")]
    FourBarPlanar,
    /// `6-bar-planar`: library `6-bar-planar` at its start.
    #[serde(rename = "6-bar-planar")]
    SixBarPlanar,
    /// `18-bar-planar`: library `18-bar-planar` at its start.
    #[serde(rename = "18-bar-planar")]
    EighteenBarPlanar,
    /// `38-bar-planar`: library `38-bar-planar` at its start.
    #[serde(rename = "38-bar-planar")]
    ThirtyEightBarPlanar,
    /// `12-bar-spatial`: library `12-bar-spatial` at its start.
    #[serde(rename = "12-bar-spatial")]
    TwelveBarSpatial,
    /// `21-bar-spatial`: library `21-bar-spatial` at its start.
    #[serde(rename = "21-bar-spatial")]
    TwentyOneBarSpatial,
    /// `39-bar-spatial`: library `39-bar-spatial` at its start.
    #[serde(rename = "39-bar-spatial")]
    ThirtyNineBarSpatial,
}

impl BarPropertyTrussStudyName {
    /// Every study name, in catalogue order.
    pub const ALL: [Self; 8] = [
        Self::TwoBarPlanar,
        Self::FourBarPlanar,
        Self::SixBarPlanar,
        Self::EighteenBarPlanar,
        Self::ThirtyEightBarPlanar,
        Self::TwelveBarSpatial,
        Self::TwentyOneBarSpatial,
        Self::ThirtyNineBarSpatial,
    ];

    /// Return the stable name, which is the name of its library topology.
    pub const fn name(self) -> &'static str {
        self.topology().name()
    }

    /// Read a stable name (see `name`). The name matches under the choice-name rule of `designopt_core::choice_names`. Return an input error that lists the valid names for any other text.
    pub fn from_name(name: &str) -> TrussAnalysisResult<Self> {
        Self::ALL
            .into_iter()
            .find(|study| designopt_core::choice_names::choice_name_matches(name, study.name()))
            .ok_or_else(|| {
                TrussError::InvalidInput(format!(
                    "unknown bar-property truss study {name:?}; use one of {}",
                    name_list(Self::ALL.map(Self::name))
                ))
            })
    }

    /// Return the library topology that gives the geometry of this study.
    const fn topology(self) -> TrussTopologyName {
        match self {
            Self::TwoBarPlanar => TrussTopologyName::TwoBarPlanar,
            Self::FourBarPlanar => TrussTopologyName::FourBarPlanar,
            Self::SixBarPlanar => TrussTopologyName::SixBarPlanar,
            Self::EighteenBarPlanar => TrussTopologyName::EighteenBarPlanar,
            Self::ThirtyEightBarPlanar => TrussTopologyName::ThirtyEightBarPlanar,
            Self::TwelveBarSpatial => TrussTopologyName::TwelveBarSpatial,
            Self::TwentyOneBarSpatial => TrussTopologyName::TwentyOneBarSpatial,
            Self::ThirtyNineBarSpatial => TrussTopologyName::ThirtyNineBarSpatial,
        }
    }
}
designopt_core::assert_choice_names!(BarPropertyTrussStudyName, name);

/// One fixed-node topology with the settings of the bar-property teaching study.
///
/// [`bar_property_truss_study`] returns this record. The geometry and the boundary conditions are
/// fixed. The cross-section and the material of each bar are the design variables of the calling
/// study, for example the `radius, thickness, modulus` rows of
/// [`evaluate_truss_bar_properties_fixed_material`](crate::evaluate_truss_bar_properties_fixed_material).
/// The settings are selected constants of the teaching study, not optimized values. Larger trusses
/// get more iterations and smaller growth rates, because their design spaces have more variables.
#[derive(Debug, Clone)]
pub struct BarPropertyTrussStudy {
    /// Study name.
    pub name: BarPropertyTrussStudyName,
    /// Finite node positions in metres, zero prescribed displacements at the supported coordinates,
    /// loads in newtons, and zero-based connectivity.
    pub definition: TrussApplicationDefinition,
    /// Positive iteration limit of each SSO phase (exploration and consolidation).
    /// Pass it to both phase limits of the SSO options.
    pub maximum_iterations_per_phase: usize,
    /// Positive finite initial growth rate of the candidate solution spaces (SSO option `growth_rate`).
    pub growth_rate: f64,
    /// SSO trimming-pass name: `single` or `reduced`. Convert with `designopt_sso::TrimmingPasses::from_name`.
    pub trimming_passes: &'static str,
}

/// Return a new record of one fixed-node topology of the bar-property teaching study.
///
/// Input: a study name. Output: the library topology of the same name with its movable coordinates
/// at their start, in metres and newtons (60 kN load). One exception: `4-bar-planar` places node 1
/// at (1, 0), not at the library start (1, 0.5). The study settings
/// (`maximum_iterations_per_phase`, `growth_rate`, `trimming_passes`) are:
///
/// | Name | Iterations per phase | Growth rate | Trimming passes |
/// | --- | --- | --- | --- |
/// | `2-bar-planar` | 150 | 0.01 | `single` |
/// | `4-bar-planar` | 150 | 0.07 | `single` |
/// | `6-bar-planar` | 200 | 0.07 | `single` |
/// | `18-bar-planar` | 200 | 0.01 | `single` |
/// | `38-bar-planar` | 500 | 0.007 | `reduced` |
/// | `12-bar-spatial` | 200 | 0.005 | `single` |
/// | `21-bar-spatial` | 250 | 0.005 | `single` |
/// | `39-bar-spatial` | 500 | 0.004 | `single` |
pub fn bar_property_truss_study(name: BarPropertyTrussStudyName) -> BarPropertyTrussStudy {
    let layout = library_layout(name.topology());
    let mut positions = layout.start_positions.clone();
    if name == BarPropertyTrussStudyName::FourBarPlanar {
        // The study fixes node 1 at (1, 0), not at the library start (1, 0.5).
        positions[[1, 0]] = 1.0;
        positions[[1, 1]] = 0.0;
    }
    let (maximum_iterations_per_phase, growth_rate, trimming_passes) = match name {
        BarPropertyTrussStudyName::TwoBarPlanar => (150, 0.01, "single"),
        BarPropertyTrussStudyName::FourBarPlanar => (150, 0.07, "single"),
        BarPropertyTrussStudyName::SixBarPlanar => (200, 0.07, "single"),
        BarPropertyTrussStudyName::EighteenBarPlanar => (200, 0.01, "single"),
        BarPropertyTrussStudyName::ThirtyEightBarPlanar => (500, 0.007, "reduced"),
        BarPropertyTrussStudyName::TwelveBarSpatial => (200, 0.005, "single"),
        BarPropertyTrussStudyName::TwentyOneBarSpatial => (250, 0.005, "single"),
        BarPropertyTrussStudyName::ThirtyNineBarSpatial => (500, 0.004, "single"),
    };
    BarPropertyTrussStudy {
        name,
        definition: definition(&layout, &positions, layout.load, false),
        maximum_iterations_per_phase,
        growth_rate,
        trimming_passes,
    }
}

/// Name of a movable-node topology of [`movable_node_truss_study`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum MovableNodeTrussStudyName {
    /// `2-coordinate-planar`: library `2-coordinate-planar`, 1000 N.
    #[serde(rename = "2-coordinate-planar")]
    TwoCoordinatePlanar,
    /// `4-coordinate-planar`: library `6-bar-planar`, 1000 N.
    #[serde(rename = "4-coordinate-planar")]
    FourCoordinatePlanar,
    /// `16-coordinate-planar`: library `18-bar-planar`, 1000 N.
    #[serde(rename = "16-coordinate-planar")]
    SixteenCoordinatePlanar,
    /// `36-coordinate-planar`: library `38-bar-planar`, 1000 N.
    #[serde(rename = "36-coordinate-planar")]
    ThirtySixCoordinatePlanar,
    /// `9-coordinate-spatial`: library `12-bar-spatial`, 1000 N.
    #[serde(rename = "9-coordinate-spatial")]
    NineCoordinateSpatial,
    /// `18-coordinate-spatial`: library `21-bar-spatial`, 1000 N.
    #[serde(rename = "18-coordinate-spatial")]
    EighteenCoordinateSpatial,
    /// `36-coordinate-spatial`: library `39-bar-spatial` with every coordinate divided by 5, 50 N.
    #[serde(rename = "36-coordinate-spatial")]
    ThirtySixCoordinateSpatial,
}

impl MovableNodeTrussStudyName {
    /// Every study name, in catalogue order.
    pub const ALL: [Self; 7] = [
        Self::TwoCoordinatePlanar,
        Self::FourCoordinatePlanar,
        Self::SixteenCoordinatePlanar,
        Self::ThirtySixCoordinatePlanar,
        Self::NineCoordinateSpatial,
        Self::EighteenCoordinateSpatial,
        Self::ThirtySixCoordinateSpatial,
    ];

    /// Return the stable name, for example `4-coordinate-planar`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::TwoCoordinatePlanar => "2-coordinate-planar",
            Self::FourCoordinatePlanar => "4-coordinate-planar",
            Self::SixteenCoordinatePlanar => "16-coordinate-planar",
            Self::ThirtySixCoordinatePlanar => "36-coordinate-planar",
            Self::NineCoordinateSpatial => "9-coordinate-spatial",
            Self::EighteenCoordinateSpatial => "18-coordinate-spatial",
            Self::ThirtySixCoordinateSpatial => "36-coordinate-spatial",
        }
    }

    /// Read a stable name (see `name`). The name matches under the choice-name rule of `designopt_core::choice_names`. Return an input error that lists the valid names for any other text.
    pub fn from_name(name: &str) -> TrussAnalysisResult<Self> {
        Self::ALL
            .into_iter()
            .find(|study| designopt_core::choice_names::choice_name_matches(name, study.name()))
            .ok_or_else(|| {
                TrussError::InvalidInput(format!(
                    "unknown movable-node truss study {name:?}; use one of {}",
                    name_list(Self::ALL.map(Self::name))
                ))
            })
    }
}
designopt_core::assert_choice_names!(MovableNodeTrussStudyName, name);

/// Units of the values of a truss study.
///
/// The values are display texts for tables and figure labels. The truss models do not convert
/// units; every value of a study must already use these units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TrussUnits {
    /// Unit of node coordinates and bar lengths.
    pub length: &'static str,
    /// Unit of loads.
    pub force: &'static str,
    /// Unit of mass.
    pub mass: &'static str,
    /// Unit of stress and Young's modulus.
    pub stress: &'static str,
    /// Unit of density.
    pub density: &'static str,
    /// Unit of cross-section area.
    pub area: &'static str,
    /// Unit of the second moment of area.
    pub inertia: &'static str,
}

/// One movable-node topology with its bar properties, units, design spaces, and study settings.
///
/// [`movable_node_truss_study`] returns this record. The movable coordinates are the design
/// variables. Three studies use the record: a displacement study, a mass study, and a combined
/// displacement-and-mass study. The combined study uses the displacement design space and the
/// displacement growth rate. The coordinates of the catalogue entries are the library values read
/// as millimetres, so the bars are about 1 mm long. The values are a teaching reference, not a
/// realistic product.
#[derive(Debug, Clone)]
pub struct MovableNodeTrussStudy {
    /// Study name.
    pub name: MovableNodeTrussStudyName,
    /// Base geometry in `units.length` with NaN at the movable coordinates, zero prescribed
    /// displacements at the supported coordinates, loads in `units.force`, and zero-based connectivity.
    pub definition: TrussApplicationDefinition,
    /// Positive finite cross-section area of every bar, in `units.area`.
    pub cross_section_area: f64,
    /// Positive finite Young's modulus of every bar, in `units.stress`.
    pub young_modulus: f64,
    /// Positive finite density of every bar, in `units.density`.
    pub density: f64,
    /// Units of the study values.
    pub units: TrussUnits,
    /// Finite start of the movable coordinates, node-major.
    pub initial_design: Array1<f64>,
    /// Design space of the displacement study and of the combined study, in the order of `initial_design`.
    pub displacement_design_space: DesignBox,
    /// Design space of the mass study, in the order of `initial_design`.
    pub mass_design_space: DesignBox,
    /// Positive number of samples of each SSO iteration.
    pub number_samples: usize,
    /// Positive iteration limit of each SSO phase of the displacement study.
    pub displacement_maximum_iterations_per_phase: usize,
    /// Positive iteration limit of each SSO phase of the mass study.
    pub mass_maximum_iterations_per_phase: usize,
    /// Positive iteration limit of each SSO phase of the combined displacement-and-mass study.
    pub displacement_and_mass_maximum_iterations_per_phase: usize,
    /// Positive finite initial growth rate of the candidate solution spaces of the displacement
    /// study, also used by the combined study.
    pub displacement_growth_rate: f64,
    /// Positive finite initial growth rate of the candidate solution spaces of the mass study.
    pub mass_growth_rate: f64,
    /// SSO trimming-pass name (`reduced` for every entry); convert with `designopt_sso::TrimmingPasses::from_name`.
    pub trimming_passes: &'static str,
    /// Nonnegative number of sampled trusses that the study draws for illustration.
    pub random_truss_count: usize,
    /// Finite viewpoint for spatial figures, or `None` (see the module documentation).
    pub camera_position: Option<[f64; 3]>,
    /// Positive finite factor for a requested figure size.
    pub figure_size_multiplier: f64,
}

/// Return a new record of one movable-node topology of the movable-node teaching studies.
///
/// Input: a study name. Output: the positions, supports, connectivity, start, and displacement
/// design space of a library topology, read as millimetres, with a study load and settings:
///
/// | Name | Library geometry | Load | Iterations (displacement, mass, both) | Growth (displacement, mass) | Random trusses |
/// | --- | --- | --- | --- | --- | --- |
/// | `2-coordinate-planar` | `2-coordinate-planar` | 1000 N | 30, 20, 30 | 0.07, 0.07 | 1 |
/// | `4-coordinate-planar` | `6-bar-planar` | 1000 N | 35, 35, 35 | 0.06, 0.06 | 3 |
/// | `16-coordinate-planar` | `18-bar-planar` | 1000 N | 250, 250, 250 | 0.01, 0.01 | 3 |
/// | `36-coordinate-planar` | `38-bar-planar` | 1000 N | 300, 300, 300 | 0.007, 0.007 | 1 |
/// | `9-coordinate-spatial` | `12-bar-spatial` | 1000 N | 100, 100, 100 | 0.04, 0.04 | 0 |
/// | `18-coordinate-spatial` | `21-bar-spatial` | 1000 N | 300, 250, 300 | 0.005, 0.005 | 0 |
/// | `36-coordinate-spatial` | `39-bar-spatial` divided by 5 | 50 N | 300, 300, 300 | 0.004, 0.007 | 0 |
///
/// Every entry has bars of area 10 mm^2, Young's modulus 210e3 MPa, and density 7850e-9 kg/mm^3,
/// 100 samples per iteration, `reduced` trimming passes, and the camera and size of its library
/// geometry. The mass design space has the same bounds for each movable node: the first coordinate
/// in [0, 2] for `2-coordinate-planar`, `4-coordinate-planar`, and `9-coordinate-spatial`, in
/// [0, 10] for the two larger planar entries, and in [0, 5] for the two larger spatial entries;
/// every other coordinate in [-0.5, 1.5].
///
/// `36-coordinate-spatial` divides every coordinate of `39-bar-spatial` by 5, so the fixed nodes are
/// (0, 0, 0), (0, 0.1, 0.2), and (0, 0.2, 0), and the tip is (1, 0.1, 0.1). Its displacement design
/// space is the scaled start plus and minus (0.9, 0.5, 0.5) per node. Every other displacement
/// design space equals the library design space.
///
/// Evaluate the study model with the movable-node evaluator:
///
/// ```
/// use designopt_truss::{
///     MovableNodeProperties, MovableNodeTrussStudyName, evaluate_movable_node_truss,
///     movable_node_truss_study,
/// };
/// use ndarray::Axis;
///
/// let study = movable_node_truss_study(MovableNodeTrussStudyName::FourCoordinatePlanar);
/// let mut properties = MovableNodeProperties::new(study.cross_section_area, study.young_modulus);
/// properties.density = Some(study.density.into());
/// let designs = study.initial_design.clone().insert_axis(Axis(0));
/// let result = evaluate_movable_node_truss(designs.view(), &study.definition, &properties)?;
/// assert_eq!(result.performance_names[1], "mass");
/// assert_eq!(result.physical_feasibility[[0, 0]], f64::NEG_INFINITY); // Rigid at its start.
/// # Ok::<(), designopt_truss::TrussError>(())
/// ```
pub fn movable_node_truss_study(name: MovableNodeTrussStudyName) -> MovableNodeTrussStudy {
    let settings = movable_node_study_settings(name);
    let layout = library_layout(settings.geometry);
    let start_positions = layout
        .start_positions
        .mapv(|value| value / settings.length_divisor);
    let initial_design = movable_start(&start_positions, &layout.movable_nodes);
    let (displacement_lower, displacement_upper) = match settings.displacement_offset {
        None => (layout.lower.clone(), layout.upper.clone()),
        Some(offset) => offset_bounds(&start_positions, &layout.movable_nodes, &offset),
    };
    let movable_nodes = layout.movable_nodes.len();
    let mass_lower = settings.mass_lower.repeat(movable_nodes);
    let mass_upper = settings.mass_upper.repeat(movable_nodes);
    let [
        displacement_maximum_iterations_per_phase,
        mass_maximum_iterations_per_phase,
        displacement_and_mass_maximum_iterations_per_phase,
    ] = settings.iterations;
    let [displacement_growth_rate, mass_growth_rate] = settings.growth_rates;
    MovableNodeTrussStudy {
        name,
        definition: definition(&layout, &start_positions, settings.load, true),
        cross_section_area: 10.0,
        young_modulus: 210e3,
        density: 7850e-9,
        units: MILLIMETRE_UNITS,
        initial_design,
        displacement_design_space: design_box(displacement_lower, displacement_upper),
        mass_design_space: design_box(mass_lower, mass_upper),
        number_samples: 100,
        displacement_maximum_iterations_per_phase,
        mass_maximum_iterations_per_phase,
        displacement_and_mass_maximum_iterations_per_phase,
        displacement_growth_rate,
        mass_growth_rate,
        trimming_passes: "reduced",
        random_truss_count: settings.random_truss_count,
        camera_position: layout.camera_position,
        figure_size_multiplier: layout.figure_size_multiplier,
    }
}

/// Units of every movable-node study.
const MILLIMETRE_UNITS: TrussUnits = TrussUnits {
    length: "mm",
    force: "N",
    mass: "kg",
    stress: "MPa",
    density: "kg/mm^3",
    area: "mm^2",
    inertia: "mm^4",
};

/// Settings of one movable-node study that differ between the entries.
struct MovableNodeStudySettings {
    /// Library topology that gives the positions, supports, connectivity, start, and the
    /// displacement design space.
    geometry: TrussTopologyName,
    /// Magnitude of the downward load at the loaded node of the library topology, in newtons.
    load: f64,
    /// Iteration limits per SSO phase of the displacement, mass, and combined studies.
    iterations: [usize; 3],
    /// Initial growth rates of the displacement and mass studies.
    growth_rates: [f64; 2],
    /// Number of sampled trusses to draw.
    random_truss_count: usize,
    /// Lower bounds of the mass design space for each movable node, one value per coordinate.
    mass_lower: &'static [f64],
    /// Upper bounds of the mass design space for each movable node, one value per coordinate.
    mass_upper: &'static [f64],
    /// Divisor of every library coordinate; 1 keeps the library geometry.
    length_divisor: f64,
    /// Offsets of the displacement design space around the scaled start, per node coordinate.
    /// `None` uses the library design space.
    displacement_offset: Option<[f64; 3]>,
}

/// Return the settings of one movable-node study.
fn movable_node_study_settings(name: MovableNodeTrussStudyName) -> MovableNodeStudySettings {
    /// Mass bounds of the small planar entries.
    const PLANAR_LOWER: &[f64] = &[0.0, -0.5];
    /// Mass bounds of the small spatial entries.
    const SPATIAL_LOWER: &[f64] = &[0.0, -0.5, -0.5];
    let study = |geometry, iterations, growth_rates, random_truss_count, mass_lower, mass_upper| {
        MovableNodeStudySettings {
            geometry,
            load: 1000.0,
            iterations,
            growth_rates,
            random_truss_count,
            mass_lower,
            mass_upper,
            length_divisor: 1.0,
            displacement_offset: None,
        }
    };
    match name {
        MovableNodeTrussStudyName::TwoCoordinatePlanar => study(
            TrussTopologyName::TwoCoordinatePlanar,
            [30, 20, 30],
            [0.07, 0.07],
            1,
            PLANAR_LOWER,
            &[2.0, 1.5],
        ),
        MovableNodeTrussStudyName::FourCoordinatePlanar => study(
            TrussTopologyName::SixBarPlanar,
            [35, 35, 35],
            [0.06, 0.06],
            3,
            PLANAR_LOWER,
            &[2.0, 1.5],
        ),
        MovableNodeTrussStudyName::SixteenCoordinatePlanar => study(
            TrussTopologyName::EighteenBarPlanar,
            [250, 250, 250],
            [0.01, 0.01],
            3,
            PLANAR_LOWER,
            &[10.0, 1.5],
        ),
        MovableNodeTrussStudyName::ThirtySixCoordinatePlanar => study(
            TrussTopologyName::ThirtyEightBarPlanar,
            [300, 300, 300],
            [0.007, 0.007],
            1,
            PLANAR_LOWER,
            &[10.0, 1.5],
        ),
        MovableNodeTrussStudyName::NineCoordinateSpatial => study(
            TrussTopologyName::TwelveBarSpatial,
            [100, 100, 100],
            [0.04, 0.04],
            0,
            SPATIAL_LOWER,
            &[2.0, 1.5, 1.5],
        ),
        MovableNodeTrussStudyName::EighteenCoordinateSpatial => study(
            TrussTopologyName::TwentyOneBarSpatial,
            [300, 250, 300],
            [0.005, 0.005],
            0,
            SPATIAL_LOWER,
            &[5.0, 1.5, 1.5],
        ),
        MovableNodeTrussStudyName::ThirtySixCoordinateSpatial => MovableNodeStudySettings {
            load: 50.0,
            length_divisor: 5.0,
            displacement_offset: Some([0.9, 0.5, 0.5]),
            ..study(
                TrussTopologyName::ThirtyNineBarSpatial,
                [300, 300, 300],
                [0.004, 0.007],
                0,
                SPATIAL_LOWER,
                &[5.0, 1.5, 1.5],
            )
        },
    }
}

// Library data. The three catalogues share it: each connectivity list exists once.

/// Bars of `2-bar-planar`.
const TWO_BAR_CONNECTIVITY: &[[usize; 2]] = &[[0, 2], [1, 2]];

/// Bars of `4-bar-planar`.
const FOUR_BAR_CONNECTIVITY: &[[usize; 2]] = &[[0, 1], [1, 2], [2, 3], [1, 3]];

/// Bars of `2-coordinate-planar` and `6-bar-planar`: two triangles that share bar (1, 3).
const SIX_BAR_CONNECTIVITY: &[[usize; 2]] = &[[0, 1], [1, 2], [2, 3], [3, 4], [1, 4], [1, 3]];

/// Bars of `18-bar-planar` in catalogue order: the support panel, three panels, the tip.
#[rustfmt::skip]
const EIGHTEEN_BAR_CONNECTIVITY: &[[usize; 2]] = &[
    [10, 0], [10, 1], [9, 1], [0, 1],
    [0, 3], [0, 2], [1, 3], [2, 3],
    [2, 5], [2, 4], [3, 5], [4, 5],
    [4, 7], [4, 6], [5, 7], [6, 7],
    [6, 8], [7, 8],
];

/// Bars of `38-bar-planar` in catalogue order: support and tip bars first, then the panels.
#[rustfmt::skip]
const THIRTY_EIGHT_BAR_CONNECTIVITY: &[[usize; 2]] = &[
    [20, 0], [20, 1], [19, 1], [16, 18], [17, 18],
    [0, 1], [0, 3], [0, 2], [1, 3],
    [2, 3], [2, 5], [2, 4], [3, 5],
    [4, 5], [4, 7], [4, 6], [5, 7],
    [6, 7], [6, 9], [6, 8], [7, 9],
    [8, 9], [8, 11], [8, 10], [9, 11],
    [10, 11], [10, 13], [10, 12], [11, 13],
    [12, 13], [12, 15], [12, 14], [13, 15],
    [14, 15], [14, 17], [14, 16], [15, 17],
    [16, 17],
];

/// Source data of one library topology, shared by the three catalogues.
struct LibraryLayout {
    /// Finite node coordinates in metres, with every movable node at its start.
    start_positions: Array2<f64>,
    /// Increasing indices of the nodes whose coordinates a design chooses.
    movable_nodes: Vec<usize>,
    /// Indices of the supported nodes. Every coordinate of such a node is fixed at zero.
    fixed_nodes: Vec<usize>,
    /// Index of the node that carries the load.
    loaded_node: usize,
    /// Magnitude of the library load in newtons. It acts downward, along the last coordinate.
    load: f64,
    /// Zero-based start and end node of each bar.
    connectivity: Vec<[usize; 2]>,
    /// Lower bounds of the movable coordinates, node-major. Empty when no coordinate moves.
    lower: Vec<f64>,
    /// Upper bounds of the movable coordinates, node-major. Empty when no coordinate moves.
    upper: Vec<f64>,
    /// Factor for a requested figure size.
    figure_size_multiplier: f64,
    /// Viewpoint for spatial figures, or `None`.
    camera_position: Option<[f64; 3]>,
}

/// Build the source data of one library topology.
///
/// The small planar entries list their nodes directly. The chain entries come from
/// `planar_chain_layout` and `spatial_chain_layout`. Every library entry carries the 60 kN load,
/// except the crane jib with 12 kN.
fn library_layout(name: TrussTopologyName) -> LibraryLayout {
    // A small planar entry: positions, movable nodes, fixed nodes, bars, and literal bounds.
    let planar = |positions: Array2<f64>,
                  movable_nodes: Vec<usize>,
                  fixed_nodes: Vec<usize>,
                  connectivity: &[[usize; 2]],
                  lower: Vec<f64>,
                  upper: Vec<f64>| LibraryLayout {
        start_positions: positions,
        movable_nodes,
        fixed_nodes,
        loaded_node: 2,
        load: 60_000.0,
        connectivity: connectivity.to_vec(),
        lower,
        upper,
        figure_size_multiplier: 1.0,
        camera_position: None,
    };
    let two_panel_positions =
        || ndarray::array![[0.0, 0.0], [1.0, 0.0], [2.0, 0.5], [1.0, 1.0], [0.0, 1.0]];
    match name {
        TrussTopologyName::TwoBarPlanar => planar(
            ndarray::array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]],
            vec![],
            vec![0, 1],
            TWO_BAR_CONNECTIVITY,
            vec![],
            vec![],
        ),
        TrussTopologyName::FourBarPlanar => planar(
            ndarray::array![[0.0, 0.0], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]],
            vec![1],
            vec![0, 3],
            FOUR_BAR_CONNECTIVITY,
            vec![0.9, 0.5],
            vec![2.0, 1.5],
        ),
        TrussTopologyName::TwoCoordinatePlanar => planar(
            two_panel_positions(),
            vec![3],
            vec![0, 4],
            SIX_BAR_CONNECTIVITY,
            vec![0.9, 0.5],
            vec![2.0, 1.5],
        ),
        TrussTopologyName::SixBarPlanar => planar(
            two_panel_positions(),
            vec![1, 3],
            vec![0, 4],
            SIX_BAR_CONNECTIVITY,
            vec![0.1, -0.5, 0.9, 0.5],
            vec![1.5, 0.5, 2.0, 1.5],
        ),
        TrussTopologyName::EighteenBarPlanar => planar_chain_layout(4, EIGHTEEN_BAR_CONNECTIVITY),
        TrussTopologyName::ThirtyEightBarPlanar => {
            planar_chain_layout(9, THIRTY_EIGHT_BAR_CONNECTIVITY)
        }
        // This entry has literal bounds instead of offsets around its start.
        TrussTopologyName::TwelveBarSpatial => LibraryLayout {
            lower: vec![0.1, -0.5, -1.0, 0.1, 0.0, 0.5, 0.1, 0.0, -1.0],
            upper: vec![2.0, 0.5, 0.5, 2.0, 1.0, 1.5, 2.0, 2.0, 1.0],
            camera_position: Some([4.7185, -11.2817, 7.6322]),
            ..spatial_chain_layout(1, 60_000.0, 2.0)
        },
        TrussTopologyName::TwentyOneBarSpatial => spatial_chain_layout(2, 60_000.0, 3.0),
        TrussTopologyName::ThirtyNineBarSpatial => LibraryLayout {
            camera_position: Some([7.3696, -14.9327, 9.8425]),
            ..spatial_chain_layout(4, 60_000.0, 4.0)
        },
        TrussTopologyName::CraneJib => spatial_chain_layout(49, 12_000.0, 1.0),
    }
}

/// Build a planar chain: square panels from two supports to a loaded tip.
///
/// Inputs: the number of movable node pairs and the bars in catalogue order. Pair `k` (from 1) has
/// its top node at (k, 1) and its bottom node at (k, 0), with the indices `2(k-1)` and `2(k-1)+1`.
/// Output: movable nodes `0` to `2*sections-1`; the tip `2*sections` at (sections+1, 0.5) carries
/// 60 kN; the supports `2*sections+1` and `2*sections+2` are at (0, 0) and (0, 1). The design space
/// is the start plus and minus 0.9 in every coordinate.
fn planar_chain_layout(sections: usize, connectivity: &[[usize; 2]]) -> LibraryLayout {
    let mut nodes = Vec::with_capacity(2 * sections + 3);
    for section in 1..=sections {
        let x = section as f64;
        nodes.push([x, 1.0]);
        nodes.push([x, 0.0]);
    }
    nodes.extend([[sections as f64 + 1.0, 0.5], [0.0, 0.0], [0.0, 1.0]]);
    let start_positions = Array2::from(nodes);
    let movable_nodes: Vec<usize> = (0..2 * sections).collect();
    let (lower, upper) = offset_bounds(&start_positions, &movable_nodes, &[0.9, 0.9]);
    LibraryLayout {
        start_positions,
        movable_nodes,
        fixed_nodes: vec![2 * sections + 1, 2 * sections + 2],
        loaded_node: 2 * sections,
        load: 60_000.0,
        connectivity: connectivity.to_vec(),
        lower,
        upper,
        figure_size_multiplier: 1.0,
        camera_position: None,
    }
}

/// Build a spatial chain: triangular sections from three supports to a loaded tip.
///
/// Inputs: the number of movable sections, the magnitude of the downward tip load in newtons, and
/// the figure size multiplier. Section `k` (from 1) has the nodes `3k`, `3k+1`, and `3k+2` at
/// (k, 0, 0), (k, 0.5, 1), and (k, 1, 0). Output: the supports 0, 1, and 2 at (0, 0, 0),
/// (0, 0.5, 1), and (0, 1, 0) (section 0); the free tip `3*sections+3` at (sections+1, 0.5, 0.5);
/// the bars of `spatial_chain_connectivity`; the design space start plus and minus (0.9, 0.5, 0.5)
/// per node; and no camera position.
fn spatial_chain_layout(sections: usize, load: f64, figure_size_multiplier: f64) -> LibraryLayout {
    let mut nodes = Vec::with_capacity(3 * sections + 4);
    for section in 0..=sections {
        let x = section as f64;
        nodes.extend([[x, 0.0, 0.0], [x, 0.5, 1.0], [x, 1.0, 0.0]]);
    }
    nodes.push([sections as f64 + 1.0, 0.5, 0.5]);
    let start_positions = Array2::from(nodes);
    let movable_nodes: Vec<usize> = (3..3 * sections + 3).collect();
    let (lower, upper) = offset_bounds(&start_positions, &movable_nodes, &[0.9, 0.5, 0.5]);
    LibraryLayout {
        start_positions,
        movable_nodes,
        fixed_nodes: vec![0, 1, 2],
        loaded_node: 3 * sections + 3,
        load,
        connectivity: spatial_chain_connectivity(sections),
        lower,
        upper,
        figure_size_multiplier,
        camera_position: None,
    }
}

/// Return the bars of a spatial chain of triangular sections; the supports form section 0.
///
/// Output: `9*sections+3` bars. For each section `k` from 1, with `p = 3(k-1)` and `c = 3k`, the
/// bars are the chords `(p, c)`, `(p+1, c+1)`, `(p+2, c+2)`; the diagonals `(p, c+1)`, `(p+2, c)`,
/// `(p+2, c+1)`; and the section ring `(c, c+1)`, `(c+1, c+2)`, `(c, c+2)`. Three bars then join the
/// last section to the tip.
///
/// The chords run along the chain, the diagonals brace each bay between two sections, and the ring
/// keeps each triangular section in shape. `12-bar-spatial`, `21-bar-spatial`, `39-bar-spatial`, and
/// the crane jib are this chain with 1, 2, 4, and 49 sections.
fn spatial_chain_connectivity(sections: usize) -> Vec<[usize; 2]> {
    let mut bars = Vec::with_capacity(9 * sections + 3);
    for section in 1..=sections {
        let (previous, current) = (3 * (section - 1), 3 * section);
        bars.extend([
            [previous, current],
            [previous + 1, current + 1],
            [previous + 2, current + 2],
            [previous, current + 1],
            [previous + 2, current],
            [previous + 2, current + 1],
            [current, current + 1],
            [current + 1, current + 2],
            [current, current + 2],
        ]);
    }
    let (last, tip) = (3 * sections, 3 * sections + 3);
    bars.extend([[last, tip], [last + 1, tip], [last + 2, tip]]);
    bars
}

/// Return node-major bounds at a fixed offset around the start of each movable node.
///
/// Inputs: node coordinates, the movable node indices, and one nonnegative offset per coordinate.
/// Output: `start - offset` and `start + offset`, node by node. The values keep their double
/// rounding, so `1 - 0.9` gives `0.09999999999999998`.
fn offset_bounds(
    positions: &Array2<f64>,
    movable_nodes: &[usize],
    offset: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut lower = Vec::with_capacity(movable_nodes.len() * offset.len());
    let mut upper = Vec::with_capacity(movable_nodes.len() * offset.len());
    for &node in movable_nodes {
        for (axis, offset) in offset.iter().enumerate() {
            lower.push(positions[[node, axis]] - offset);
            upper.push(positions[[node, axis]] + offset);
        }
    }
    (lower, upper)
}

/// Return the coordinates of the movable nodes, node-major: the start of the movable coordinates.
fn movable_start(positions: &Array2<f64>, movable_nodes: &[usize]) -> Array1<f64> {
    movable_nodes
        .iter()
        .flat_map(|&node| positions.row(node).to_vec())
        .collect()
}

/// Build a design box from catalogue bounds, which are nonempty, finite, and ordered.
fn design_box(lower: Vec<f64>, upper: Vec<f64>) -> DesignBox {
    DesignBox::new(Array1::from(lower), Array1::from(upper)).expect("catalogue bounds are valid")
}

/// Build the application definition of a layout with given positions and load.
///
/// Inputs: the layout (movable, supported, and loaded nodes, and connectivity), finite node
/// coordinates with every movable node at its start, the magnitude of the downward load, and
/// whether the movable nodes become NaN placeholders (`false` keeps their start coordinates, which
/// gives a fixed-node definition). Output: the definition with zero prescribed displacements at every
/// coordinate of the supported nodes and the force `-load` along the last coordinate of the loaded node.
fn definition(
    layout: &LibraryLayout,
    start_positions: &Array2<f64>,
    load: f64,
    movable: bool,
) -> TrussApplicationDefinition {
    let mut positions = start_positions.clone();
    if movable {
        for &node in &layout.movable_nodes {
            positions.row_mut(node).fill(f64::NAN);
        }
    }
    let mut supports = Array2::from_elem(positions.dim(), false);
    for &node in &layout.fixed_nodes {
        supports.row_mut(node).fill(true);
    }
    let mut forces = Array2::zeros(positions.dim());
    forces[[layout.loaded_node, positions.ncols() - 1]] = -load;
    let connectivity = Array2::from(layout.connectivity.clone());
    TrussApplicationDefinition::new(
        positions,
        prescribed_displacements_from_mask(supports.view()),
        forces,
        connectivity,
    )
    .expect("catalogue data is valid")
}

/// Join names with a comma and a space, for the unknown-name messages.
fn name_list<const N: usize>(names: [&'static str; N]) -> String {
    names.join(", ")
}
