//! Isaac Lab-aligned procedural terrain generator (`TerrainCfg`, `TerrainGeneratorCfg`,
//! `SubTerrainCfg`).
//!
//! Generates either multi-tile curriculum heightfields (`Flat`, `RandomUniform`, `Wave`,
//! `PyramidSloped`, `DiscreteObstacles`) or exact 90° box-based perceptive terrains
//! (`MeshPyramidStairs`, `MeshInvertedPyramidStairs`, `MeshVariableStairs`,
//! `MeshRandomGrid`, `MeshDiscreteBoxes`, `Flat`) that plug into
//! physics engines, differentiable `TerrainSampler`, and BVH ray casting.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};

const DEFAULT_BASE_THICKNESS: f64 = 0.25;

fn default_platform_width() -> f32 {
    1.0
}

fn default_pit_depth() -> f32 {
    1.0
}

fn default_holes_depth() -> f32 {
    -2.0
}

fn default_difficulty_range() -> [f32; 2] {
    [0.0, 1.0]
}

/// Exact 90° concentric box pyramid stairs rising to a central landing
/// (`MeshPyramidStairsTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshPyramidStairsTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    pub step_height_range: [f32; 2],
    pub step_width: f32,
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    #[serde(default)]
    pub holes: bool,
}

/// Exact 90° concentric box inverted pyramid stairs descending to a central pit
/// (`MeshInvertedPyramidStairsTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshInvertedPyramidStairsTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    pub step_height_range: [f32; 2],
    pub step_width: f32,
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    #[serde(default)]
    pub holes: bool,
}

/// Exact 90° concentric box stairs with per-step randomized tread width and riser height jitter.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshVariableStairsTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    pub step_height_range: [f32; 2],
    /// Per-step tread width range `[min_width, max_width]` (meters), sampled independently per ring.
    pub step_width_range: [f32; 2],
    /// Multiplicative per-step riser height jitter fraction in `[0.0, 0.5]`.
    #[serde(default)]
    pub height_jitter: f32,
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    /// When `true`, descends into a central pit (climb up out of spawn); when `false`, rises to a summit.
    #[serde(default)]
    pub inverted: bool,
}

/// Isaac Lab-aligned watertight grid of randomly elevated/recessed square box columns
/// (`MeshRandomGridTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshRandomGridTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    /// Target edge length of each square grid cell in meters.
    pub grid_width: f32,
    /// `[min_amp, max_amp]` height amplitude range (meters) scaled by difficulty; cells sample `[-amp, +amp]`.
    pub grid_height_range: [f32; 2],
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    /// Optional height quantization step in meters (`0.0` = continuous).
    #[serde(default)]
    pub height_step: f32,
}

/// Non-overlapping raised 90° rectangular curbs, pallets, and step-over platforms on a flat floor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshDiscreteBoxesTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    /// `[min_height, max_height]` max obstacle height range (meters) scaled by difficulty.
    pub box_height_range: [f32; 2],
    /// `[min_size, max_size]` horizontal footprint edge length range (meters).
    pub box_size_range: [f32; 2],
    /// Target number of raised boxes placed per tile outside the central spawn platform.
    pub num_boxes: usize,
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
}

/// Isaac Lab-aligned central spawn platform surrounded by a 90° recessed gap ring
/// (`MeshGapTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshGapTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    /// `[min_gap, max_gap]` gap width range (meters) scaled by difficulty.
    pub gap_width_range: [f32; 2],
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    /// Depth of the recessed gap floor below `z = 0` in meters (must be > 0).
    #[serde(default = "default_pit_depth")]
    pub pit_depth: f32,
}

/// Isaac Lab-aligned grid of 90° stepping stones over a recessed pit floor
/// (`MeshSteppingStonesTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshSteppingStonesTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    /// `[min_width, max_width]` stone edge width range (meters); narrows as difficulty increases.
    pub stone_width_range: [f32; 2],
    /// `[min_dist, max_dist]` inter-stone gap distance range (meters); widens with difficulty.
    pub stone_distance_range: [f32; 2],
    /// Maximum vertical stone elevation variation amplitude (`[-h, +h]`, scaled by difficulty).
    pub stone_height_max: f32,
    /// Recessed floor depth below `z = 0` (magnitude used as downward depth).
    #[serde(default = "default_holes_depth")]
    pub holes_depth: f32,
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
}

/// Isaac Lab-aligned concentric 90° raised rails surrounding a central platform
/// (`MeshRailsTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshRailsTerrainCfg {
    /// `[min_thickness, max_thickness]` horizontal rail thickness range (meters).
    pub rail_thickness_range: [f32; 2],
    /// `[min_height, max_height]` vertical rail height range (meters) scaled by difficulty.
    pub rail_height_range: [f32; 2],
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
}

/// Isaac Lab-aligned recessed 90° central pit (single or two-tier) surrounded by ground
/// (`MeshPitTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshPitTerrainCfg {
    /// `[min_depth, max_depth]` pit depth range (meters) scaled by difficulty.
    pub pit_depth_range: [f32; 2],
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    /// When `true`, adds an intermediate half-depth terrace ring around the central pit.
    #[serde(default)]
    pub double_pit: bool,
}

/// Isaac Lab-aligned raised 90° central box (single or two-tier) on flat ground
/// (`MeshBoxTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshBoxTerrainCfg {
    /// `[min_height, max_height]` box height range (meters) scaled by difficulty.
    pub box_height_range: [f32; 2],
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    /// When `true`, adds a wider half-height base tier beneath the central box.
    #[serde(default)]
    pub double_box: bool,
}

/// Individual procedural sub-terrain blueprint (mirrors Isaac Lab `Hf*` / `Mesh*` terrain configs).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SubTerrainCfg {
    /// Level flat tile (`z = 0`).
    Flat,
    /// Smoothly interpolated uniform height noise (`HfRandomUniformTerrainCfg`).
    RandomUniform {
        min_height: f32,
        max_height: f32,
        step: f32,
        downsampled_scale: f32,
        #[serde(default)]
        platform_width: f32,
        #[serde(default)]
        border_width: f32,
    },
    /// Smooth dual-axis sinusoidal waves (`HfWaveTerrainCfg`).
    Wave {
        amplitude: f32,
        num_waves: f32,
        #[serde(default)]
        platform_width: f32,
        #[serde(default)]
        border_width: f32,
    },
    /// Four-sided pyramid ramp with a flat central spawn platform (`HfPyramidSlopedTerrainCfg`).
    PyramidSloped {
        slope_range: [f32; 2],
        #[serde(default)]
        platform_width: f32,
        inverted: bool,
        #[serde(default)]
        border_width: f32,
    },
    /// Discrete raised/recessed rectangular boxes around a flat spawn platform
    /// (`HfDiscreteObstaclesTerrainCfg`).
    DiscreteObstacles {
        max_height: f32,
        obstacle_size: [f32; 2],
        num_obstacles: usize,
        #[serde(default)]
        platform_width: f32,
        #[serde(default)]
        border_width: f32,
    },
    /// Exact 90° concentric box pyramid stairs (`MeshPyramidStairsTerrainCfg`).
    MeshPyramidStairs(MeshPyramidStairsTerrainCfg),
    /// Exact 90° concentric box inverted pyramid stairs (`MeshInvertedPyramidStairsTerrainCfg`).
    MeshInvertedPyramidStairs(MeshInvertedPyramidStairsTerrainCfg),
    /// Exact 90° concentric stairs with per-step randomized tread width and riser height jitter.
    MeshVariableStairs(MeshVariableStairsTerrainCfg),
    /// Watertight grid of randomly elevated/recessed square box columns (`MeshRandomGridTerrainCfg`).
    MeshRandomGrid(MeshRandomGridTerrainCfg),
    /// Non-overlapping raised 90° rectangular curbs, pallets, and platforms on flat ground.
    MeshDiscreteBoxes(MeshDiscreteBoxesTerrainCfg),
    /// Exact 90° central spawn platform surrounded by a recessed gap ring (`MeshGapTerrainCfg`).
    MeshGap(MeshGapTerrainCfg),
    /// Exact 90° stepping stones over a recessed pit (`MeshSteppingStonesTerrainCfg`).
    MeshSteppingStones(MeshSteppingStonesTerrainCfg),
    /// Exact 90° concentric raised rails surrounding a central platform (`MeshRailsTerrainCfg`).
    MeshRails(MeshRailsTerrainCfg),
    /// Exact 90° recessed central pit (`MeshPitTerrainCfg`).
    MeshPit(MeshPitTerrainCfg),
    /// Exact 90° raised central box (`MeshBoxTerrainCfg`).
    MeshBox(MeshBoxTerrainCfg),
}

impl SubTerrainCfg {
    #[must_use]
    pub fn is_mesh(&self) -> bool {
        matches!(
            self,
            Self::MeshPyramidStairs(_)
                | Self::MeshInvertedPyramidStairs(_)
                | Self::MeshVariableStairs(_)
                | Self::MeshRandomGrid(_)
                | Self::MeshDiscreteBoxes(_)
                | Self::MeshGap(_)
                | Self::MeshSteppingStones(_)
                | Self::MeshRails(_)
                | Self::MeshPit(_)
                | Self::MeshBox(_)
        )
    }

    #[must_use]
    pub fn is_hfield_only(&self) -> bool {
        matches!(
            self,
            Self::RandomUniform { .. }
                | Self::Wave { .. }
                | Self::PyramidSloped { .. }
                | Self::DiscreteObstacles { .. }
        )
    }

    fn hf_platform_width(&self) -> f32 {
        match *self {
            Self::RandomUniform { platform_width, .. }
            | Self::Wave { platform_width, .. }
            | Self::PyramidSloped { platform_width, .. }
            | Self::DiscreteObstacles { platform_width, .. } => platform_width,
            _ => 0.0,
        }
    }

    fn hf_border_width(&self) -> f32 {
        match *self {
            Self::RandomUniform { border_width, .. }
            | Self::Wave { border_width, .. }
            | Self::PyramidSloped { border_width, .. }
            | Self::DiscreteObstacles { border_width, .. } => border_width,
            _ => 0.0,
        }
    }
}

/// Named sub-terrain entry with sampling proportion inside [`TerrainGeneratorCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubTerrainEntry {
    pub name: String,
    pub proportion: f32,
    pub cfg: SubTerrainCfg,
}

/// Multi-tile curriculum terrain generator configuration (`TerrainGeneratorCfg`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainGeneratorCfg {
    pub seed: u64,
    /// Number of difficulty rows (`0..num_rows`).
    pub num_rows: usize,
    /// Number of terrain columns partitioned across `sub_terrains` by `proportion`.
    pub num_cols: usize,
    /// Physical `[size_x, size_y]` meters of each sub-terrain tile.
    pub tile_size: [f32; 2],
    /// Grid cell spacing in meters (hfield resolution or default box sampler raster resolution).
    pub horizontal_scale: f32,
    /// Flat safety border width in meters around the entire terrain grid.
    pub border_width: f32,
    /// When `true`, row `r` scales difficulty linearly across `difficulty_range`.
    pub curriculum: bool,
    /// `[min_difficulty, max_difficulty]` range within `[0.0, 1.0]` mapped across curriculum rows.
    #[serde(default = "default_difficulty_range")]
    pub difficulty_range: [f32; 2],
    /// When `true`, jitters each tile's difficulty uniformly inside its curriculum row band.
    #[serde(default)]
    pub difficulty_jitter: bool,
    /// Optional override for the rasterized `TerrainSampler` resolution (meters) on box/hybrid terrains.
    #[serde(default)]
    pub sampler_resolution: Option<f32>,
    pub sub_terrains: Vec<SubTerrainEntry>,
}

/// Scene terrain configuration (`TerrainImporterCfg` + `TerrainGeneratorCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TerrainCfg {
    /// Infinite flat ground plane at `z = 0` (zero terrain overhead).
    #[default]
    Plane,
    /// Procedurally generated multi-tile terrain grid (`HeightField` or `Boxes`).
    Generator(TerrainGeneratorCfg),
}

impl TerrainCfg {
    /// Standard Isaac Lab-style rough locomotion mix (humanoids / general legged robots).
    #[must_use]
    pub fn rough_locomotion() -> Self {
        Self::Generator(TerrainGeneratorCfg {
            seed: 42,
            num_rows: 4,
            num_cols: 4,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.10,
            border_width: 2.0,
            curriculum: true,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: None,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "random_rough".into(),
                    proportion: 0.30,
                    cfg: SubTerrainCfg::RandomUniform {
                        min_height: -0.045,
                        max_height: 0.045,
                        step: 0.005,
                        downsampled_scale: 0.35,
                        platform_width: 0.0,
                        border_width: 0.0,
                    },
                },
                SubTerrainEntry {
                    name: "wave".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::Wave {
                        amplitude: 0.075,
                        num_waves: 2.0,
                        platform_width: 0.0,
                        border_width: 0.0,
                    },
                },
                SubTerrainEntry {
                    name: "pyramid_slope".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::PyramidSloped {
                        slope_range: [0.05, 0.22],
                        platform_width: 2.0,
                        inverted: false,
                        border_width: 0.0,
                    },
                },
                SubTerrainEntry {
                    name: "discrete_boxes".into(),
                    proportion: 0.20,
                    cfg: SubTerrainCfg::DiscreteObstacles {
                        max_height: 0.055,
                        obstacle_size: [0.5, 1.2],
                        num_obstacles: 28,
                        platform_width: 2.0,
                        border_width: 0.0,
                    },
                },
            ],
        })
    }

    /// Diverse Isaac Lab-aligned 90° box-based perceptive curriculum arena
    /// (`8 rows × 10 cols = 80 tiles`): narrow/standard/wide/variable-tread stairs up & down,
    /// random uneven block grid, discrete curbs & platforms, and flat ground.
    #[must_use]
    pub fn stairs_locomotion() -> Self {
        Self::Generator(TerrainGeneratorCfg {
            seed: 42,
            num_rows: 8,
            num_cols: 10,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.02,
            border_width: 2.0,
            curriculum: true,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: None,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "stairs_up_narrow".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 1.0,
                            step_height_range: [0.02, 0.18],
                            step_width: 0.26,
                            platform_width: 2.0,
                            holes: false,
                        },
                    ),
                },
                SubTerrainEntry {
                    name: "stairs_up".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 1.0,
                            step_height_range: [0.02, 0.18],
                            step_width: 0.32,
                            platform_width: 2.0,
                            holes: false,
                        },
                    ),
                },
                SubTerrainEntry {
                    name: "stairs_up_var".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshVariableStairs(MeshVariableStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.02, 0.16],
                        step_width_range: [0.24, 0.50],
                        height_jitter: 0.20,
                        platform_width: 2.0,
                        inverted: true,
                    }),
                },
                SubTerrainEntry {
                    name: "stairs_down_narrow".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.02, 0.18],
                        step_width: 0.26,
                        platform_width: 2.0,
                        holes: false,
                    }),
                },
                SubTerrainEntry {
                    name: "stairs_down".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.02, 0.18],
                        step_width: 0.32,
                        platform_width: 2.0,
                        holes: false,
                    }),
                },
                SubTerrainEntry {
                    name: "stairs_down_var".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshVariableStairs(MeshVariableStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.02, 0.16],
                        step_width_range: [0.24, 0.50],
                        height_jitter: 0.20,
                        platform_width: 2.0,
                        inverted: false,
                    }),
                },
                SubTerrainEntry {
                    name: "stairs_up_wide".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 1.0,
                            step_height_range: [0.02, 0.18],
                            step_width: 0.45,
                            platform_width: 2.0,
                            holes: false,
                        },
                    ),
                },
                SubTerrainEntry {
                    name: "random_grid".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshRandomGrid(MeshRandomGridTerrainCfg {
                        border_width: 0.5,
                        grid_width: 0.65,
                        grid_height_range: [0.015, 0.12],
                        platform_width: 2.0,
                        height_step: 0.01,
                    }),
                },
                SubTerrainEntry {
                    name: "discrete_boxes".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshDiscreteBoxes(MeshDiscreteBoxesTerrainCfg {
                        border_width: 0.5,
                        box_height_range: [0.02, 0.18],
                        box_size_range: [0.35, 1.35],
                        num_boxes: 24,
                        platform_width: 2.0,
                    }),
                },
                SubTerrainEntry {
                    name: "flat".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::Flat,
                },
            ],
        })
    }

    /// Rough terrain mix tuned for SE3 SerialLeg's 6 cm wheels and 22 cm standing height:
    /// pronounced rolling hills, random cobbles, 14° pyramid ramps, and crisp discrete step blocks.
    #[must_use]
    pub fn serialleg_rough() -> Self {
        Self::Generator(TerrainGeneratorCfg {
            seed: 42,
            num_rows: 4,
            num_cols: 4,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.08,
            border_width: 2.0,
            curriculum: true,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: None,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "random_rough".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::RandomUniform {
                        min_height: -0.038,
                        max_height: 0.038,
                        step: 0.004,
                        downsampled_scale: 0.28,
                        platform_width: 0.0,
                        border_width: 0.0,
                    },
                },
                SubTerrainEntry {
                    name: "wave".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::Wave {
                        amplitude: 0.115,
                        num_waves: 3.5,
                        platform_width: 0.0,
                        border_width: 0.0,
                    },
                },
                SubTerrainEntry {
                    name: "pyramid_slope".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::PyramidSloped {
                        slope_range: [0.08, 0.24],
                        platform_width: 1.6,
                        inverted: false,
                        border_width: 0.0,
                    },
                },
                SubTerrainEntry {
                    name: "discrete_boxes".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::DiscreteObstacles {
                        max_height: 0.048,
                        obstacle_size: [0.40, 1.00],
                        num_obstacles: 36,
                        platform_width: 1.6,
                        border_width: 0.0,
                    },
                },
            ],
        })
    }

    /// Isaac Lab-grade `10 rows × 20 cols` hybrid heightfield + exact 90° box arena for G1 BFM
    /// rough locomotion (`tile_size=[8.0, 8.0]`, `horizontal_scale=0.08`,
    /// `sampler_resolution=Some(0.05)`, `border_width=16.0`, `curriculum=true`,
    /// `difficulty_jitter=true`).
    #[must_use]
    pub fn g1_bfm_rough() -> Self {
        Self::Generator(TerrainGeneratorCfg {
            seed: 42,
            num_rows: 10,
            num_cols: 20,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.08,
            border_width: 16.0,
            curriculum: true,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: true,
            sampler_resolution: Some(0.05),
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "pyramid_stairs".into(),
                    proportion: 0.15,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.04, 0.22],
                        step_width: 0.30,
                        platform_width: 3.0,
                        holes: false,
                    }),
                },
                SubTerrainEntry {
                    name: "inverted_pyramid_stairs".into(),
                    proportion: 0.15,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 1.0,
                            step_height_range: [0.04, 0.22],
                            step_width: 0.30,
                            platform_width: 3.0,
                            holes: false,
                        },
                    ),
                },
                SubTerrainEntry {
                    name: "variable_stairs".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::MeshVariableStairs(MeshVariableStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.04, 0.18],
                        step_width_range: [0.26, 0.44],
                        height_jitter: 0.18,
                        platform_width: 2.5,
                        inverted: false,
                    }),
                },
                SubTerrainEntry {
                    name: "random_grid".into(),
                    proportion: 0.15,
                    cfg: SubTerrainCfg::MeshRandomGrid(MeshRandomGridTerrainCfg {
                        border_width: 0.5,
                        grid_width: 0.45,
                        grid_height_range: [0.02, 0.16],
                        platform_width: 2.0,
                        height_step: 0.0,
                    }),
                },
                SubTerrainEntry {
                    name: "random_uniform".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::RandomUniform {
                        min_height: -0.05,
                        max_height: 0.05,
                        step: 0.01,
                        downsampled_scale: 0.15,
                        platform_width: 2.0,
                        border_width: 0.25,
                    },
                },
                SubTerrainEntry {
                    name: "pyramid_slope".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::PyramidSloped {
                        slope_range: [0.0, 0.32],
                        platform_width: 2.0,
                        inverted: false,
                        border_width: 0.25,
                    },
                },
                SubTerrainEntry {
                    name: "inverted_pyramid_slope".into(),
                    proportion: 0.10,
                    cfg: SubTerrainCfg::PyramidSloped {
                        slope_range: [0.0, 0.32],
                        platform_width: 2.0,
                        inverted: true,
                        border_width: 0.25,
                    },
                },
                SubTerrainEntry {
                    name: "wave".into(),
                    proportion: 0.05,
                    cfg: SubTerrainCfg::Wave {
                        amplitude: 0.10,
                        num_waves: 2.0,
                        platform_width: 2.0,
                        border_width: 0.25,
                    },
                },
                SubTerrainEntry {
                    name: "discrete_boxes".into(),
                    proportion: 0.05,
                    cfg: SubTerrainCfg::MeshDiscreteBoxes(MeshDiscreteBoxesTerrainCfg {
                        border_width: 0.5,
                        box_height_range: [0.03, 0.18],
                        box_size_range: [0.35, 1.2],
                        num_boxes: 24,
                        platform_width: 2.0,
                    }),
                },
                SubTerrainEntry {
                    name: "flat".into(),
                    proportion: 0.05,
                    cfg: SubTerrainCfg::Flat,
                },
            ],
        })
    }

    #[must_use]
    pub fn is_plane(&self) -> bool {
        matches!(self, Self::Plane)
    }

    pub fn validate(&self) -> Result<()> {
        let Self::Generator(cfg) = self else {
            return Ok(());
        };
        if cfg.num_rows == 0 || cfg.num_cols == 0 {
            return Err(Error::InvalidConfig {
                field: "terrain.num_rows/num_cols",
                reason: "must be >= 1".into(),
            });
        }
        if !cfg.tile_size[0].is_finite()
            || !cfg.tile_size[1].is_finite()
            || cfg.tile_size[0] <= 0.0
            || cfg.tile_size[1] <= 0.0
        {
            return Err(Error::InvalidConfig {
                field: "terrain.tile_size",
                reason: format!("expected positive tile_size, got {:?}", cfg.tile_size),
            });
        }
        if !cfg.horizontal_scale.is_finite() || cfg.horizontal_scale <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "terrain.horizontal_scale",
                reason: format!(
                    "expected finite positive horizontal_scale, got {}",
                    cfg.horizontal_scale
                ),
            });
        }
        if !cfg.border_width.is_finite() || cfg.border_width < 0.0 {
            return Err(Error::InvalidConfig {
                field: "terrain.border_width",
                reason: format!(
                    "expected finite border_width >= 0, got {}",
                    cfg.border_width
                ),
            });
        }
        let [d_lo, d_hi] = cfg.difficulty_range;
        if !d_lo.is_finite() || !d_hi.is_finite() || d_lo < 0.0 || d_lo > d_hi || d_hi > 1.0 {
            return Err(Error::InvalidConfig {
                field: "terrain.difficulty_range",
                reason: format!(
                    "expected finite 0 <= min <= max <= 1, got {:?}",
                    cfg.difficulty_range
                ),
            });
        }
        if let Some(res) = cfg.sampler_resolution
            && (!res.is_finite() || res <= 0.0)
        {
            return Err(Error::InvalidConfig {
                field: "terrain.sampler_resolution",
                reason: format!("expected finite sampler_resolution > 0, got {res}"),
            });
        }
        if cfg.sub_terrains.is_empty() {
            return Err(Error::InvalidConfig {
                field: "terrain.sub_terrains",
                reason: "must specify at least one SubTerrainEntry".into(),
            });
        }
        let min_tile = cfg.tile_size[0].min(cfg.tile_size[1]);
        let mut prop_sum = 0.0f32;
        for entry in &cfg.sub_terrains {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "terrain.sub_terrains.name",
                    reason: "sub-terrain name must be non-empty".into(),
                });
            }
            if !entry.proportion.is_finite() || entry.proportion <= 0.0 {
                return Err(Error::InvalidConfig {
                    field: "terrain.sub_terrains.proportion",
                    reason: format!("proportion must be > 0 for `{}`", entry.name),
                });
            }
            match entry.cfg {
                SubTerrainCfg::Flat => {}
                SubTerrainCfg::RandomUniform {
                    platform_width,
                    border_width,
                    ..
                }
                | SubTerrainCfg::Wave {
                    platform_width,
                    border_width,
                    ..
                }
                | SubTerrainCfg::PyramidSloped {
                    platform_width,
                    border_width,
                    ..
                }
                | SubTerrainCfg::DiscreteObstacles {
                    platform_width,
                    border_width,
                    ..
                } => {
                    validate_hf_margins(&entry.name, border_width, platform_width, min_tile)?;
                }
                SubTerrainCfg::MeshPyramidStairs(m) => {
                    validate_mesh_stairs(
                        &entry.name,
                        m.border_width,
                        m.step_height_range,
                        m.step_width,
                        m.platform_width,
                        min_tile,
                        false,
                    )?;
                }
                SubTerrainCfg::MeshInvertedPyramidStairs(m) => {
                    validate_mesh_stairs(
                        &entry.name,
                        m.border_width,
                        m.step_height_range,
                        m.step_width,
                        m.platform_width,
                        min_tile,
                        true,
                    )?;
                }
                SubTerrainCfg::MeshVariableStairs(m) => {
                    validate_mesh_variable_stairs(&entry.name, m, min_tile)?;
                }
                SubTerrainCfg::MeshRandomGrid(m) => {
                    validate_mesh_random_grid(&entry.name, m, min_tile)?;
                }
                SubTerrainCfg::MeshDiscreteBoxes(m) => {
                    validate_mesh_discrete_boxes(&entry.name, m, min_tile)?;
                }
                SubTerrainCfg::MeshGap(m) => {
                    validate_mesh_gap(&entry.name, m, min_tile)?;
                }
                SubTerrainCfg::MeshSteppingStones(m) => {
                    validate_mesh_stepping_stones(&entry.name, m, min_tile)?;
                }
                SubTerrainCfg::MeshRails(m) => {
                    validate_mesh_rails(&entry.name, m, min_tile)?;
                }
                SubTerrainCfg::MeshPit(m) => {
                    validate_mesh_pit(&entry.name, m, min_tile)?;
                }
                SubTerrainCfg::MeshBox(m) => {
                    validate_mesh_box(&entry.name, m, min_tile)?;
                }
            }
            prop_sum += entry.proportion;
        }
        if prop_sum <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "terrain.sub_terrains.proportion",
                reason: "sum of proportions must be > 0".into(),
            });
        }
        Ok(())
    }

    /// Generates a materialized [`GeneratedTerrain`] (`None` for [`TerrainCfg::Plane`]).
    pub fn generate(&self) -> Result<Option<GeneratedTerrain>> {
        self.validate()?;
        match self {
            Self::Plane => Ok(None),
            Self::Generator(cfg) => Ok(Some(GeneratedTerrain::generate(cfg))),
        }
    }
}

fn validate_mesh_stairs(
    name: &str,
    border_width: f32,
    step_height_range: [f32; 2],
    step_width: f32,
    platform_width: f32,
    min_tile: f32,
    inverted: bool,
) -> Result<()> {
    if !border_width.is_finite() || border_width < 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.border_width",
            reason: format!("expected finite border_width >= 0 for `{name}`, got {border_width}"),
        });
    }
    let [min_h, max_h] = step_height_range;
    if !min_h.is_finite() || !max_h.is_finite() || min_h < 0.0 || min_h > max_h || max_h <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_height_range",
            reason: format!(
                "expected 0 <= min_h <= max_h and max_h > 0 for `{name}`, got {step_height_range:?}"
            ),
        });
    }
    if !step_width.is_finite() || step_width <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_width",
            reason: format!("expected finite step_width > 0 for `{name}`, got {step_width}"),
        });
    }
    if !platform_width.is_finite() || platform_width <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.platform_width",
            reason: format!(
                "expected finite platform_width > 0 for `{name}`, got {platform_width}"
            ),
        });
    }
    if 2.0 * border_width + platform_width >= min_tile {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.platform_width",
            reason: format!(
                "expected 2*border_width + platform_width < min(tile_size) for `{name}`, got {} >= {}",
                2.0 * border_width + platform_width,
                min_tile
            ),
        });
    }
    if inverted && border_width <= 1e-6 && platform_width + 2.0 * step_width > min_tile {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_width",
            reason: format!(
                "inverted mesh stairs with border_width == 0 require platform_width + 2*step_width <= min(tile_size) for `{name}`, got {} > {}",
                platform_width + 2.0 * step_width,
                min_tile
            ),
        });
    }
    Ok(())
}

fn validate_mesh_tile_margins(
    name: &str,
    border_width: f32,
    platform_width: f32,
    min_tile: f32,
) -> Result<()> {
    if !border_width.is_finite() || border_width < 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.border_width",
            reason: format!("expected finite border_width >= 0 for `{name}`, got {border_width}"),
        });
    }
    if !platform_width.is_finite() || platform_width <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.platform_width",
            reason: format!(
                "expected finite platform_width > 0 for `{name}`, got {platform_width}"
            ),
        });
    }
    if 2.0 * border_width + platform_width >= min_tile {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.platform_width",
            reason: format!(
                "expected 2*border_width + platform_width < min(tile_size) for `{name}`, got {} >= {}",
                2.0 * border_width + platform_width,
                min_tile
            ),
        });
    }
    Ok(())
}

fn validate_mesh_variable_stairs(
    name: &str,
    m: MeshVariableStairsTerrainCfg,
    min_tile: f32,
) -> Result<()> {
    validate_mesh_tile_margins(name, m.border_width, m.platform_width, min_tile)?;
    let [min_h, max_h] = m.step_height_range;
    if !min_h.is_finite() || !max_h.is_finite() || min_h < 0.0 || min_h > max_h || max_h <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_height_range",
            reason: format!(
                "expected 0 <= min_h <= max_h and max_h > 0 for `{name}`, got {:?}",
                m.step_height_range
            ),
        });
    }
    let [min_w, max_w] = m.step_width_range;
    if !min_w.is_finite() || !max_w.is_finite() || min_w <= 0.0 || min_w > max_w {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_width_range",
            reason: format!(
                "expected 0 < min_w <= max_w for `{name}`, got {:?}",
                m.step_width_range
            ),
        });
    }
    if !m.height_jitter.is_finite() || !(0.0..=0.5).contains(&m.height_jitter) {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.height_jitter",
            reason: format!(
                "expected height_jitter in [0.0, 0.5] for `{name}`, got {}",
                m.height_jitter
            ),
        });
    }
    if m.inverted && m.border_width <= 1e-6 && m.platform_width + 2.0 * max_w > min_tile {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_width_range",
            reason: format!(
                "inverted variable stairs with border_width == 0 require platform_width + 2*max_w <= min(tile_size) for `{name}`"
            ),
        });
    }
    Ok(())
}

fn validate_mesh_random_grid(name: &str, m: MeshRandomGridTerrainCfg, min_tile: f32) -> Result<()> {
    validate_mesh_tile_margins(name, m.border_width, m.platform_width, min_tile)?;
    if !m.grid_width.is_finite() || m.grid_width <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.grid_width",
            reason: format!(
                "expected finite grid_width > 0 for `{name}`, got {}",
                m.grid_width
            ),
        });
    }
    let [min_h, max_h] = m.grid_height_range;
    if !min_h.is_finite() || !max_h.is_finite() || min_h < 0.0 || min_h > max_h || max_h <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.grid_height_range",
            reason: format!(
                "expected 0 <= min_h <= max_h and max_h > 0 for `{name}`, got {:?}",
                m.grid_height_range
            ),
        });
    }
    if !m.height_step.is_finite() || m.height_step < 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.height_step",
            reason: format!(
                "expected finite height_step >= 0 for `{name}`, got {}",
                m.height_step
            ),
        });
    }
    Ok(())
}

fn validate_mesh_discrete_boxes(
    name: &str,
    m: MeshDiscreteBoxesTerrainCfg,
    min_tile: f32,
) -> Result<()> {
    validate_mesh_tile_margins(name, m.border_width, m.platform_width, min_tile)?;
    let [min_h, max_h] = m.box_height_range;
    if !min_h.is_finite() || !max_h.is_finite() || min_h < 0.0 || min_h > max_h || max_h <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.box_height_range",
            reason: format!(
                "expected 0 <= min_h <= max_h and max_h > 0 for `{name}`, got {:?}",
                m.box_height_range
            ),
        });
    }
    let [min_s, max_s] = m.box_size_range;
    if !min_s.is_finite() || !max_s.is_finite() || min_s <= 0.0 || min_s > max_s {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.box_size_range",
            reason: format!(
                "expected 0 < min_s <= max_s for `{name}`, got {:?}",
                m.box_size_range
            ),
        });
    }
    Ok(())
}

fn validate_hf_margins(
    name: &str,
    border_width: f32,
    platform_width: f32,
    min_tile: f32,
) -> Result<()> {
    if !border_width.is_finite() || border_width < 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.border_width",
            reason: format!("expected finite border_width >= 0 for `{name}`, got {border_width}"),
        });
    }
    if !platform_width.is_finite() || platform_width < 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.platform_width",
            reason: format!(
                "expected finite platform_width >= 0 for `{name}`, got {platform_width}"
            ),
        });
    }
    if 2.0 * border_width + platform_width >= min_tile {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.platform_width",
            reason: format!(
                "expected 2*border_width + platform_width < min(tile_size) for `{name}`, got {} >= {}",
                2.0 * border_width + platform_width,
                min_tile
            ),
        });
    }
    Ok(())
}

fn validate_mesh_gap(name: &str, m: MeshGapTerrainCfg, min_tile: f32) -> Result<()> {
    validate_mesh_tile_margins(name, m.border_width, m.platform_width, min_tile)?;
    let [min_g, max_g] = m.gap_width_range;
    if !min_g.is_finite() || !max_g.is_finite() || min_g < 0.0 || min_g > max_g || max_g <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.gap_width_range",
            reason: format!(
                "expected 0 <= min_gap <= max_gap and max_gap > 0 for `{name}`, got {:?}",
                m.gap_width_range
            ),
        });
    }
    if !m.pit_depth.is_finite() || m.pit_depth <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.pit_depth",
            reason: format!(
                "expected finite pit_depth > 0 for `{name}`, got {}",
                m.pit_depth
            ),
        });
    }
    Ok(())
}

fn validate_mesh_stepping_stones(
    name: &str,
    m: MeshSteppingStonesTerrainCfg,
    min_tile: f32,
) -> Result<()> {
    validate_mesh_tile_margins(name, m.border_width, m.platform_width, min_tile)?;
    let [min_w, max_w] = m.stone_width_range;
    if !min_w.is_finite() || !max_w.is_finite() || min_w <= 0.0 || min_w > max_w {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.stone_width_range",
            reason: format!(
                "expected 0 < min_w <= max_w for `{name}`, got {:?}",
                m.stone_width_range
            ),
        });
    }
    let [min_d, max_d] = m.stone_distance_range;
    if !min_d.is_finite() || !max_d.is_finite() || min_d < 0.0 || min_d > max_d {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.stone_distance_range",
            reason: format!(
                "expected 0 <= min_d <= max_d for `{name}`, got {:?}",
                m.stone_distance_range
            ),
        });
    }
    if !m.stone_height_max.is_finite() || m.stone_height_max < 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.stone_height_max",
            reason: format!(
                "expected finite stone_height_max >= 0 for `{name}`, got {}",
                m.stone_height_max
            ),
        });
    }
    if !m.holes_depth.is_finite() {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.holes_depth",
            reason: format!(
                "expected finite holes_depth for `{name}`, got {}",
                m.holes_depth
            ),
        });
    }
    Ok(())
}

fn validate_mesh_rails(name: &str, m: MeshRailsTerrainCfg, min_tile: f32) -> Result<()> {
    validate_mesh_tile_margins(name, 0.0, m.platform_width, min_tile)?;
    let [min_t, max_t] = m.rail_thickness_range;
    if !min_t.is_finite() || !max_t.is_finite() || min_t <= 0.0 || min_t > max_t {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.rail_thickness_range",
            reason: format!(
                "expected 0 < min_t <= max_t for `{name}`, got {:?}",
                m.rail_thickness_range
            ),
        });
    }
    let [min_h, max_h] = m.rail_height_range;
    if !min_h.is_finite() || !max_h.is_finite() || min_h < 0.0 || min_h > max_h || max_h <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.rail_height_range",
            reason: format!(
                "expected 0 <= min_h <= max_h and max_h > 0 for `{name}`, got {:?}",
                m.rail_height_range
            ),
        });
    }
    Ok(())
}

fn validate_mesh_pit(name: &str, m: MeshPitTerrainCfg, min_tile: f32) -> Result<()> {
    validate_mesh_tile_margins(name, 0.0, m.platform_width, min_tile)?;
    let [min_d, max_d] = m.pit_depth_range;
    if !min_d.is_finite() || !max_d.is_finite() || min_d < 0.0 || min_d > max_d || max_d <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.pit_depth_range",
            reason: format!(
                "expected 0 <= min_d <= max_d and max_d > 0 for `{name}`, got {:?}",
                m.pit_depth_range
            ),
        });
    }
    Ok(())
}

fn validate_mesh_box(name: &str, m: MeshBoxTerrainCfg, min_tile: f32) -> Result<()> {
    validate_mesh_tile_margins(name, 0.0, m.platform_width, min_tile)?;
    let [min_h, max_h] = m.box_height_range;
    if !min_h.is_finite() || !max_h.is_finite() || min_h < 0.0 || min_h > max_h || max_h <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.box_height_range",
            reason: format!(
                "expected 0 <= min_h <= max_h and max_h > 0 for `{name}`, got {:?}",
                m.box_height_range
            ),
        });
    }
    Ok(())
}

/// Axis-aligned world-space box primitive (`pos` = center, `half_extents` = half-widths).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainBox {
    pub pos: [f64; 3],
    pub half_extents: [f64; 3],
}

impl TerrainBox {
    /// Returns `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    #[must_use]
    pub fn to_aabb(&self) -> [f64; 6] {
        [
            self.pos[0] - self.half_extents[0],
            self.pos[1] - self.half_extents[1],
            self.pos[2] - self.half_extents[2],
            self.pos[0] + self.half_extents[0],
            self.pos[1] + self.half_extents[1],
            self.pos[2] + self.half_extents[2],
        ]
    }
}

/// Materialized heightfield geometry representation.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightFieldGeometry {
    pub nrow: usize,
    pub ncol: usize,
    /// MuJoCo `hfield_size = [radius_x, radius_y, elevation_z, base_z]`.
    pub size: [f64; 4],
    /// World origin `[0, 0, min_z]` (`z_world = pos[2] + data[r,c] * size[2]`).
    pub pos: [f64; 3],
    /// Row-major (`nrow * ncol`) normalized elevations in `[0.0, 1.0]`.
    pub data: Vec<f32>,
}

impl HeightFieldGeometry {
    /// Exact triangle-interpolated world surface height at `(x, y)` (matching
    /// `sample_hfield` / `sample_hfield_gpu`).
    #[must_use]
    pub fn sample_height(&self, x: f64, y: f64) -> f64 {
        sample_hfield_height(self.nrow, self.ncol, self.size, self.pos, &self.data, x, y)
    }
}

/// Materialized axis-aligned box terrain geometry representation.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxTerrainGeometry {
    pub boxes: Vec<TerrainBox>,
    pub half_extents_xy: [f64; 2],
    pub min_z: f64,
    pub max_z: f64,
    pub sampler_resolution: f64,
}

impl BoxTerrainGeometry {
    /// Maximum top-face height among boxes covering `(x, y)`, or `None` if no box covers `(x, y)`.
    #[must_use]
    pub fn sample_height_opt(&self, x: f64, y: f64) -> Option<f64> {
        sample_boxes_height(&self.boxes, x, y)
    }
}

/// Materialized terrain geometry representation.
#[derive(Clone, Debug)]
pub enum TerrainGeometry {
    HeightField {
        nrow: usize,
        ncol: usize,
        /// MuJoCo `hfield_size = [radius_x, radius_y, elevation_z, base_z]`.
        size: [f64; 4],
        /// World origin `[0, 0, min_z]` (`z_world = pos[2] + data[r,c] * size[2]`).
        pos: [f64; 3],
        /// Row-major (`nrow * ncol`) normalized elevations in `[0.0, 1.0]`.
        data: Vec<f32>,
    },
    Boxes {
        boxes: Vec<TerrainBox>,
        half_extents_xy: [f64; 2],
        min_z: f64,
        max_z: f64,
        sampler_resolution: f64,
    },
    /// Simultaneous heightfield (for HF/flat/border tiles) and exact 90° boxes (for `Mesh*` tiles).
    Hybrid {
        hfield: HeightFieldGeometry,
        boxes: BoxTerrainGeometry,
    },
}

/// Materialized terrain ready for physics engines, differentiable `TerrainSampler`,
/// and BVH ray casting.
#[derive(Clone, Debug)]
pub struct GeneratedTerrain {
    pub geometry: TerrainGeometry,
    /// Tile-center spawn locations `[x, y, z_ground]` in world meters (`num_rows * num_cols`).
    pub spawns: Vec<[f64; 3]>,
}

/// Fast deterministic SplitMix64 PRNG for reproducible terrain generation.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.uniform() * (hi - lo)
    }
}

fn assign_col_types(cfg: &TerrainGeneratorCfg) -> Vec<usize> {
    let total_prop: f32 = cfg.sub_terrains.iter().map(|s| s.proportion).sum();
    let mut col_types = Vec::with_capacity(cfg.num_cols);
    for c in 0..cfg.num_cols {
        let frac = (c as f32 + 0.5) / (cfg.num_cols as f32);
        let mut acc = 0.0f32;
        let mut picked = 0usize;
        for (idx, entry) in cfg.sub_terrains.iter().enumerate() {
            acc += entry.proportion / total_prop;
            if frac <= acc + 1e-6 {
                picked = idx;
                break;
            }
        }
        col_types.push(picked);
    }
    col_types
}

fn box_from_bounds(x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> Option<TerrainBox> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let dz = z1 - z0;
    if dx <= 1e-9 || dy <= 1e-9 || dz <= 1e-9 {
        return None;
    }
    Some(TerrainBox {
        pos: [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)],
        half_extents: [0.5 * dx, 0.5 * dy, 0.5 * dz],
    })
}

fn push_box(boxes: &mut Vec<TerrainBox>, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) {
    if let Some(b) = box_from_bounds(x0, x1, y0, y1, z0, z1) {
        boxes.push(b);
    }
}

fn compute_num_steps(sx: f64, sy: f64, bw: f64, pw: f64, sw: f64) -> usize {
    let steps_x = ((sx - 2.0 * bw - pw) / (2.0 * sw)).floor().max(0.0) as usize;
    let steps_y = ((sy - 2.0 * bw - pw) / (2.0 * sw)).floor().max(0.0) as usize;
    steps_x.min(steps_y) + 1
}

#[allow(clippy::too_many_arguments)]
fn push_hollow_ring(
    boxes: &mut Vec<TerrainBox>,
    ox0: f64,
    ox1: f64,
    oy0: f64,
    oy1: f64,
    ix0: f64,
    ix1: f64,
    iy0: f64,
    iy1: f64,
    z0: f64,
    z1: f64,
) {
    push_box(boxes, ox0, ox1, iy1, oy1, z0, z1);
    push_box(boxes, ox0, ox1, oy0, iy0, z0, z1);
    push_box(boxes, ox0, ix0, iy0, iy1, z0, z1);
    push_box(boxes, ix1, ox1, iy0, iy1, z0, z1);
}

#[allow(clippy::too_many_arguments)]
fn generate_pyramid_stairs_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshPyramidStairsTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let sw = f64::from(m.step_width);
    let pw = f64::from(m.platform_width);
    let sh = f64::from(m.step_height_range[0])
        + difficulty * (f64::from(m.step_height_range[1]) - f64::from(m.step_height_range[0]));

    push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
    if sh <= 1e-6 {
        return [cx, cy, 0.0];
    }

    let num_steps = compute_num_steps(sx, sy, bw, pw, sw);
    for k in 0..num_steps {
        let lx = sx - 2.0 * bw - 2.0 * (k as f64) * sw;
        let ly = sy - 2.0 * bw - 2.0 * (k as f64) * sw;
        let z0 = (k as f64) * sh;
        let z1 = ((k + 1) as f64) * sh;
        if m.holes {
            let arm_x = pw.min(lx);
            let arm_y = pw.min(ly);
            push_box(
                boxes,
                cx - 0.5 * lx,
                cx + 0.5 * lx,
                cy - 0.5 * arm_y,
                cy + 0.5 * arm_y,
                z0,
                z1,
            );
            push_box(
                boxes,
                cx - 0.5 * arm_x,
                cx + 0.5 * arm_x,
                cy + 0.5 * arm_y,
                cy + 0.5 * ly,
                z0,
                z1,
            );
            push_box(
                boxes,
                cx - 0.5 * arm_x,
                cx + 0.5 * arm_x,
                cy - 0.5 * ly,
                cy - 0.5 * arm_y,
                z0,
                z1,
            );
        } else {
            push_box(
                boxes,
                cx - 0.5 * lx,
                cx + 0.5 * lx,
                cy - 0.5 * ly,
                cy + 0.5 * ly,
                z0,
                z1,
            );
        }
    }

    [cx, cy, (num_steps as f64) * sh]
}

#[allow(clippy::too_many_arguments)]
fn generate_inverted_pyramid_stairs_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshInvertedPyramidStairsTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_flat: f64,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let sw = f64::from(m.step_width);
    let pw = f64::from(m.platform_width);
    let sh = f64::from(m.step_height_range[0])
        + difficulty * (f64::from(m.step_height_range[1]) - f64::from(m.step_height_range[0]));

    if sh <= 1e-6 {
        push_box(boxes, tx0, tx1, ty0, ty1, z_bot_flat, 0.0);
        return [cx, cy, 0.0];
    }

    let num_steps = compute_num_steps(sx, sy, bw, pw, sw);
    let z_bot = z_bot_flat;
    let has_border = bw > 1e-9;

    if has_border {
        push_hollow_ring(
            boxes,
            tx0,
            tx1,
            ty0,
            ty1,
            tx0 + bw,
            tx1 - bw,
            ty0 + bw,
            ty1 - bw,
            z_bot,
            0.0,
        );
    }

    for k in 0..num_steps.saturating_sub(1) {
        let ox0 = tx0 + bw + (k as f64) * sw;
        let ox1 = tx1 - bw - (k as f64) * sw;
        let oy0 = ty0 + bw + (k as f64) * sw;
        let oy1 = ty1 - bw - (k as f64) * sw;
        let ix0 = ox0 + sw;
        let ix1 = ox1 - sw;
        let iy0 = oy0 + sw;
        let iy1 = oy1 - sw;
        let z_top = if has_border {
            -((k + 1) as f64) * sh
        } else {
            -(k as f64) * sh
        };
        if m.holes {
            let arm_x = pw.min(ix1 - ix0);
            let arm_y = pw.min(iy1 - iy0);
            push_box(
                boxes,
                cx - 0.5 * arm_x,
                cx + 0.5 * arm_x,
                iy1,
                oy1,
                z_bot,
                z_top,
            );
            push_box(
                boxes,
                cx - 0.5 * arm_x,
                cx + 0.5 * arm_x,
                oy0,
                iy0,
                z_bot,
                z_top,
            );
            push_box(
                boxes,
                ox0,
                ix0,
                cy - 0.5 * arm_y,
                cy + 0.5 * arm_y,
                z_bot,
                z_top,
            );
            push_box(
                boxes,
                ix1,
                ox1,
                cy - 0.5 * arm_y,
                cy + 0.5 * arm_y,
                z_bot,
                z_top,
            );
        } else {
            push_hollow_ring(boxes, ox0, ox1, oy0, oy1, ix0, ix1, iy0, iy1, z_bot, z_top);
        }
    }

    let inset = bw + ((num_steps - 1) as f64) * sw;
    let center_z = if has_border {
        -(num_steps as f64) * sh
    } else {
        -((num_steps - 1) as f64) * sh
    };
    push_box(
        boxes,
        tx0 + inset,
        tx1 - inset,
        ty0 + inset,
        ty1 - inset,
        z_bot,
        center_z,
    );

    [cx, cy, center_z]
}

#[allow(clippy::too_many_arguments)]
fn generate_variable_stairs_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshVariableStairsTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
    rng: &mut Rng,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let pw = f64::from(m.platform_width);
    let base_sh = f64::from(m.step_height_range[0])
        + difficulty * (f64::from(m.step_height_range[1]) - f64::from(m.step_height_range[0]));

    if base_sh <= 1e-6 {
        push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
        return [cx, cy, 0.0];
    }

    let sw_min = f64::from(m.step_width_range[0]);
    let jitter = m.height_jitter;
    let max_inset = 0.5 * sx.min(sy) - 0.5 * pw;
    let mut rings: Vec<(f64, f64, f64)> = Vec::new();
    let mut cur = bw;
    while cur < max_inset - 1e-9 {
        let sw_k = f64::from(rng.range(m.step_width_range[0], m.step_width_range[1]));
        let next = cur + sw_k;
        if next > max_inset + 1e-9 || max_inset - next < 0.5 * sw_min {
            break;
        }
        let scale = if jitter > 1e-6 {
            (1.0 + f64::from(rng.range(-jitter, jitter))).max(0.25)
        } else {
            1.0
        };
        rings.push((cur, next, base_sh * scale));
        cur = next;
    }
    let platform_scale = if jitter > 1e-6 {
        (1.0 + f64::from(rng.range(-jitter, jitter))).max(0.25)
    } else {
        1.0
    };
    let platform_sh = base_sh * platform_scale;

    if m.inverted {
        let has_border = bw > 1e-9;
        if has_border {
            push_hollow_ring(
                boxes,
                tx0,
                tx1,
                ty0,
                ty1,
                tx0 + bw,
                tx1 - bw,
                ty0 + bw,
                ty1 - bw,
                z_bot_global,
                0.0,
            );
        }
        let mut z_cur = 0.0;
        for (idx, &(inset_o, inset_i, sh_k)) in rings.iter().enumerate() {
            if has_border || idx > 0 {
                z_cur -= sh_k;
            }
            push_hollow_ring(
                boxes,
                tx0 + inset_o,
                tx1 - inset_o,
                ty0 + inset_o,
                ty1 - inset_o,
                tx0 + inset_i,
                tx1 - inset_i,
                ty0 + inset_i,
                ty1 - inset_i,
                z_bot_global,
                z_cur,
            );
        }
        let center_z = if has_border || !rings.is_empty() {
            z_cur - platform_sh
        } else {
            0.0
        };
        push_box(
            boxes,
            tx0 + cur,
            tx1 - cur,
            ty0 + cur,
            ty1 - cur,
            z_bot_global,
            center_z,
        );
        [cx, cy, center_z]
    } else {
        push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
        let mut z_cur = 0.0;
        for &(inset_o, _, sh_k) in &rings {
            push_box(
                boxes,
                tx0 + inset_o,
                tx1 - inset_o,
                ty0 + inset_o,
                ty1 - inset_o,
                z_cur,
                z_cur + sh_k,
            );
            z_cur += sh_k;
        }
        push_box(
            boxes,
            tx0 + cur,
            tx1 - cur,
            ty0 + cur,
            ty1 - cur,
            z_cur,
            z_cur + platform_sh,
        );
        [cx, cy, z_cur + platform_sh]
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_random_grid_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshRandomGridTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
    rng: &mut Rng,
) -> [f64; 3] {
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let pw = f64::from(m.platform_width);
    let amp = f64::from(m.grid_height_range[0])
        + difficulty * (f64::from(m.grid_height_range[1]) - f64::from(m.grid_height_range[0]));

    if amp <= 1e-6 {
        push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
        return [cx, cy, 0.0];
    }

    let ix0 = tx0 + bw;
    let ix1 = tx1 - bw;
    let iy0 = ty0 + bw;
    let iy1 = ty1 - bw;
    if bw > 1e-9 {
        push_hollow_ring(
            boxes,
            tx0,
            tx1,
            ty0,
            ty1,
            ix0,
            ix1,
            iy0,
            iy1,
            z_bot_global,
            0.0,
        );
    }

    let inner_x = ix1 - ix0;
    let inner_y = iy1 - iy0;
    let gw = f64::from(m.grid_width);
    let nx = ((inner_x / gw).round() as usize).max(2);
    let ny = ((inner_y / gw).round() as usize).max(2);
    let x_edge = |c: usize| ix0 + inner_x * (c as f64) / (nx as f64);
    let y_edge = |r: usize| iy0 + inner_y * (r as f64) / (ny as f64);

    let px0 = cx - 0.5 * pw;
    let px1 = cx + 0.5 * pw;
    let py0 = cy - 0.5 * pw;
    let py1 = cy + 0.5 * pw;

    let mut c_p0 = nx;
    let mut c_p1 = 0usize;
    let mut r_p0 = ny;
    let mut r_p1 = 0usize;
    for c in 0..nx {
        if x_edge(c + 1) > px0 + 1e-9 && x_edge(c) < px1 - 1e-9 {
            c_p0 = c_p0.min(c);
            c_p1 = c_p1.max(c);
        }
    }
    for r in 0..ny {
        if y_edge(r + 1) > py0 + 1e-9 && y_edge(r) < py1 - 1e-9 {
            r_p0 = r_p0.min(r);
            r_p1 = r_p1.max(r);
        }
    }
    let has_platform = c_p0 <= c_p1 && r_p0 <= r_p1;
    if has_platform {
        push_box(
            boxes,
            x_edge(c_p0),
            x_edge(c_p1 + 1),
            y_edge(r_p0),
            y_edge(r_p1 + 1),
            z_bot_global,
            0.0,
        );
    }

    let amp_f32 = amp as f32;
    let h_step = f64::from(m.height_step);
    for r in 0..ny {
        let y0 = y_edge(r);
        let y1 = y_edge(r + 1);
        for c in 0..nx {
            if has_platform && r >= r_p0 && r <= r_p1 && c >= c_p0 && c <= c_p1 {
                continue;
            }
            let raw = f64::from(rng.range(-amp_f32, amp_f32));
            let h = if h_step > 1e-6 {
                (raw / h_step).round() * h_step
            } else {
                raw
            };
            push_box(boxes, x_edge(c), x_edge(c + 1), y0, y1, z_bot_global, h);
        }
    }

    [cx, cy, 0.0]
}

#[allow(clippy::too_many_arguments)]
fn generate_discrete_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshDiscreteBoxesTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
    rng: &mut Rng,
) -> [f64; 3] {
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let pw = f64::from(m.platform_width);

    push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);

    let max_h = f64::from(m.box_height_range[0])
        + difficulty * (f64::from(m.box_height_range[1]) - f64::from(m.box_height_range[0]));
    if max_h <= 1e-6 || m.num_boxes == 0 {
        return [cx, cy, 0.0];
    }

    let ix0 = tx0 + bw;
    let ix1 = tx1 - bw;
    let iy0 = ty0 + bw;
    let iy1 = ty1 - bw;
    let inner_x = (ix1 - ix0).max(0.0);
    let inner_y = (iy1 - iy0).max(0.0);
    let s_min = m.box_size_range[0];
    let s_max_x = m.box_size_range[1].min(inner_x as f32);
    let s_max_y = m.box_size_range[1].min(inner_y as f32);
    if s_max_x < s_min || s_max_y < s_min {
        return [cx, cy, 0.0];
    }

    let mut placed: Vec<[f64; 4]> = Vec::with_capacity(m.num_boxes + 1);
    placed.push([cx - 0.5 * pw, cy - 0.5 * pw, cx + 0.5 * pw, cy + 0.5 * pw]);
    let pad = 0.02;
    let max_attempts = m.num_boxes.saturating_mul(16);
    for _ in 0..max_attempts {
        if placed.len() > m.num_boxes {
            break;
        }
        let wx = f64::from(rng.range(s_min, s_max_x));
        let wy = f64::from(rng.range(s_min, s_max_y));
        let span_x = (ix1 - ix0 - wx).max(0.0);
        let span_y = (iy1 - iy0 - wy).max(0.0);
        let x0 = ix0 + f64::from(rng.uniform()) * span_x;
        let y0 = iy0 + f64::from(rng.uniform()) * span_y;
        let x1 = x0 + wx;
        let y1 = y0 + wy;
        let overlaps = placed
            .iter()
            .any(|p| x0 < p[2] + pad && x1 > p[0] - pad && y0 < p[3] + pad && y1 > p[1] - pad);
        if overlaps {
            continue;
        }
        let h = f64::from(rng.range((0.35 * max_h) as f32, max_h as f32));
        if h > 1e-4 {
            push_box(boxes, x0, x1, y0, y1, 0.0, h);
            placed.push([x0, y0, x1, y1]);
        }
    }

    [cx, cy, 0.0]
}

#[allow(clippy::too_many_arguments)]
fn generate_gap_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshGapTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let pw = f64::from(m.platform_width);
    let gap_w = f64::from(m.gap_width_range[0])
        + difficulty * (f64::from(m.gap_width_range[1]) - f64::from(m.gap_width_range[0]));
    let pit_z = -f64::from(m.pit_depth);

    if gap_w <= 1e-6 {
        push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
        return [cx, cy, 0.0];
    }

    let half_p = 0.5 * pw;
    let px0 = cx - half_p;
    let px1 = cx + half_p;
    let py0 = cy - half_p;
    let py1 = cy + half_p;
    // Central spawn platform at z = 0.
    push_box(boxes, px0, px1, py0, py1, z_bot_global, 0.0);

    // Outer edge of the gap ring, clamped inside tile margin `bw`.
    let max_gx = (0.5 * sx - bw).max(half_p);
    let max_gy = (0.5 * sy - bw).max(half_p);
    let gx = (half_p + gap_w).min(max_gx);
    let gy = (half_p + gap_w).min(max_gy);
    let gx0 = cx - gx;
    let gx1 = cx + gx;
    let gy0 = cy - gy;
    let gy1 = cy + gy;

    // Recessed gap floor ring at z = -pit_depth.
    push_hollow_ring(
        boxes,
        gx0,
        gx1,
        gy0,
        gy1,
        px0,
        px1,
        py0,
        py1,
        z_bot_global,
        pit_z,
    );
    // Outer landing ground at z = 0.
    push_hollow_ring(
        boxes,
        tx0,
        tx1,
        ty0,
        ty1,
        gx0,
        gx1,
        gy0,
        gy1,
        z_bot_global,
        0.0,
    );

    [cx, cy, 0.0]
}

#[allow(clippy::too_many_arguments)]
fn generate_stepping_stones_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshSteppingStonesTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
    rng: &mut Rng,
) -> [f64; 3] {
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let pw = f64::from(m.platform_width);
    // Isaac Lab convention: stones narrow as difficulty increases while gaps widen.
    let stone_w = f64::from(m.stone_width_range[1])
        - difficulty * (f64::from(m.stone_width_range[1]) - f64::from(m.stone_width_range[0]));
    let stone_d = f64::from(m.stone_distance_range[0])
        + difficulty
            * (f64::from(m.stone_distance_range[1]) - f64::from(m.stone_distance_range[0]));
    let h_max = f64::from(m.stone_height_max) * difficulty;
    let pit_z = -f64::from(m.holes_depth.abs());

    let ix0 = tx0 + bw;
    let ix1 = tx1 - bw;
    let iy0 = ty0 + bw;
    let iy1 = ty1 - bw;

    if bw > 1e-9 {
        push_hollow_ring(
            boxes,
            tx0,
            tx1,
            ty0,
            ty1,
            ix0,
            ix1,
            iy0,
            iy1,
            z_bot_global,
            0.0,
        );
    }

    // Continuous recessed pit floor slab beneath the inner region (disjoint in Z from stones/platform).
    push_box(boxes, ix0, ix1, iy0, iy1, z_bot_global, pit_z);

    let px0 = (cx - 0.5 * pw).max(ix0);
    let px1 = (cx + 0.5 * pw).min(ix1);
    let py0 = (cy - 0.5 * pw).max(iy0);
    let py1 = (cy + 0.5 * pw).min(iy1);
    if pit_z < -1e-9 {
        push_box(boxes, px0, px1, py0, py1, pit_z, 0.0);
    }

    let pitch = (stone_w + stone_d).max(1e-3);
    let h_max_f32 = h_max as f32;
    let mut sy0 = iy0;
    while sy0 + 1e-6 < iy1 {
        let sy1 = (sy0 + stone_w).min(iy1);
        let mut sx0 = ix0;
        while sx0 + 1e-6 < ix1 {
            let sx1 = (sx0 + stone_w).min(ix1);
            let overlaps_platform =
                sx0 < px1 + 1e-6 && sx1 > px0 - 1e-6 && sy0 < py1 + 1e-6 && sy1 > py0 - 1e-6;
            if !overlaps_platform {
                let z_top = if h_max > 1e-6 {
                    f64::from(rng.range(-h_max_f32, h_max_f32)).max(pit_z + 0.02)
                } else {
                    0.0
                };
                if z_top > pit_z + 1e-4 {
                    push_box(boxes, sx0, sx1, sy0, sy1, pit_z, z_top);
                }
            }
            sx0 += pitch;
        }
        sy0 += pitch;
    }

    [cx, cy, 0.0]
}

#[allow(clippy::too_many_arguments)]
fn generate_rails_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshRailsTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let pw = f64::from(m.platform_width);
    let thickness = f64::from(m.rail_thickness_range[0])
        + difficulty
            * (f64::from(m.rail_thickness_range[1]) - f64::from(m.rail_thickness_range[0]));
    let height = f64::from(m.rail_height_range[0])
        + difficulty * (f64::from(m.rail_height_range[1]) - f64::from(m.rail_height_range[0]));

    push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
    if height <= 1e-6 || thickness <= 1e-6 {
        return [cx, cy, 0.0];
    }

    let half_p = 0.5 * pw;
    let half_min = 0.5 * sx.min(sy);
    let margin = (half_min - half_p).max(0.0);
    let mut prev_outer = half_p;
    for frac in [1.0 / 3.0, 2.0 / 3.0] {
        let center_r = half_p + frac * margin;
        let inner = (center_r - 0.5 * thickness).max(prev_outer + 1e-4);
        let outer = (inner + thickness).min(half_min);
        if outer - inner > 1e-4 {
            push_hollow_ring(
                boxes,
                cx - outer,
                cx + outer,
                cy - outer,
                cy + outer,
                cx - inner,
                cx + inner,
                cy - inner,
                cy + inner,
                0.0,
                height,
            );
            prev_outer = outer;
        }
    }

    [cx, cy, 0.0]
}

#[allow(clippy::too_many_arguments)]
fn generate_pit_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshPitTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let pw = f64::from(m.platform_width);
    let depth = f64::from(m.pit_depth_range[0])
        + difficulty * (f64::from(m.pit_depth_range[1]) - f64::from(m.pit_depth_range[0]));

    if depth <= 1e-6 {
        push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
        return [cx, cy, 0.0];
    }

    let half_p = 0.5 * pw;
    let px0 = cx - half_p;
    let px1 = cx + half_p;
    let py0 = cy - half_p;
    let py1 = cy + half_p;
    push_box(boxes, px0, px1, py0, py1, z_bot_global, -depth);

    if m.double_pit {
        let mid_half_x = 0.5 * (half_p + 0.5 * sx);
        let mid_half_y = 0.5 * (half_p + 0.5 * sy);
        let mx0 = cx - mid_half_x;
        let mx1 = cx + mid_half_x;
        let my0 = cy - mid_half_y;
        let my1 = cy + mid_half_y;
        push_hollow_ring(
            boxes,
            mx0,
            mx1,
            my0,
            my1,
            px0,
            px1,
            py0,
            py1,
            z_bot_global,
            -0.5 * depth,
        );
        push_hollow_ring(
            boxes,
            tx0,
            tx1,
            ty0,
            ty1,
            mx0,
            mx1,
            my0,
            my1,
            z_bot_global,
            0.0,
        );
    } else {
        push_hollow_ring(
            boxes,
            tx0,
            tx1,
            ty0,
            ty1,
            px0,
            px1,
            py0,
            py1,
            z_bot_global,
            0.0,
        );
    }

    [cx, cy, -depth]
}

#[allow(clippy::too_many_arguments)]
fn generate_box_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshBoxTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let pw = f64::from(m.platform_width);
    let height = f64::from(m.box_height_range[0])
        + difficulty * (f64::from(m.box_height_range[1]) - f64::from(m.box_height_range[0]));

    push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
    if height <= 1e-6 {
        return [cx, cy, 0.0];
    }

    let half_p = 0.5 * pw;
    if m.double_box {
        let mid_half_x = 0.5 * (half_p + 0.5 * sx);
        let mid_half_y = 0.5 * (half_p + 0.5 * sy);
        let half_h = 0.5 * height;
        push_box(
            boxes,
            cx - mid_half_x,
            cx + mid_half_x,
            cy - mid_half_y,
            cy + mid_half_y,
            0.0,
            half_h,
        );
        push_box(
            boxes,
            cx - half_p,
            cx + half_p,
            cy - half_p,
            cy + half_p,
            half_h,
            height,
        );
    } else {
        push_box(
            boxes,
            cx - half_p,
            cx + half_p,
            cy - half_p,
            cy + half_p,
            0.0,
            height,
        );
    }

    [cx, cy, height]
}

fn tile_difficulty(cfg: &TerrainGeneratorCfg, tr: usize, rng: &mut Rng) -> f64 {
    let d_lo = f64::from(cfg.difficulty_range[0]);
    let d_hi = f64::from(cfg.difficulty_range[1]);
    let base = if cfg.curriculum {
        if cfg.difficulty_jitter {
            let row_lo = (tr as f64) / (cfg.num_rows as f64);
            let row_hi = ((tr + 1) as f64) / (cfg.num_rows as f64);
            row_lo + f64::from(rng.uniform()) * (row_hi - row_lo)
        } else {
            ((tr + 1) as f64) / (cfg.num_rows as f64)
        }
    } else if cfg.difficulty_jitter {
        f64::from(rng.uniform())
    } else {
        1.0
    };
    d_lo + base * (d_hi - d_lo)
}

fn conservative_z_bot_global(
    cfg: &TerrainGeneratorCfg,
    col_types: &[usize],
    sx: f64,
    sy: f64,
) -> f64 {
    let max_diff = f64::from(cfg.difficulty_range[1]);
    let mut z_bot = -DEFAULT_BASE_THICKNESS;
    for &col_idx in col_types {
        match cfg.sub_terrains[col_idx].cfg {
            SubTerrainCfg::MeshInvertedPyramidStairs(m) => {
                let sh = f64::from(m.step_height_range[0])
                    + max_diff
                        * (f64::from(m.step_height_range[1]) - f64::from(m.step_height_range[0]));
                if sh > 1e-6 {
                    let num_steps = compute_num_steps(
                        sx,
                        sy,
                        f64::from(m.border_width),
                        f64::from(m.platform_width),
                        f64::from(m.step_width),
                    );
                    z_bot = z_bot.min(-(num_steps as f64) * sh - DEFAULT_BASE_THICKNESS);
                }
            }
            SubTerrainCfg::MeshVariableStairs(m) if m.inverted => {
                let sh = f64::from(m.step_height_range[0])
                    + max_diff
                        * (f64::from(m.step_height_range[1]) - f64::from(m.step_height_range[0]));
                if sh > 1e-6 {
                    let max_steps = compute_num_steps(
                        sx,
                        sy,
                        f64::from(m.border_width),
                        f64::from(m.platform_width),
                        f64::from(m.step_width_range[0]),
                    );
                    let max_sh = sh * (1.0 + f64::from(m.height_jitter));
                    z_bot = z_bot.min(-(max_steps as f64) * max_sh - DEFAULT_BASE_THICKNESS);
                }
            }
            SubTerrainCfg::MeshRandomGrid(m) => {
                let amp = f64::from(m.grid_height_range[0])
                    + max_diff
                        * (f64::from(m.grid_height_range[1]) - f64::from(m.grid_height_range[0]));
                z_bot = z_bot.min(-amp - DEFAULT_BASE_THICKNESS);
            }
            SubTerrainCfg::MeshGap(m) => {
                z_bot = z_bot.min(-f64::from(m.pit_depth) - DEFAULT_BASE_THICKNESS);
            }
            SubTerrainCfg::MeshSteppingStones(m) => {
                z_bot = z_bot.min(-f64::from(m.holes_depth.abs()) - DEFAULT_BASE_THICKNESS);
            }
            SubTerrainCfg::MeshPit(m) => {
                let depth = f64::from(m.pit_depth_range[0])
                    + max_diff
                        * (f64::from(m.pit_depth_range[1]) - f64::from(m.pit_depth_range[0]));
                z_bot = z_bot.min(-depth - DEFAULT_BASE_THICKNESS);
            }
            SubTerrainCfg::RandomUniform { min_height, .. } => {
                z_bot =
                    z_bot.min(f64::from(min_height).min(0.0) * max_diff - DEFAULT_BASE_THICKNESS);
            }
            SubTerrainCfg::Wave { amplitude, .. } => {
                z_bot = z_bot.min(-f64::from(amplitude).abs() * max_diff - DEFAULT_BASE_THICKNESS);
            }
            SubTerrainCfg::PyramidSloped {
                slope_range,
                inverted: true,
                platform_width,
                ..
            } => {
                let slope = f64::from(slope_range[0])
                    + max_diff * (f64::from(slope_range[1]) - f64::from(slope_range[0]));
                let max_span = (0.5 * sx.min(sy) - 0.5 * f64::from(platform_width)).max(0.0);
                z_bot = z_bot.min(-slope.abs() * max_span - DEFAULT_BASE_THICKNESS);
            }
            SubTerrainCfg::DiscreteObstacles { max_height, .. } => {
                z_bot = z_bot.min(-f64::from(max_height).abs() * max_diff - DEFAULT_BASE_THICKNESS);
            }
            SubTerrainCfg::Flat
            | SubTerrainCfg::PyramidSloped {
                inverted: false, ..
            }
            | SubTerrainCfg::MeshPyramidStairs(_)
            | SubTerrainCfg::MeshVariableStairs(_)
            | SubTerrainCfg::MeshDiscreteBoxes(_)
            | SubTerrainCfg::MeshRails(_)
            | SubTerrainCfg::MeshBox(_) => {}
        }
    }
    z_bot
}

#[allow(clippy::too_many_arguments)]
fn generate_mesh_tile(
    boxes: &mut Vec<TerrainBox>,
    sub: SubTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
    rng: &mut Rng,
) -> [f64; 3] {
    match sub {
        SubTerrainCfg::MeshPyramidStairs(m) => {
            generate_pyramid_stairs_boxes(boxes, m, tx0, tx1, ty0, ty1, difficulty, z_bot_global)
        }
        SubTerrainCfg::MeshInvertedPyramidStairs(m) => generate_inverted_pyramid_stairs_boxes(
            boxes,
            m,
            tx0,
            tx1,
            ty0,
            ty1,
            difficulty,
            z_bot_global,
        ),
        SubTerrainCfg::MeshVariableStairs(m) => generate_variable_stairs_boxes(
            boxes,
            m,
            tx0,
            tx1,
            ty0,
            ty1,
            difficulty,
            z_bot_global,
            rng,
        ),
        SubTerrainCfg::MeshRandomGrid(m) => {
            generate_random_grid_boxes(boxes, m, tx0, tx1, ty0, ty1, difficulty, z_bot_global, rng)
        }
        SubTerrainCfg::MeshDiscreteBoxes(m) => {
            generate_discrete_boxes(boxes, m, tx0, tx1, ty0, ty1, difficulty, z_bot_global, rng)
        }
        SubTerrainCfg::MeshGap(m) => {
            generate_gap_boxes(boxes, m, tx0, tx1, ty0, ty1, difficulty, z_bot_global)
        }
        SubTerrainCfg::MeshSteppingStones(m) => generate_stepping_stones_boxes(
            boxes,
            m,
            tx0,
            tx1,
            ty0,
            ty1,
            difficulty,
            z_bot_global,
            rng,
        ),
        SubTerrainCfg::MeshRails(m) => {
            generate_rails_boxes(boxes, m, tx0, tx1, ty0, ty1, difficulty, z_bot_global)
        }
        SubTerrainCfg::MeshPit(m) => {
            generate_pit_boxes(boxes, m, tx0, tx1, ty0, ty1, difficulty, z_bot_global)
        }
        SubTerrainCfg::MeshBox(m) => {
            generate_box_boxes(boxes, m, tx0, tx1, ty0, ty1, difficulty, z_bot_global)
        }
        SubTerrainCfg::Flat
        | SubTerrainCfg::RandomUniform { .. }
        | SubTerrainCfg::Wave { .. }
        | SubTerrainCfg::PyramidSloped { .. }
        | SubTerrainCfg::DiscreteObstacles { .. } => {
            push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
            [0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1), 0.0]
        }
    }
}

fn sample_footprint_max(sampler: impl Fn(f64, f64) -> f64, cx: f64, cy: f64, radius: f64) -> f64 {
    const OFFSETS: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let mut best = sampler(cx, cy);
    for &ox in &OFFSETS {
        for &oy in &OFFSETS {
            best = best.max(sampler(cx + ox * radius, cy + oy * radius));
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn write_hf_tile(
    heights: &mut [f64],
    ncol: usize,
    r0: usize,
    c0: usize,
    tile_ny: usize,
    tile_nx: usize,
    hs: f64,
    tile_border_width: f32,
    tile: &[f32],
) {
    let blend_cells = if tile_border_width > 0.0 {
        (f64::from(tile_border_width) / hs).max(1.0)
    } else {
        3.0
    };
    for dr in 0..tile_ny {
        for dc in 0..tile_nx {
            let edge_r = dr.min(tile_ny - 1 - dr);
            let edge_c = dc.min(tile_nx - 1 - dc);
            let blend = ((edge_r.min(edge_c) as f64) / blend_cells).min(1.0);
            let r = r0 + dr;
            let c = c0 + dc;
            heights[r * ncol + c] = f64::from(tile[dr * tile_nx + dc]) * blend;
        }
    }
}

fn pack_heightfield(
    heights: &[f64],
    nrow: usize,
    ncol: usize,
    rx: f64,
    ry: f64,
) -> HeightFieldGeometry {
    let min_z = heights
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .min(0.0);
    let max_z = heights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(min_z + 1e-3);
    let elev_z = (max_z - min_z).max(1e-3);
    let data: Vec<f32> = heights
        .iter()
        .map(|&z| ((z - min_z) / elev_z).clamp(0.0, 1.0) as f32)
        .collect();
    HeightFieldGeometry {
        nrow,
        ncol,
        size: [rx, ry, elev_z, DEFAULT_BASE_THICKNESS],
        pos: [0.0, 0.0, min_z],
        data,
    }
}

impl GeneratedTerrain {
    #[must_use]
    pub fn generate(cfg: &TerrainGeneratorCfg) -> Self {
        let has_mesh = cfg.sub_terrains.iter().any(|entry| entry.cfg.is_mesh());
        let has_hf = cfg
            .sub_terrains
            .iter()
            .any(|entry| entry.cfg.is_hfield_only());
        match (has_hf, has_mesh) {
            (true, true) => Self::generate_hybrid(cfg),
            (false, true) => Self::generate_boxes(cfg),
            (_, false) => Self::generate_heightfield(cfg),
        }
    }

    fn generate_boxes(cfg: &TerrainGeneratorCfg) -> Self {
        let sx = f64::from(cfg.tile_size[0]);
        let sy = f64::from(cfg.tile_size[1]);
        let grid_bw = f64::from(cfg.border_width);
        let grid_x = (cfg.num_cols as f64) * sx;
        let grid_y = (cfg.num_rows as f64) * sy;
        let half_gx = 0.5 * grid_x;
        let half_gy = 0.5 * grid_y;
        let rx = half_gx + grid_bw;
        let ry = half_gy + grid_bw;

        let col_types = assign_col_types(cfg);
        let z_bot_global = conservative_z_bot_global(cfg, &col_types, sx, sy);

        let mut rng = Rng::new(cfg.seed);
        let mut boxes = Vec::new();
        let mut spawns = Vec::with_capacity(cfg.num_rows * cfg.num_cols);

        for tr in 0..cfg.num_rows {
            let ty0 = -half_gy + (tr as f64) * sy;
            let ty1 = ty0 + sy;
            for (tc, &col_idx) in col_types.iter().enumerate() {
                let difficulty = tile_difficulty(cfg, tr, &mut rng);
                let tx0 = -half_gx + (tc as f64) * sx;
                let tx1 = tx0 + sx;
                let spawn = generate_mesh_tile(
                    &mut boxes,
                    cfg.sub_terrains[col_idx].cfg,
                    tx0,
                    tx1,
                    ty0,
                    ty1,
                    difficulty,
                    z_bot_global,
                    &mut rng,
                );
                spawns.push(spawn);
            }
        }

        if grid_bw > 1e-9 {
            push_hollow_ring(
                &mut boxes,
                -rx,
                rx,
                -ry,
                ry,
                -half_gx,
                half_gx,
                -half_gy,
                half_gy,
                z_bot_global,
                0.0,
            );
        }

        let min_z = boxes
            .iter()
            .map(|b| b.pos[2] - b.half_extents[2])
            .fold(f64::INFINITY, f64::min)
            .min(0.0);
        let max_z = boxes
            .iter()
            .map(|b| b.pos[2] + b.half_extents[2])
            .fold(f64::NEG_INFINITY, f64::max)
            .max(0.0);
        let sampler_resolution = f64::from(cfg.sampler_resolution.unwrap_or(cfg.horizontal_scale));

        Self {
            geometry: TerrainGeometry::Boxes {
                boxes,
                half_extents_xy: [rx, ry],
                min_z,
                max_z,
                sampler_resolution,
            },
            spawns,
        }
    }

    fn generate_heightfield(cfg: &TerrainGeneratorCfg) -> Self {
        let hs = f64::from(cfg.horizontal_scale);
        let tile_nx = ((f64::from(cfg.tile_size[0]) / hs).round() as usize).max(4);
        let tile_ny = ((f64::from(cfg.tile_size[1]) / hs).round() as usize).max(4);
        let border_cells = ((f64::from(cfg.border_width) / hs).round() as usize).max(1);

        let ncol = cfg.num_cols * tile_nx + 2 * border_cells + 1;
        let nrow = cfg.num_rows * tile_ny + 2 * border_cells + 1;
        let rx = 0.5 * ((ncol - 1) as f64) * hs;
        let ry = 0.5 * ((nrow - 1) as f64) * hs;

        let mut heights = vec![0.0f64; nrow * ncol];
        let col_types = assign_col_types(cfg);

        let mut rng = Rng::new(cfg.seed);
        let mut spawns = Vec::with_capacity(cfg.num_rows * cfg.num_cols);
        let mut needs_footprint_max = Vec::with_capacity(cfg.num_rows * cfg.num_cols);

        for tr in 0..cfg.num_rows {
            let r0 = border_cells + tr * tile_ny;
            for (tc, &col_idx) in col_types.iter().enumerate() {
                let difficulty = tile_difficulty(cfg, tr, &mut rng) as f32;
                let c0 = border_cells + tc * tile_nx;
                let sub = cfg.sub_terrains[col_idx].cfg;
                let tile =
                    generate_sub_terrain(sub, tile_ny, tile_nx, hs as f32, difficulty, &mut rng);
                write_hf_tile(
                    &mut heights,
                    ncol,
                    r0,
                    c0,
                    tile_ny,
                    tile_nx,
                    hs,
                    sub.hf_border_width(),
                    &tile,
                );
                let cx = -rx + ((c0 as f64) + 0.5 * (tile_nx as f64)) * hs;
                let cy = -ry + ((r0 as f64) + 0.5 * (tile_ny as f64)) * hs;
                spawns.push([cx, cy, 0.0]);
                needs_footprint_max.push(sub.is_hfield_only() && sub.hf_platform_width() <= 1e-6);
            }
        }

        let hf = pack_heightfield(&heights, nrow, ncol, rx, ry);
        for (i, sp) in spawns.iter_mut().enumerate() {
            let (x, y) = (sp[0], sp[1]);
            sp[2] = if needs_footprint_max[i] {
                sample_footprint_max(|px, py| hf.sample_height(px, py), x, y, 0.35)
            } else {
                hf.sample_height(x, y)
            };
        }

        Self {
            geometry: TerrainGeometry::HeightField {
                nrow: hf.nrow,
                ncol: hf.ncol,
                size: hf.size,
                pos: hf.pos,
                data: hf.data,
            },
            spawns,
        }
    }

    fn generate_hybrid(cfg: &TerrainGeneratorCfg) -> Self {
        let hs = f64::from(cfg.horizontal_scale);
        let tile_nx = ((f64::from(cfg.tile_size[0]) / hs).round() as usize).max(4);
        let tile_ny = ((f64::from(cfg.tile_size[1]) / hs).round() as usize).max(4);
        let border_cells = ((f64::from(cfg.border_width) / hs).round() as usize).max(1);

        let ncol = cfg.num_cols * tile_nx + 2 * border_cells + 1;
        let nrow = cfg.num_rows * tile_ny + 2 * border_cells + 1;
        let rx = 0.5 * ((ncol - 1) as f64) * hs;
        let ry = 0.5 * ((nrow - 1) as f64) * hs;
        let tile_wx = (tile_nx as f64) * hs;
        let tile_wy = (tile_ny as f64) * hs;

        let col_types = assign_col_types(cfg);
        let z_bot_global = conservative_z_bot_global(cfg, &col_types, tile_wx, tile_wy);

        let mut heights = vec![0.0f64; nrow * ncol];
        let mut keep_surface = vec![false; nrow * ncol];
        let mut depress = vec![false; nrow * ncol];

        // Mark outer border vertices so they remain at z = 0.
        let grid_r_end = border_cells + cfg.num_rows * tile_ny;
        let grid_c_end = border_cells + cfg.num_cols * tile_nx;
        for r in 0..nrow {
            let row_off = r * ncol;
            for c in 0..ncol {
                if r < border_cells || r > grid_r_end || c < border_cells || c > grid_c_end {
                    keep_surface[row_off + c] = true;
                }
            }
        }

        let mut rng = Rng::new(cfg.seed);
        let mut boxes = Vec::new();
        let mut spawns = Vec::with_capacity(cfg.num_rows * cfg.num_cols);
        let mut hf_spawn_flags: Vec<(bool, bool)> = Vec::with_capacity(cfg.num_rows * cfg.num_cols);

        for tr in 0..cfg.num_rows {
            let r0 = border_cells + tr * tile_ny;
            let r1 = r0 + tile_ny;
            let ty0 = -ry + (r0 as f64) * hs;
            let ty1 = -ry + (r1 as f64) * hs;
            for (tc, &col_idx) in col_types.iter().enumerate() {
                let difficulty = tile_difficulty(cfg, tr, &mut rng);
                let c0 = border_cells + tc * tile_nx;
                let c1 = c0 + tile_nx;
                let tx0 = -rx + (c0 as f64) * hs;
                let tx1 = -rx + (c1 as f64) * hs;
                let sub = cfg.sub_terrains[col_idx].cfg;
                if sub.is_mesh() {
                    for r in r0..=r1 {
                        let row_off = r * ncol;
                        for c in c0..=c1 {
                            depress[row_off + c] = true;
                        }
                    }
                    let spawn = generate_mesh_tile(
                        &mut boxes,
                        sub,
                        tx0,
                        tx1,
                        ty0,
                        ty1,
                        difficulty,
                        z_bot_global,
                        &mut rng,
                    );
                    spawns.push(spawn);
                    hf_spawn_flags.push((false, false));
                } else {
                    for r in r0..=r1 {
                        let row_off = r * ncol;
                        for c in c0..=c1 {
                            keep_surface[row_off + c] = true;
                        }
                    }
                    let tile = generate_sub_terrain(
                        sub,
                        tile_ny,
                        tile_nx,
                        hs as f32,
                        difficulty as f32,
                        &mut rng,
                    );
                    write_hf_tile(
                        &mut heights,
                        ncol,
                        r0,
                        c0,
                        tile_ny,
                        tile_nx,
                        hs,
                        sub.hf_border_width(),
                        &tile,
                    );
                    let cx = 0.5 * (tx0 + tx1);
                    let cy = 0.5 * (ty0 + ty1);
                    spawns.push([cx, cy, 0.0]);
                    hf_spawn_flags.push((
                        true,
                        sub.is_hfield_only() && sub.hf_platform_width() <= 1e-6,
                    ));
                }
            }
        }

        // Depress HF strictly under Mesh* tiles so HF never pokes through recessed box tiles.
        for idx in 0..(nrow * ncol) {
            if depress[idx] && !keep_surface[idx] {
                heights[idx] = z_bot_global;
            }
        }

        let hfield = pack_heightfield(&heights, nrow, ncol, rx, ry);
        for (i, sp) in spawns.iter_mut().enumerate() {
            let (is_hf_spawn, use_footprint) = hf_spawn_flags[i];
            if is_hf_spawn {
                let (x, y) = (sp[0], sp[1]);
                sp[2] = if use_footprint {
                    sample_footprint_max(|px, py| hfield.sample_height(px, py), x, y, 0.35)
                } else {
                    hfield.sample_height(x, y)
                };
            }
        }

        let boxes_min_z = boxes
            .iter()
            .map(|b| b.pos[2] - b.half_extents[2])
            .fold(z_bot_global, f64::min);
        let boxes_max_z = boxes
            .iter()
            .map(|b| b.pos[2] + b.half_extents[2])
            .fold(0.0_f64, f64::max);
        let sampler_resolution = f64::from(cfg.sampler_resolution.unwrap_or(cfg.horizontal_scale));

        Self {
            geometry: TerrainGeometry::Hybrid {
                hfield,
                boxes: BoxTerrainGeometry {
                    boxes,
                    half_extents_xy: [rx, ry],
                    min_z: boxes_min_z,
                    max_z: boxes_max_z,
                    sampler_resolution,
                },
            },
            spawns,
        }
    }

    /// Returns borrowed heightfield components if this terrain has a heightfield (`HeightField` or
    /// `Hybrid`).
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn as_hfield(&self) -> Option<(usize, usize, [f64; 4], [f64; 3], &[f32])> {
        match &self.geometry {
            TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => Some((*nrow, *ncol, *size, *pos, data.as_slice())),
            TerrainGeometry::Hybrid { hfield, .. } => Some((
                hfield.nrow,
                hfield.ncol,
                hfield.size,
                hfield.pos,
                hfield.data.as_slice(),
            )),
            TerrainGeometry::Boxes { .. } => None,
        }
    }

    /// Returns the world-space boxes if this terrain has box geometry (`Boxes` or `Hybrid`).
    #[must_use]
    pub fn as_boxes(&self) -> Option<&[TerrainBox]> {
        match &self.geometry {
            TerrainGeometry::Boxes { boxes, .. } => Some(boxes.as_slice()),
            TerrainGeometry::Hybrid { boxes, .. } => Some(boxes.boxes.as_slice()),
            TerrainGeometry::HeightField { .. } => None,
        }
    }

    /// Exact world surface height at `(x, y)`:
    /// triangle-interpolated for heightfields (matching `sample_hfield` / `sample_hfield_gpu`),
    /// maximum top face among covering boxes for box terrains, or `max(hf, box)` for `Hybrid`.
    #[must_use]
    pub fn sample_height(&self, x: f64, y: f64) -> f64 {
        match &self.geometry {
            TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => sample_hfield_height(*nrow, *ncol, *size, *pos, data, x, y),
            TerrainGeometry::Boxes { boxes, min_z, .. } => {
                sample_boxes_height(boxes, x, y).unwrap_or(*min_z)
            }
            TerrainGeometry::Hybrid { hfield, boxes } => {
                let hf_z = hfield.sample_height(x, y);
                match boxes.sample_height_opt(x, y) {
                    Some(bz) => hf_z.max(bz),
                    None => hf_z,
                }
            }
        }
    }
}

fn sample_hfield_height(
    nrow: usize,
    ncol: usize,
    size: [f64; 4],
    pos: [f64; 3],
    data: &[f32],
    x: f64,
    y: f64,
) -> f64 {
    let rx = size[0].max(1e-12);
    let ry = size[1].max(1e-12);
    let elev_z = size[2];
    if nrow < 2 || ncol < 2 {
        return pos[2];
    }
    let lx = x.clamp(-rx, rx);
    let ly = y.clamp(-ry, ry);
    let dx = (2.0 * rx) / ((ncol - 1) as f64);
    let dy = (2.0 * ry) / ((nrow - 1) as f64);
    let fx = ((lx + rx) / dx).clamp(0.0, (ncol - 1) as f64 - 1e-9);
    let fy = ((ly + ry) / dy).clamp(0.0, (nrow - 1) as f64 - 1e-9);
    let c = (fx as usize).min(ncol - 2);
    let r = (fy as usize).min(nrow - 2);
    let u = fx - (c as f64);
    let v = fy - (r as f64);
    let z00 = f64::from(data[r * ncol + c]) * elev_z;
    let z10 = f64::from(data[r * ncol + c + 1]) * elev_z;
    let z01 = f64::from(data[(r + 1) * ncol + c]) * elev_z;
    let z11 = f64::from(data[(r + 1) * ncol + c + 1]) * elev_z;
    let z_loc = if u >= v {
        z00 + u * (z10 - z00) + v * (z11 - z10)
    } else {
        z00 + u * (z11 - z01) + v * (z01 - z00)
    };
    pos[2] + z_loc
}

fn sample_boxes_height(boxes: &[TerrainBox], x: f64, y: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for b in boxes {
        let [x0, y0, _, x1, y1, z1] = b.to_aabb();
        if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
            best = Some(best.map_or(z1, |cur| cur.max(z1)));
        }
    }
    best
}

fn apply_smooth_central_platform(
    out: &mut [f32],
    ny: usize,
    nx: usize,
    hs: f32,
    platform_width: f32,
) {
    if platform_width <= 1e-6 {
        return;
    }
    let sx = (nx as f32) * hs;
    let sy = (ny as f32) * hs;
    let half_x = 0.5 * sx;
    let half_y = 0.5 * sy;
    let half_p = 0.5 * platform_width;
    let ramp = (0.5 * platform_width).min(0.5).max(2.0 * hs);
    for r in 0..ny {
        let dy = ((r as f32) * hs - half_y).abs();
        for c in 0..nx {
            let dx = ((c as f32) * hs - half_x).abs();
            let d = dx.max(dy);
            if d <= half_p {
                out[r * nx + c] = 0.0;
            } else if d < half_p + ramp {
                let t = (d - half_p) / ramp;
                let smooth = t * t * (3.0 - 2.0 * t);
                out[r * nx + c] *= smooth;
            }
        }
    }
}

fn generate_sub_terrain(
    cfg: SubTerrainCfg,
    ny: usize,
    nx: usize,
    hs: f32,
    difficulty: f32,
    rng: &mut Rng,
) -> Vec<f32> {
    let mut out = vec![0.0f32; ny * nx];
    let sx = (nx as f32) * hs;
    let sy = (ny as f32) * hs;
    match cfg {
        SubTerrainCfg::Flat
        | SubTerrainCfg::MeshPyramidStairs(_)
        | SubTerrainCfg::MeshInvertedPyramidStairs(_)
        | SubTerrainCfg::MeshVariableStairs(_)
        | SubTerrainCfg::MeshRandomGrid(_)
        | SubTerrainCfg::MeshDiscreteBoxes(_)
        | SubTerrainCfg::MeshGap(_)
        | SubTerrainCfg::MeshSteppingStones(_)
        | SubTerrainCfg::MeshRails(_)
        | SubTerrainCfg::MeshPit(_)
        | SubTerrainCfg::MeshBox(_) => {}
        SubTerrainCfg::RandomUniform {
            min_height,
            max_height,
            step,
            downsampled_scale,
            platform_width,
            ..
        } => {
            let scale = downsampled_scale.max(hs);
            let cnx = ((sx / scale).ceil() as usize).max(2) + 1;
            let cny = ((sy / scale).ceil() as usize).max(2) + 1;
            let lo = min_height * difficulty;
            let hi = max_height * difficulty;
            let mut coarse = vec![0.0f32; cny * cnx];
            for v in &mut coarse {
                let raw = rng.range(lo, hi);
                *v = if step > 1e-6 {
                    (raw / step).round() * step
                } else {
                    raw
                };
            }
            for r in 0..ny {
                let fy = (r as f32) / ((ny - 1).max(1) as f32) * ((cny - 2) as f32);
                let iy = (fy as usize).min(cny - 2);
                let ty = fy - (iy as f32);
                for c in 0..nx {
                    let fx = (c as f32) / ((nx - 1).max(1) as f32) * ((cnx - 2) as f32);
                    let ix = (fx as usize).min(cnx - 2);
                    let tx = fx - (ix as f32);
                    let h00 = coarse[iy * cnx + ix];
                    let h10 = coarse[iy * cnx + ix + 1];
                    let h01 = coarse[(iy + 1) * cnx + ix];
                    let h11 = coarse[(iy + 1) * cnx + ix + 1];
                    let hx0 = h00 + tx * (h10 - h00);
                    let hx1 = h01 + tx * (h11 - h01);
                    out[r * nx + c] = hx0 + ty * (hx1 - hx0);
                }
            }
            apply_smooth_central_platform(&mut out, ny, nx, hs, platform_width);
        }
        SubTerrainCfg::Wave {
            amplitude,
            num_waves,
            platform_width,
            ..
        } => {
            let amp = amplitude * difficulty;
            let kx = std::f32::consts::TAU * num_waves / sx.max(1e-3);
            let ky = std::f32::consts::TAU * num_waves / sy.max(1e-3);
            for r in 0..ny {
                let y = (r as f32) * hs - 0.5 * sy;
                for c in 0..nx {
                    let x = (c as f32) * hs - 0.5 * sx;
                    out[r * nx + c] = 0.5 * amp * ((kx * x).sin() + (ky * y).cos());
                }
            }
            apply_smooth_central_platform(&mut out, ny, nx, hs, platform_width);
        }
        SubTerrainCfg::PyramidSloped {
            slope_range,
            platform_width,
            inverted,
            ..
        } => {
            let slope = slope_range[0] + difficulty * (slope_range[1] - slope_range[0]);
            let sign = if inverted { -1.0 } else { 1.0 };
            let half_p = 0.5 * platform_width;
            let half_x = 0.5 * sx;
            let half_y = 0.5 * sy;
            let max_span = (half_x.min(half_y) - half_p).max(1e-3);
            for r in 0..ny {
                let y = ((r as f32) * hs - half_y).abs();
                for c in 0..nx {
                    let x = ((c as f32) * hs - half_x).abs();
                    let dist = (x.max(y) - half_p).max(0.0);
                    let h = (max_span - dist).max(0.0) * slope * sign;
                    out[r * nx + c] = h;
                }
            }
        }
        SubTerrainCfg::DiscreteObstacles {
            max_height,
            obstacle_size,
            num_obstacles,
            platform_width,
            ..
        } => {
            let max_h = max_height * difficulty;
            let half_p = 0.5 * platform_width;
            let half_x = 0.5 * sx;
            let half_y = 0.5 * sy;
            for _ in 0..num_obstacles {
                let w = rng.range(obstacle_size[0], obstacle_size[1]);
                let l = rng.range(obstacle_size[0], obstacle_size[1]);
                let cx = rng.range(0.5 * w, (sx - 0.5 * w).max(0.5 * w));
                let cy = rng.range(0.5 * l, (sy - 0.5 * l).max(0.5 * l));
                let h = rng.range(-max_h, max_h);
                let c_lo = (((cx - 0.5 * w) / hs).floor().max(0.0) as usize).min(nx - 1);
                let c_hi = (((cx + 0.5 * w) / hs).ceil().max(0.0) as usize).min(nx - 1);
                let r_lo = (((cy - 0.5 * l) / hs).floor().max(0.0) as usize).min(ny - 1);
                let r_hi = (((cy + 0.5 * l) / hs).ceil().max(0.0) as usize).min(ny - 1);
                for r in r_lo..=r_hi {
                    let y = ((r as f32) * hs - half_y).abs();
                    for c in c_lo..=c_hi {
                        let x = ((c as f32) * hs - half_x).abs();
                        if x > half_p || y > half_p {
                            out[r * nx + c] = h;
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_boxes_non_overlapping(boxes: &[TerrainBox]) {
        for (i, a) in boxes.iter().enumerate() {
            assert!(
                a.half_extents.iter().all(|&h| h.is_finite() && h > 0.0),
                "invalid half_extents on box {i}: {a:?}"
            );
            assert!(
                a.pos.iter().all(|&p| p.is_finite()),
                "invalid pos on box {i}: {a:?}"
            );
            let aa = a.to_aabb();
            for (j, b) in boxes.iter().enumerate().skip(i + 1) {
                let bb = b.to_aabb();
                let ox = aa[3].min(bb[3]) - aa[0].max(bb[0]);
                let oy = aa[4].min(bb[4]) - aa[1].max(bb[1]);
                let oz = aa[5].min(bb[5]) - aa[2].max(bb[2]);
                assert!(
                    ox <= 1e-9 || oy <= 1e-9 || oz <= 1e-9,
                    "boxes {i} and {j} overlap: a={aa:?}, b={bb:?}, overlap=({ox}, {oy}, {oz})"
                );
            }
        }
    }

    #[test]
    fn rough_terrain_presets_generate_valid_reproducible_heightfields() -> Result<()> {
        for preset in [
            TerrainCfg::rough_locomotion(),
            TerrainCfg::serialleg_rough(),
        ] {
            let t1 = preset.generate()?.expect("generator produces heightfield");
            let t2 = preset.generate()?.expect("generator produces heightfield");
            let (nr1, nc1, s1, _, d1) = t1.as_hfield().expect("expected heightfield");
            let (nr2, nc2, _, _, d2) = t2.as_hfield().expect("expected heightfield");
            assert_eq!(nr1, nr2);
            assert_eq!(nc1, nc2);
            assert_eq!(d1, d2);
            assert_eq!(t1.spawns.len(), 16);
            assert!(s1[2] > 0.05, "expected non-trivial elevation range");
            assert!(d1.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            for sp in &t1.spawns {
                let sampled = t1.sample_height(sp[0], sp[1]);
                assert!(
                    sp[2] >= sampled - 1e-12,
                    "spawn z {} must be >= center height {sampled}",
                    sp[2]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn stairs_locomotion_generates_watertight_non_overlapping_boxes() -> Result<()> {
        let terrain = TerrainCfg::stairs_locomotion()
            .generate()?
            .expect("stairs_locomotion produces boxes");
        let terrain_repeat = TerrainCfg::stairs_locomotion()
            .generate()?
            .expect("stairs_locomotion deterministic repeat");
        let TerrainGeometry::Boxes {
            ref boxes,
            half_extents_xy,
            min_z,
            max_z,
            sampler_resolution,
        } = terrain.geometry
        else {
            panic!("expected TerrainGeometry::Boxes");
        };
        assert_eq!(boxes, terrain_repeat.as_boxes().expect("repeat boxes"));
        assert!(
            boxes.len() > 1500,
            "expected rich multi-archetype box count, got {}",
            boxes.len()
        );
        assert_eq!(terrain.spawns.len(), 80);
        assert_eq!(half_extents_xy, [42.0, 34.0]);
        assert!((sampler_resolution - 0.02).abs() < 1e-9);

        let min_sh = f64::from(0.02f32);
        let max_sh = f64::from(0.18f32);
        // Narrow stairs (step_width=0.26) have 8 steps at 0.18 m = 1.44 m.
        assert!(max_z >= 8.0 * max_sh - 1e-9, "max_z={max_z}");
        assert!(
            min_z <= -8.0 * max_sh - DEFAULT_BASE_THICKNESS + 1e-9,
            "min_z={min_z}"
        );

        assert_boxes_non_overlapping(boxes);

        for (idx, sp) in terrain.spawns.iter().enumerate() {
            let tr = idx / 10;
            let tc = idx % 10;
            let diff = (tr as f64 + 1.0) / 8.0;
            let sh = min_sh + diff * (max_sh - min_sh);
            match tc {
                0 => assert!(
                    (sp[2] - (-8.0 * sh)).abs() < 1e-12,
                    "row={tr} col={tc} (stairs_up_narrow): spawn z {} != {}",
                    sp[2],
                    -8.0 * sh
                ),
                1 => assert!(
                    (sp[2] - (-7.0 * sh)).abs() < 1e-12,
                    "row={tr} col={tc} (stairs_up): spawn z {} != {}",
                    sp[2],
                    -7.0 * sh
                ),
                2 => assert!(
                    sp[2] < -0.05,
                    "row={tr} col={tc} (stairs_up_var): expected depressed pit spawn, got {}",
                    sp[2]
                ),
                3 => assert!(
                    (sp[2] - (8.0 * sh)).abs() < 1e-12,
                    "row={tr} col={tc} (stairs_down_narrow): spawn z {} != {}",
                    sp[2],
                    8.0 * sh
                ),
                4 => assert!(
                    (sp[2] - (7.0 * sh)).abs() < 1e-12,
                    "row={tr} col={tc} (stairs_down): spawn z {} != {}",
                    sp[2],
                    7.0 * sh
                ),
                5 => assert!(
                    sp[2] > 0.05,
                    "row={tr} col={tc} (stairs_down_var): expected raised summit spawn, got {}",
                    sp[2]
                ),
                6 => assert!(
                    (sp[2] - (-5.0 * sh)).abs() < 1e-12,
                    "row={tr} col={tc} (stairs_up_wide): spawn z {} != {}",
                    sp[2],
                    -5.0 * sh
                ),
                7..=9 => assert!(
                    sp[2].abs() < 1e-12,
                    "row={tr} col={tc}: expected flat spawn platform at z=0, got {}",
                    sp[2]
                ),
                _ => unreachable!(),
            }
            let sampled = terrain.sample_height(sp[0], sp[1]);
            assert!(
                (sampled - sp[2]).abs() < 1e-12,
                "row={tr} col={tc}: sampled {sampled} != spawn {}",
                sp[2]
            );
        }

        // Verify sharp 90° step drop on row 7, col 4 (stairs_down, sh = 0.18, top half-width = 1.08).
        let sp_down = terrain.spawns[7 * 10 + 4];
        let z_inner = terrain.sample_height(sp_down[0] + 1.07, sp_down[1]);
        let z_outer = terrain.sample_height(sp_down[0] + 1.09, sp_down[1]);
        assert!((z_inner - 7.0 * max_sh).abs() < 1e-12);
        assert!((z_outer - 6.0 * max_sh).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn mesh_stairs_variants_holes_zero_border_and_validation() -> Result<()> {
        // Zero border inverted stairs + holes enabled for both types.
        let cfg = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 7,
            num_rows: 1,
            num_cols: 2,
            tile_size: [6.0, 6.0],
            horizontal_scale: 0.02,
            border_width: 0.0,
            curriculum: false,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: None,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "up_holes".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 0.0,
                            step_height_range: [0.10, 0.15],
                            step_width: 0.40,
                            platform_width: 1.6,
                            holes: true,
                        },
                    ),
                },
                SubTerrainEntry {
                    name: "down_holes".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 0.5,
                        step_height_range: [0.10, 0.15],
                        step_width: 0.40,
                        platform_width: 1.6,
                        holes: true,
                    }),
                },
            ],
        });
        let terrain = cfg.generate()?.expect("boxes");
        let boxes = terrain.as_boxes().expect("expected boxes");
        assert_boxes_non_overlapping(boxes);
        for sp in &terrain.spawns {
            assert!((terrain.sample_height(sp[0], sp[1]) - sp[2]).abs() < 1e-12);
        }
        // With border_width = 0.0, outer edge of inverted stairs tile (col 0: x in [-6, 0]) is at z = 0.
        assert!((terrain.sample_height(-5.9, 0.0) - 0.0).abs() < 1e-12);

        // Mixing Hf* and Mesh* now produces a valid Hybrid terrain.
        let mixed = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 1,
            num_rows: 1,
            num_cols: 2,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.05,
            border_width: 1.0,
            curriculum: false,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: None,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "wave".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::Wave {
                        amplitude: 0.05,
                        num_waves: 2.0,
                        platform_width: 2.0,
                        border_width: 0.25,
                    },
                },
                SubTerrainEntry {
                    name: "stairs".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.05, 0.15],
                        step_width: 0.30,
                        platform_width: 2.0,
                        holes: false,
                    }),
                },
            ],
        });
        let hybrid = mixed.generate()?.expect("hybrid");
        assert!(matches!(hybrid.geometry, TerrainGeometry::Hybrid { .. }));
        assert!(hybrid.as_hfield().is_some());
        assert!(hybrid.as_boxes().is_some());

        // Invalid platform + border exceeding tile_size must be rejected.
        let bad_width = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 1,
            num_rows: 1,
            num_cols: 1,
            tile_size: [4.0, 4.0],
            horizontal_scale: 0.05,
            border_width: 1.0,
            curriculum: false,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: None,
            sub_terrains: vec![SubTerrainEntry {
                name: "too_wide".into(),
                proportion: 1.0,
                cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                    border_width: 1.0,
                    step_height_range: [0.05, 0.15],
                    step_width: 0.30,
                    platform_width: 2.0,
                    holes: false,
                }),
            }],
        });
        assert!(bad_width.validate().is_err());
        Ok(())
    }

    #[test]
    fn new_mesh_archetypes_generate_non_overlapping_watertight_boxes() -> Result<()> {
        let cfg = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 123,
            num_rows: 2,
            num_cols: 7,
            tile_size: [6.0, 6.0],
            horizontal_scale: 0.05,
            border_width: 1.0,
            curriculum: true,
            difficulty_range: [0.2, 1.0],
            difficulty_jitter: false,
            sampler_resolution: Some(0.04),
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "gap".into(),
                    proportion: 1.0,
                    cfg: SubTerrainCfg::MeshGap(MeshGapTerrainCfg {
                        border_width: 0.5,
                        gap_width_range: [0.3, 0.8],
                        platform_width: 1.6,
                        pit_depth: 1.2,
                    }),
                },
                SubTerrainEntry {
                    name: "stones".into(),
                    proportion: 1.0,
                    cfg: SubTerrainCfg::MeshSteppingStones(MeshSteppingStonesTerrainCfg {
                        border_width: 0.4,
                        stone_width_range: [0.35, 0.65],
                        stone_distance_range: [0.15, 0.35],
                        stone_height_max: 0.08,
                        holes_depth: -1.5,
                        platform_width: 1.6,
                    }),
                },
                SubTerrainEntry {
                    name: "rails".into(),
                    proportion: 1.0,
                    cfg: SubTerrainCfg::MeshRails(MeshRailsTerrainCfg {
                        rail_thickness_range: [0.12, 0.25],
                        rail_height_range: [0.06, 0.16],
                        platform_width: 1.6,
                    }),
                },
                SubTerrainEntry {
                    name: "pit_single".into(),
                    proportion: 1.0,
                    cfg: SubTerrainCfg::MeshPit(MeshPitTerrainCfg {
                        pit_depth_range: [0.15, 0.45],
                        platform_width: 2.0,
                        double_pit: false,
                    }),
                },
                SubTerrainEntry {
                    name: "pit_double".into(),
                    proportion: 1.0,
                    cfg: SubTerrainCfg::MeshPit(MeshPitTerrainCfg {
                        pit_depth_range: [0.20, 0.60],
                        platform_width: 1.6,
                        double_pit: true,
                    }),
                },
                SubTerrainEntry {
                    name: "box_single".into(),
                    proportion: 1.0,
                    cfg: SubTerrainCfg::MeshBox(MeshBoxTerrainCfg {
                        box_height_range: [0.15, 0.45],
                        platform_width: 2.0,
                        double_box: false,
                    }),
                },
                SubTerrainEntry {
                    name: "box_double".into(),
                    proportion: 1.0,
                    cfg: SubTerrainCfg::MeshBox(MeshBoxTerrainCfg {
                        box_height_range: [0.20, 0.60],
                        platform_width: 1.6,
                        double_box: true,
                    }),
                },
            ],
        });
        let terrain = cfg.generate()?.expect("boxes");
        let TerrainGeometry::Boxes {
            ref boxes,
            sampler_resolution,
            ..
        } = terrain.geometry
        else {
            panic!("expected Boxes geometry");
        };
        assert!((sampler_resolution - 0.04).abs() < 1e-9);
        assert_boxes_non_overlapping(boxes);
        assert_eq!(terrain.spawns.len(), 14);
        for (idx, sp) in terrain.spawns.iter().enumerate() {
            let sampled = terrain.sample_height(sp[0], sp[1]);
            assert!(
                (sampled - sp[2]).abs() < 1e-12,
                "tile {idx}: sampled {sampled} != spawn {}",
                sp[2]
            );
        }
        // Check pit spawns are depressed and box spawns are elevated on row 1 (difficulty = 1.0).
        assert!((terrain.spawns[7 + 3][2] - (-f64::from(0.45f32))).abs() < 1e-9);
        assert!((terrain.spawns[7 + 4][2] - (-f64::from(0.60f32))).abs() < 1e-9);
        assert!((terrain.spawns[7 + 5][2] - f64::from(0.45f32)).abs() < 1e-9);
        assert!((terrain.spawns[7 + 6][2] - f64::from(0.60f32)).abs() < 1e-9);

        // Verify gap floor is depressed between platform and outer rim on row 1, col 0.
        let gap_sp = terrain.spawns[7];
        assert!((terrain.sample_height(gap_sp[0], gap_sp[1]) - 0.0).abs() < 1e-9);
        assert!(
            (terrain.sample_height(gap_sp[0] + 1.2, gap_sp[1]) - (-f64::from(1.2f32))).abs() < 1e-9
        );
        assert!((terrain.sample_height(gap_sp[0] + 2.5, gap_sp[1]) - 0.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn hybrid_g1_bfm_rough_depresses_hf_under_mesh_tiles_and_preserves_spawns() -> Result<()> {
        let terrain = TerrainCfg::g1_bfm_rough()
            .generate()?
            .expect("g1_bfm_rough produces hybrid terrain");
        let TerrainGeometry::Hybrid {
            ref hfield,
            ref boxes,
        } = terrain.geometry
        else {
            panic!("expected TerrainGeometry::Hybrid");
        };
        assert!(terrain.as_hfield().is_some());
        assert!(terrain.as_boxes().is_some());
        assert_eq!(terrain.spawns.len(), 200);
        assert!((boxes.sampler_resolution - 0.05).abs() < 1e-9);
        assert!(!boxes.boxes.is_empty());

        // Under inverted pyramid stairs (col 3..6), HF must be depressed strictly below the pit spawn
        // so HF never pokes through recessed stairs, while `sample_height` returns the exact box top.
        let inv_stair_sp = terrain.spawns[9 * 20 + 3];
        assert!(
            inv_stair_sp[2] < -0.5,
            "expected deep inverted stair spawn, got {}",
            inv_stair_sp[2]
        );
        let hf_under = hfield.sample_height(inv_stair_sp[0], inv_stair_sp[1]);
        assert!(
            hf_under < inv_stair_sp[2] - 0.05,
            "HF ({hf_under}) must be depressed below inverted stair pit ({})",
            inv_stair_sp[2]
        );
        let hybrid_z = terrain.sample_height(inv_stair_sp[0], inv_stair_sp[1]);
        assert!(
            (hybrid_z - inv_stair_sp[2]).abs() < 1e-9,
            "hybrid sample_height {hybrid_z} != spawn {}",
            inv_stair_sp[2]
        );

        // On HF tile (e.g., col 12: pyramid_slope with platform_width = 2.0), no boxes should cover center.
        let slope_sp = terrain.spawns[9 * 20 + 12];
        assert!(
            boxes.sample_height_opt(slope_sp[0], slope_sp[1]).is_none(),
            "HF tile must not emit boxes"
        );
        assert!((terrain.sample_height(slope_sp[0], slope_sp[1]) - slope_sp[2]).abs() < 1e-9);

        // On Flat tile (col 19), spawn is at z = 0 and no boxes cover it.
        let flat_sp = terrain.spawns[9 * 20 + 19];
        assert!(boxes.sample_height_opt(flat_sp[0], flat_sp[1]).is_none());
        assert!(flat_sp[2].abs() < 1e-6);

        // Check deterministic reproducibility.
        let repeat = TerrainCfg::g1_bfm_rough().generate()?.expect("repeat");
        assert_eq!(terrain.spawns, repeat.spawns);
        assert_eq!(terrain.as_boxes(), repeat.as_boxes());
        Ok(())
    }
}
