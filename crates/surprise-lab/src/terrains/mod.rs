//! Procedural terrain generator configuration and compiled terrain representations.

pub mod sampler;
pub mod terrain_generator_cfg;

pub use sampler::TerrainSampler;
pub use terrain_generator_cfg::{
    BoxTerrainGeometry, GeneratedTerrain, HeightFieldGeometry, MeshBoxTerrainCfg,
    MeshDiscreteBoxesTerrainCfg, MeshGapTerrainCfg, MeshInvertedPyramidStairsTerrainCfg,
    MeshPitTerrainCfg, MeshPyramidStairsTerrainCfg, MeshRailsTerrainCfg, MeshRandomGridTerrainCfg,
    MeshSteppingStonesTerrainCfg, MeshVariableStairsTerrainCfg, SubTerrainCfg, SubTerrainEntry,
    TerrainBox, TerrainCfg, TerrainGeneratorCfg, TerrainGeometry,
};
