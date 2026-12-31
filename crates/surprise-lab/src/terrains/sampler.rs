//! On-device differentiable heightfield sampler (`TerrainSampler`).

use crate::error::{Error, Result};
use crate::terrains::{GeneratedTerrain, TerrainGeometry};
use crate::utils::geometry::part;
use burn::tensor::{Device, Tensor, TensorData};

/// On-device differentiable heightfield sampler (`[N, P]` world `(x, y)` -> `[N, P]` surface Z).
#[derive(Clone)]
pub struct TerrainSampler {
    flat_z: Tensor<1>,
    flat_z_raw: Tensor<1>,
    nrow: usize,
    ncol: usize,
    rx: f64,
    ry: f64,
    inv_dx: f64,
    inv_dy: f64,
}

impl TerrainSampler {
    pub fn from_generated(terrain: &GeneratedTerrain, device: &Device) -> Result<Self> {
        match &terrain.geometry {
            TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => {
                if *nrow < 2 || *ncol < 2 {
                    return Err(Error::InvalidConfig {
                        field: "terrain.grid",
                        reason: format!(
                            "TerrainSampler requires nrow >= 2 and ncol >= 2, got {nrow}x{ncol}"
                        ),
                    });
                }
                let expected_len = nrow.saturating_mul(*ncol);
                if data.len() != expected_len {
                    return Err(Error::ShapeMismatch {
                        context: "TerrainSampler::from_generated",
                        expected: format!("len {expected_len} ({nrow}x{ncol})"),
                        actual: format!("len {}", data.len()),
                    });
                }
                let min_z = pos[2];
                let elev_z = size[2];
                let world_z: Vec<f32> = data
                    .iter()
                    .map(|&v| (min_z + f64::from(v) * elev_z) as f32)
                    .collect();
                let rx = size[0].max(1e-12);
                let ry = size[1].max(1e-12);
                let inv_dx = ((*ncol - 1) as f64) / (2.0 * rx);
                let inv_dy = ((*nrow - 1) as f64) / (2.0 * ry);
                let len = world_z.len();
                let flat_z = Tensor::from_data(TensorData::new(world_z, [len]), device);
                let flat_z_raw = flat_z.clone().without_autodiff();
                Ok(Self {
                    flat_z,
                    flat_z_raw,
                    nrow: *nrow,
                    ncol: *ncol,
                    rx,
                    ry,
                    inv_dx,
                    inv_dy,
                })
            }
            TerrainGeometry::Boxes {
                boxes,
                half_extents_xy,
                min_z,
                sampler_resolution,
                ..
            } => {
                let rx = half_extents_xy[0];
                let ry = half_extents_xy[1];
                if !rx.is_finite() || !ry.is_finite() || rx <= 0.0 || ry <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terrain.half_extents_xy",
                        reason: format!(
                            "TerrainSampler requires finite positive half_extents_xy, got {half_extents_xy:?}"
                        ),
                    });
                }
                if !sampler_resolution.is_finite() || *sampler_resolution <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terrain.sampler_resolution",
                        reason: format!(
                            "TerrainSampler requires finite positive sampler_resolution, got {sampler_resolution}"
                        ),
                    });
                }
                let res = sampler_resolution.max(0.01);
                let ncol = ((2.0 * rx / res).round() as usize + 1).max(2);
                let nrow = ((2.0 * ry / res).round() as usize + 1).max(2);
                let inv_dx = ((ncol - 1) as f64) / (2.0 * rx);
                let inv_dy = ((nrow - 1) as f64) / (2.0 * ry);
                let mut world_z = vec![*min_z as f32; nrow * ncol];
                const EPS: f64 = 1e-9;
                for b in boxes {
                    let [x0, y0, _, x1, y1, z_top] = b.to_aabb();
                    let c_lo_f = ((x0 + rx) * inv_dx - EPS).ceil();
                    let c_hi_f = ((x1 + rx) * inv_dx + EPS).floor();
                    let r_lo_f = ((y0 + ry) * inv_dy - EPS).ceil();
                    let r_hi_f = ((y1 + ry) * inv_dy + EPS).floor();
                    if c_hi_f < 0.0 || r_hi_f < 0.0 {
                        continue;
                    }
                    let c_lo = (c_lo_f.max(0.0) as usize).min(ncol);
                    let c_hi = (c_hi_f.max(0.0) as usize).min(ncol - 1);
                    let r_lo = (r_lo_f.max(0.0) as usize).min(nrow);
                    let r_hi = (r_hi_f.max(0.0) as usize).min(nrow - 1);
                    if c_lo > c_hi || r_lo > r_hi {
                        continue;
                    }
                    let z_top_f32 = z_top as f32;
                    for r in r_lo..=r_hi {
                        let row_off = r * ncol;
                        for c in c_lo..=c_hi {
                            let cell = &mut world_z[row_off + c];
                            if z_top_f32 > *cell {
                                *cell = z_top_f32;
                            }
                        }
                    }
                }
                let len = world_z.len();
                let flat_z = Tensor::from_data(TensorData::new(world_z, [len]), device);
                let flat_z_raw = flat_z.clone().without_autodiff();
                Ok(Self {
                    flat_z,
                    flat_z_raw,
                    nrow,
                    ncol,
                    rx,
                    ry,
                    inv_dx,
                    inv_dy,
                })
            }
            TerrainGeometry::Hybrid { hfield, boxes } => {
                if hfield.nrow < 2 || hfield.ncol < 2 {
                    return Err(Error::InvalidConfig {
                        field: "terrain.grid",
                        reason: format!(
                            "TerrainSampler requires nrow >= 2 and ncol >= 2, got {}x{}",
                            hfield.nrow, hfield.ncol
                        ),
                    });
                }
                let expected_len = hfield.nrow.saturating_mul(hfield.ncol);
                if hfield.data.len() != expected_len {
                    return Err(Error::ShapeMismatch {
                        context: "TerrainSampler::from_generated",
                        expected: format!("len {expected_len} ({}x{})", hfield.nrow, hfield.ncol),
                        actual: format!("len {}", hfield.data.len()),
                    });
                }
                let rx = hfield.size[0].max(1e-12);
                let ry = hfield.size[1].max(1e-12);
                if !boxes.sampler_resolution.is_finite() || boxes.sampler_resolution <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terrain.sampler_resolution",
                        reason: format!(
                            "TerrainSampler requires finite positive sampler_resolution, got {}",
                            boxes.sampler_resolution
                        ),
                    });
                }
                let res = boxes.sampler_resolution.max(0.01);
                let ncol = ((2.0 * rx / res).round() as usize + 1).max(2);
                let nrow = ((2.0 * ry / res).round() as usize + 1).max(2);
                let inv_dx = ((ncol - 1) as f64) / (2.0 * rx);
                let inv_dy = ((nrow - 1) as f64) / (2.0 * ry);
                let dx = (2.0 * rx) / ((ncol - 1) as f64);
                let dy = (2.0 * ry) / ((nrow - 1) as f64);

                let mut world_z = Vec::with_capacity(nrow * ncol);
                for r in 0..nrow {
                    let y = -ry + (r as f64) * dy;
                    for c in 0..ncol {
                        let x = -rx + (c as f64) * dx;
                        world_z.push(hfield.sample_height(x, y) as f32);
                    }
                }

                const EPS: f64 = 1e-9;
                for b in &boxes.boxes {
                    let [x0, y0, _, x1, y1, z_top] = b.to_aabb();
                    let c_lo_f = ((x0 + rx) * inv_dx - EPS).ceil();
                    let c_hi_f = ((x1 + rx) * inv_dx + EPS).floor();
                    let r_lo_f = ((y0 + ry) * inv_dy - EPS).ceil();
                    let r_hi_f = ((y1 + ry) * inv_dy + EPS).floor();
                    if c_hi_f < 0.0 || r_hi_f < 0.0 {
                        continue;
                    }
                    let c_lo = (c_lo_f.max(0.0) as usize).min(ncol);
                    let c_hi = (c_hi_f.max(0.0) as usize).min(ncol - 1);
                    let r_lo = (r_lo_f.max(0.0) as usize).min(nrow);
                    let r_hi = (r_hi_f.max(0.0) as usize).min(nrow - 1);
                    if c_lo > c_hi || r_lo > r_hi {
                        continue;
                    }
                    let z_top_f32 = z_top as f32;
                    for r in r_lo..=r_hi {
                        let row_off = r * ncol;
                        for c in c_lo..=c_hi {
                            let cell = &mut world_z[row_off + c];
                            if z_top_f32 > *cell {
                                *cell = z_top_f32;
                            }
                        }
                    }
                }

                let len = world_z.len();
                let flat_z = Tensor::from_data(TensorData::new(world_z, [len]), device);
                let flat_z_raw = flat_z.clone().without_autodiff();
                Ok(Self {
                    flat_z,
                    flat_z_raw,
                    nrow,
                    ncol,
                    rx,
                    ry,
                    inv_dx,
                    inv_dy,
                })
            }
        }
    }

    fn sample_xy_with_grid(&self, flat_z: &Tensor<1>, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        let [n, p] = x.dims();
        let m = n * p;
        let max_c = (self.ncol.saturating_sub(1)) as f64 - 1e-4;
        let max_r = (self.nrow.saturating_sub(1)) as f64 - 1e-4;
        let fx =
            ((x.reshape([m]).clamp(-self.rx, self.rx) + self.rx) * self.inv_dx).clamp(0.0, max_c);
        let fy =
            ((y.reshape([m]).clamp(-self.ry, self.ry) + self.ry) * self.inv_dy).clamp(0.0, max_r);
        let c = fx
            .clone()
            .int()
            .clamp(0, i64::try_from(self.ncol.saturating_sub(2)).unwrap_or(0));
        let r = fy
            .clone()
            .int()
            .clamp(0, i64::try_from(self.nrow.saturating_sub(2)).unwrap_or(0));
        let u = fx - c.clone().float();
        let v = fy - r.clone().float();
        let ncol_i = i64::try_from(self.ncol).unwrap_or(1);
        let idx00 = r * ncol_i + c;
        let z00 = flat_z.clone().select(0, idx00.clone());
        let z10 = flat_z.clone().select(0, idx00.clone() + 1);
        let z01 = flat_z.clone().select(0, idx00.clone() + ncol_i);
        let z11 = flat_z.clone().select(0, idx00 + (ncol_i + 1));
        let hx0 = z00.clone() + u.clone() * (z10 - z00);
        let hx1 = z01.clone() + u * (z11 - z01);
        (hx0.clone() + v * (hx1 - hx0)).reshape([n, p])
    }

    /// Samples world surface Z at batched `(x, y)` coordinates of shape `[N, P]` on-device.
    pub fn sample_xy(&self, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        self.sample_xy_with_grid(&self.flat_z, x, y)
    }

    /// Non-differentiable fast path sampling world surface Z strictly outside Burn's autodiff
    /// backend (zero autodiff dispatch/tape overhead). Always returns a non-autodiff tensor.
    pub fn sample_xy_raw(&self, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        self.sample_xy_with_grid(&self.flat_z_raw, x.without_autodiff(), y.without_autodiff())
    }

    /// Fast nearest-neighbor non-differentiable terrain height lookup strictly outside Burn's
    /// autodiff backend (1 gather instead of 4-corner bilinear interpolation).
    pub fn sample_xy_nearest_raw(&self, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        let [n, p] = x.dims();
        let m = n * p;
        let max_c = i64::try_from(self.ncol.saturating_sub(1)).unwrap_or(0);
        let max_r = i64::try_from(self.nrow.saturating_sub(1)).unwrap_or(0);
        let ncol_i = i64::try_from(self.ncol).unwrap_or(1);
        let c = ((x.without_autodiff().reshape([m]) + self.rx) * self.inv_dx + 0.5)
            .int()
            .clamp(0, max_c);
        let r = ((y.without_autodiff().reshape([m]) + self.ry) * self.inv_dy + 0.5)
            .int()
            .clamp(0, max_r);
        let idx = r * ncol_i + c;
        self.flat_z_raw.clone().select(0, idx).reshape([n, p])
    }

    /// Samples world surface Z directly underneath each robot root `[N, 1]`.
    pub fn root_ground_z(&self, qpos: &Tensor<2>) -> Tensor<2> {
        self.sample_xy(part(qpos, 0, 1), part(qpos, 1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats_2d(t: Tensor<2>) -> Result<Vec<f32>> {
        t.try_into_data()
            .map_err(|e| Error::Invalid(format!("{e:?}")))?
            .try_into_vec::<f32>()
            .map_err(|e| Error::Invalid(format!("{e:?}")))
    }

    #[test]
    fn terrain_sampler_rasterizes_box_stairs_accurately() -> Result<()> {
        use crate::terrains::TerrainCfg;

        let dev = Device::flex();
        let terrain = TerrainCfg::stairs_locomotion()
            .generate()?
            .ok_or_else(|| Error::Invalid("expected stairs terrain".into()))?;
        let sampler = TerrainSampler::from_generated(&terrain, &dev)?;
        assert_eq!(sampler.ncol, 4201);
        assert_eq!(sampler.nrow, 3401);

        let n = terrain.spawns.len();
        let xs: Vec<f32> = terrain.spawns.iter().map(|s| s[0] as f32).collect();
        let ys: Vec<f32> = terrain.spawns.iter().map(|s| s[1] as f32).collect();
        let x_t = Tensor::from_data(TensorData::new(xs, [n, 1]), &dev);
        let y_t = Tensor::from_data(TensorData::new(ys, [n, 1]), &dev);
        let sampled = floats_2d(sampler.sample_xy(x_t, y_t))?;
        for (i, (got, sp)) in sampled.iter().zip(&terrain.spawns).enumerate() {
            assert!(
                (f64::from(*got) - sp[2]).abs() < 1e-5,
                "spawn[{i}] mismatch: sampled={got}, exact={}",
                sp[2]
            );
        }

        // Verify step tread interiors on row 7, col 4 (stairs_down, sh=0.18, top half-width=1.08, step_width=0.32).
        let sp_down = terrain.spawns[7 * 10 + 4];
        let offsets = [0.0f64, 1.00, 1.24, 1.56, 3.50];
        let expected = [7.0 * 0.18, 7.0 * 0.18, 6.0 * 0.18, 5.0 * 0.18, 0.0];
        let ox: Vec<f32> = offsets.iter().map(|d| (sp_down[0] + d) as f32).collect();
        let oy = vec![sp_down[1] as f32; offsets.len()];
        let got_steps = floats_2d(sampler.sample_xy(
            Tensor::from_data(TensorData::new(ox, [1, offsets.len()]), &dev),
            Tensor::from_data(TensorData::new(oy, [1, offsets.len()]), &dev),
        ))?;
        for (k, (got, exp)) in got_steps.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(*got) - exp).abs() < 1e-4,
                "step sample {k}: got={got}, exp={exp}"
            );
        }
        Ok(())
    }

    #[test]
    fn terrain_sampler_handles_hybrid_hf_and_boxes() -> Result<()> {
        use crate::terrains::{
            MeshBoxTerrainCfg, SubTerrainCfg, SubTerrainEntry, TerrainCfg, TerrainGeneratorCfg,
        };

        let dev = Device::flex();
        let cfg = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 11,
            num_rows: 1,
            num_cols: 2,
            tile_size: [6.0, 6.0],
            horizontal_scale: 0.1,
            border_width: 1.0,
            curriculum: false,
            difficulty_range: [0.0, 1.0],
            difficulty_jitter: false,
            sampler_resolution: Some(0.05),
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "slope".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::PyramidSloped {
                        slope_range: [0.2, 0.2],
                        platform_width: 2.0,
                        inverted: false,
                        border_width: 0.2,
                    },
                },
                SubTerrainEntry {
                    name: "box_tile".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshBox(MeshBoxTerrainCfg {
                        box_height_range: [0.35, 0.35],
                        platform_width: 2.0,
                        double_box: false,
                    }),
                },
            ],
        });
        let terrain = cfg.generate()?.expect("hybrid");
        let sampler = TerrainSampler::from_generated(&terrain, &dev)?;
        let xs: Vec<f32> = terrain.spawns.iter().map(|s| s[0] as f32).collect();
        let ys: Vec<f32> = terrain.spawns.iter().map(|s| s[1] as f32).collect();
        let got = floats_2d(sampler.sample_xy_raw(
            Tensor::from_data(TensorData::new(xs, [2, 1]), &dev),
            Tensor::from_data(TensorData::new(ys, [2, 1]), &dev),
        ))?;
        assert!((f64::from(got[0]) - terrain.spawns[0][2]).abs() < 1e-3);
        assert!((f64::from(got[1]) - 0.35).abs() < 1e-4);
        Ok(())
    }
}
