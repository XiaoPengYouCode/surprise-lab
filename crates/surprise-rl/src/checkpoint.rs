use burn::store::{
    bridge,
    burn_pack::{Reader, Scalar, Tensor as PackTensor, Writer},
};
use std::{collections::BTreeMap, path::Path};

use burn::tensor::{Device, Tensor, TensorData};

use crate::network::Parameter;
use crate::optim::{Moment, Optimizer};
use crate::{Error, Learner, PolicySpec, Result, RobotMetadata};

const ROBOT_META_TENSOR: &str = "meta/robot_metadata";
const POLICY_SPEC_TENSOR: &str = "meta/policy_spec";

fn pack_policy_spec(spec: &PolicySpec) -> PackTensor {
    let bytes = serde_json::to_vec(spec).expect("PolicySpec serialization is infallible");
    let len = bytes.len();
    bridge::from_data(
        TensorData::new(bytes, [len]),
        POLICY_SPEC_TENSOR.into(),
        None,
    )
}

fn unpack_policy_spec(files: &BTreeMap<String, PackTensor>) -> Result<PolicySpec> {
    let tensor = entry(files, POLICY_SPEC_TENSOR)?;
    let bytes = bridge::to_data(tensor)?.try_into_vec::<u8>()?;
    let spec: PolicySpec = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Invalid(format!("invalid {POLICY_SPEC_TENSOR}: {e}")))?;
    spec.validate()?;
    Ok(spec)
}

fn pack_robot_metadata(meta: &RobotMetadata) -> PackTensor {
    let payload = format!(
        "robot_id={}\nmodel_hash={}\nlayout_hash={}\nsubsteps={}\n",
        meta.robot_id, meta.model_hash, meta.layout_hash, meta.substeps
    );
    let bytes = payload.into_bytes();
    let len = bytes.len();
    bridge::from_data(
        TensorData::new(bytes, [len]),
        ROBOT_META_TENSOR.into(),
        None,
    )
}

fn unpack_robot_metadata(files: &BTreeMap<String, PackTensor>) -> Result<Option<RobotMetadata>> {
    let Some(tensor) = files.get(ROBOT_META_TENSOR) else {
        return Ok(None);
    };
    let bytes = bridge::to_data(tensor)?.try_into_vec::<u8>()?;
    let text = String::from_utf8(bytes)
        .map_err(|e| Error::Invalid(format!("non-UTF-8 {ROBOT_META_TENSOR}: {e}")))?;
    let mut robot_id = None;
    let mut model_hash = None;
    let mut layout_hash = None;
    let mut substeps = None;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k {
            "robot_id" => robot_id = Some(v.to_owned()),
            "model_hash" => model_hash = Some(v.to_owned()),
            "layout_hash" => layout_hash = Some(v.to_owned()),
            "substeps" => {
                substeps =
                    Some(v.parse::<usize>().map_err(|_| {
                        Error::Invalid(format!("invalid substeps in metadata: {v}"))
                    })?);
            }
            _ => {}
        }
    }
    Ok(Some(RobotMetadata {
        robot_id: robot_id.ok_or_else(|| Error::Invalid("missing robot_id in metadata".into()))?,
        model_hash: model_hash
            .ok_or_else(|| Error::Invalid("missing model_hash in metadata".into()))?,
        layout_hash: layout_hash
            .ok_or_else(|| Error::Invalid("missing layout_hash in metadata".into()))?,
        substeps: substeps.ok_or_else(|| Error::Invalid("missing substeps in metadata".into()))?,
    }))
}

fn entry<'a>(files: &'a BTreeMap<String, PackTensor>, name: &str) -> Result<&'a PackTensor> {
    files
        .get(name)
        .ok_or_else(|| Error::Invalid(format!("missing checkpoint tensor {name}")))
}

/// A Burnpack's header fields and lazily read, named tensors.
pub struct Checkpoint {
    scalars: BTreeMap<String, Scalar>,
    pub tensors: BTreeMap<String, PackTensor>,
}

impl Checkpoint {
    fn new(tensors: Vec<PackTensor>) -> Self {
        Self {
            scalars: BTreeMap::new(),
            tensors: tensors.into_iter().map(|t| (t.name.clone(), t)).collect(),
        }
    }

    pub fn with_scalar(mut self, key: &str, value: Scalar) -> Self {
        self.scalars.insert(key.into(), value);
        self
    }

    pub fn into_writer(self) -> Writer {
        self.scalars.into_iter().fold(
            Writer::new(self.tensors.into_values().collect()).auto_extension(false),
            |writer, (key, value)| writer.with_scalar(&key, value),
        )
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_reader(Reader::from_file_exact(path)?)
    }

    pub fn from_reader(reader: Reader) -> Result<Self> {
        let scalars = reader.scalars().clone();
        let tensors = reader
            .into_tensors()?
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        Ok(Self { scalars, tensors })
    }

    pub fn scalar<T: TryFrom<Scalar>>(&self, name: &str) -> Result<T> {
        let value = self
            .scalars
            .get(name)
            .ok_or_else(|| Error::Invalid(format!("missing checkpoint scalar {name}")))?;
        T::try_from(*value).map_err(|_| Error::Invalid(format!("invalid checkpoint scalar {name}")))
    }

    pub fn optional_scalar<T: TryFrom<Scalar>>(&self, name: &str) -> Result<Option<T>> {
        let Some(value) = self.scalars.get(name) else {
            return Ok(None);
        };
        T::try_from(*value)
            .map(Some)
            .map_err(|_| Error::Invalid(format!("invalid checkpoint scalar {name}")))
    }

    /// Reads the validated [`PolicySpec`] stored in this checkpoint.
    pub fn policy_spec(&self) -> Result<PolicySpec> {
        unpack_policy_spec(&self.tensors)
    }

    /// Reads optional robot/model/layout metadata recorded in this checkpoint.
    pub fn robot_metadata(&self) -> Result<Option<RobotMetadata>> {
        unpack_robot_metadata(&self.tensors)
    }
}

fn restore_weight<const D: usize>(
    files: &BTreeMap<String, PackTensor>,
    name: &str,
    target: &mut Tensor<D>,
) -> Result<()> {
    let tensor = entry(files, name)?;
    if tensor.dtype != target.dtype() || tensor.shape != target.shape() {
        return Err(Error::ShapeMismatch {
            context: "checkpoint weight",
            expected: format!("{:?} ({:?})", target.shape(), target.dtype()),
            actual: format!("{name}: {:?} ({:?})", tensor.shape, tensor.dtype),
        });
    }
    *target = Tensor::from_data(bridge::to_data(tensor)?, (&target.device(), tensor.dtype));
    Ok(())
}

fn pack_optimizer<'a>(
    files: &mut Vec<PackTensor>,
    prefix: &str,
    opt: &Optimizer,
    params: impl Iterator<Item = &'a Parameter>,
) {
    for (param, moment) in params.zip(&opt.state) {
        let name = format!("{prefix}/{}", param.name);
        let m = match moment {
            Moment::Muon(m) => m,
            Moment::Adam(m, v) => {
                files.push(bridge::from_tensor(v, format!("{name}/v"), None));
                m
            }
        };
        files.push(bridge::from_tensor(m, format!("{name}/m"), None));
    }
}

fn restore_optimizer<'a>(
    files: &BTreeMap<String, PackTensor>,
    prefix: &str,
    opt: &mut Optimizer,
    params: impl Iterator<Item = &'a Parameter>,
) -> Result<()> {
    for (param, moment) in params.zip(&mut opt.state) {
        let name = format!("{prefix}/{}", param.name);
        let m = match moment {
            Moment::Muon(m) => m,
            Moment::Adam(m, v) => {
                restore_weight(files, &format!("{name}/v"), v)?;
                m
            }
        };
        restore_weight(files, &format!("{name}/m"), m)?;
    }
    Ok(())
}

impl Learner {
    /// Initializes both actors from the EMA in a training checkpoint.
    ///
    /// Actor network parameter shapes and `robot_id` must match, while critic dimensions and
    /// observation group bindings may differ (allowing flat-ground actors to warm-start
    /// asymmetric rough-terrain critics).
    pub fn load_policy(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let checkpoint = Checkpoint::open(path)?;
        let ckpt_spec = checkpoint.policy_spec()?;
        if !ckpt_spec.actor_weights_compatible(&self.spec) {
            return Err(Error::CheckpointMismatch {
                field: "actor_spec",
                expected: format!("{:?}", self.spec),
                actual: format!("{ckpt_spec:?}"),
            });
        }
        if let (Some(expected), Some(actual)) = (&self.robot, checkpoint.robot_metadata()?)
            && expected.robot_id != actual.robot_id
        {
            return Err(Error::CheckpointMismatch {
                field: "robot_id",
                expected: expected.robot_id.clone(),
                actual: actual.robot_id,
            });
        }
        let mut actor = self.actor.clone();
        for param in actor.params_mut() {
            restore_weight(
                &checkpoint.tensors,
                &format!("ema/{}", param.name),
                &mut param.value,
            )?;
        }
        if let (Some(mean), Some(var)) = (&mut actor.obs_mean, &mut actor.obs_var) {
            restore_weight(&checkpoint.tensors, "ema/obs_mean", mean)?;
            restore_weight(&checkpoint.tensors, "ema/obs_var", var)?;
        }
        self.ema = actor.clone();
        self.actor = actor;
        Ok(())
    }

    /// Saves the learner and optimizer state in a Burnpack file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        Ok(self.checkpoint_writer(Vec::new()).write_to_file(path)?)
    }

    /// Builds the Burnpack writer so the caller can attach training metadata before publishing.
    pub fn checkpoint_writer(&self, tensors: Vec<PackTensor>) -> Writer {
        self.checkpoint(tensors).into_writer()
    }

    pub fn checkpoint(&self, mut tensors: Vec<PackTensor>) -> Checkpoint {
        for (prefix, param) in self
            .actor
            .params()
            .map(|p| ("actor", p))
            .chain(self.ema.params().map(|p| ("ema", p)))
            .chain(self.critic.net.params().map(|p| ("critic", p)))
        {
            tensors.push(bridge::from_tensor(
                &param.value,
                format!("{prefix}/{}", param.name),
                None,
            ));
        }
        if let (Some(mean), Some(var)) = (&self.actor.obs_mean, &self.actor.obs_var) {
            tensors.push(bridge::from_tensor(mean, "actor/obs_mean".into(), None));
            tensors.push(bridge::from_tensor(var, "actor/obs_var".into(), None));
        }
        if let (Some(mean), Some(var)) = (&self.ema.obs_mean, &self.ema.obs_var) {
            tensors.push(bridge::from_tensor(mean, "ema/obs_mean".into(), None));
            tensors.push(bridge::from_tensor(var, "ema/obs_var".into(), None));
        }
        for (name, tensor) in [
            ("critic.mean", &self.critic.mean),
            ("critic.var", &self.critic.var),
        ] {
            tensors.push(bridge::from_tensor(tensor, name.into(), None));
        }
        pack_optimizer(
            &mut tensors,
            "actor_opt",
            &self.actor_opt,
            self.actor.params(),
        );
        pack_optimizer(
            &mut tensors,
            "critic_opt",
            &self.critic_opt,
            self.critic.net.params(),
        );
        tensors.push(pack_policy_spec(&self.spec));
        if let Some(meta) = &self.robot {
            tensors.push(pack_robot_metadata(meta));
        }
        let [key_0, key_1] = self.key.words();
        Checkpoint::new(tensors)
            .with_scalar("seed", self.seed.into())
            .with_scalar("rng.key_0", u64::from(key_0).into())
            .with_scalar("rng.key_1", u64::from(key_1).into())
            .with_scalar("env_steps", self.env_steps.into())
            .with_scalar("iteration", self.iteration.into())
            .with_scalar("actor_opt.count", self.actor_opt.count.into())
            .with_scalar("critic_opt.count", self.critic_opt.count.into())
    }

    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        Self::from_checkpoint(&Checkpoint::open(path)?, device)
    }

    pub fn load_for_robot(
        path: impl AsRef<Path>,
        expected_spec: &PolicySpec,
        expected_meta: Option<&RobotMetadata>,
        device: &Device,
    ) -> Result<Self> {
        Self::from_checkpoint_for_robot(
            &Checkpoint::open(path)?,
            expected_spec,
            expected_meta,
            device,
        )
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint, device: &Device) -> Result<Self> {
        let spec = checkpoint.policy_spec()?;
        let robot = checkpoint.robot_metadata()?;
        let files = &checkpoint.tensors;
        let mut learner = Self::with_spec(checkpoint.scalar("seed")?, spec, device)?;
        learner.robot = robot;
        learner.iteration = checkpoint.scalar("iteration")?;
        learner.env_steps = checkpoint.scalar("env_steps")?;
        let k0 = u32::try_from(checkpoint.scalar::<u64>("rng.key_0")?)
            .map_err(|_| Error::Invalid("invalid checkpoint scalar rng.key_0".into()))?;
        let k1 = u32::try_from(checkpoint.scalar::<u64>("rng.key_1")?)
            .map_err(|_| Error::Invalid("invalid checkpoint scalar rng.key_1".into()))?;
        learner.key = crate::random::Key::from_words([k0, k1]);
        learner.actor_opt.count = checkpoint.scalar("actor_opt.count")?;
        learner.critic_opt.count = checkpoint.scalar("critic_opt.count")?;
        for (prefix, param) in learner
            .actor
            .params_mut()
            .map(|p| ("actor", p))
            .chain(learner.ema.params_mut().map(|p| ("ema", p)))
            .chain(learner.critic.net.params_mut().map(|p| ("critic", p)))
        {
            restore_weight(files, &format!("{prefix}/{}", param.name), &mut param.value)?;
        }
        restore_weight(files, "critic.mean", &mut learner.critic.mean)?;
        restore_weight(files, "critic.var", &mut learner.critic.var)?;
        if let (Some(mean), Some(var)) = (&mut learner.actor.obs_mean, &mut learner.actor.obs_var) {
            restore_weight(files, "actor/obs_mean", mean)?;
            restore_weight(files, "actor/obs_var", var)?;
        }
        if let (Some(mean), Some(var)) = (&mut learner.ema.obs_mean, &mut learner.ema.obs_var) {
            restore_weight(files, "ema/obs_mean", mean)?;
            restore_weight(files, "ema/obs_var", var)?;
        }
        restore_optimizer(
            files,
            "actor_opt",
            &mut learner.actor_opt,
            learner.actor.params(),
        )?;
        restore_optimizer(
            files,
            "critic_opt",
            &mut learner.critic_opt,
            learner.critic.net.params(),
        )?;
        Ok(learner)
    }

    pub fn from_checkpoint_for_robot(
        checkpoint: &Checkpoint,
        expected_spec: &PolicySpec,
        expected_meta: Option<&RobotMetadata>,
        device: &Device,
    ) -> Result<Self> {
        let actual_spec = checkpoint.policy_spec()?;
        if !actual_spec.weights_compatible(expected_spec) {
            return Err(Error::CheckpointMismatch {
                field: "policy_spec",
                expected: format!("{expected_spec:?}"),
                actual: format!("{actual_spec:?}"),
            });
        }
        let actual_meta = checkpoint.robot_metadata()?;
        if let (Some(expected), Some(actual)) = (expected_meta, &actual_meta)
            && expected != actual
        {
            return Err(Error::CheckpointMismatch {
                field: "robot_metadata",
                expected: format!("{expected:?}"),
                actual: format!("{actual:?}"),
            });
        }
        let mut learner = Self::from_checkpoint(checkpoint, device)?;
        learner.spec = expected_spec.clone();
        learner.actor.spec = expected_spec.clone();
        learner.ema.spec = expected_spec.clone();
        if let Some(expected) = expected_meta {
            learner.robot = Some(expected.clone());
        }
        Ok(learner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GOAL_DIM, HISTORY_DIM};
    use burn::tensor::{DType, TensorData};

    #[test]
    fn checkpoint_round_trip_and_ema_policy() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let full = dir.path().join("learner.bpk");
        let device = &Device::flex();
        let mut before = Learner::new(42, device)?;
        let initial_key = before.actor_step_key();
        before.iteration = 3;
        before.env_steps = 17;
        before.actor_opt.count = 7;
        before.critic_opt.count = 13;
        let output = before
            .ema
            .params_mut()
            .find(|parameter| parameter.name == "['dec'][4][0]")
            .unwrap();
        let shape = output.value.dims();
        let data = (0..shape.into_iter().product::<usize>())
            .map(|i| (i as f32 * 0.73).sin() * 0.01)
            .collect();
        output.value = Tensor::from_data(TensorData::new(data, shape), device);

        before.save(&full)?;
        let after = Learner::load(&full, device)?;
        assert_eq!(after.actor_step_key(), initial_key);
        assert_eq!(after.iteration(), before.iteration());
        assert_eq!(after.env_steps, before.env_steps);
        assert_eq!(after.actor_opt.count, before.actor_opt.count);
        assert_eq!(after.critic_opt.count, before.critic_opt.count);
        let history = Tensor::from_data(
            TensorData::new(
                (0..HISTORY_DIM).map(|i| (i as f32 * 0.023).sin()).collect(),
                [1, HISTORY_DIM],
            ),
            device,
        );
        let goal = Tensor::from_data(
            TensorData::new(
                (0..GOAL_DIM).map(|i| (i as f32 * 0.031).cos()).collect(),
                [1, GOAL_DIM],
            ),
            device,
        );
        let expected = before.ema.apply(&history, &goal, DType::F32).into_data();
        assert!(
            expected
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .any(|value| value.abs() > 1e-3)
        );
        assert_eq!(after.eval_act(&history, &goal)?.into_data(), expected);
        let mut fresh = Learner::new(1, device)?;
        fresh.load_policy(&full)?;
        assert_eq!(fresh.eval_act(&history, &goal)?.into_data(), expected);
        assert_eq!(
            fresh.actor.apply(&history, &goal, DType::F32).into_data(),
            expected
        );
        Ok(())
    }

    #[test]
    fn checkpoint_round_trip_validates_policy_spec_and_robot_metadata() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rp1_learner.bpk");
        let device = &Device::flex();
        let spec = PolicySpec::for_joints(28);
        let meta = RobotMetadata {
            robot_id: "rp1".into(),
            model_hash: "0123456789abcdef0123456789abcdef".into(),
            layout_hash: "fedcba9876543210fedcba9876543210".into(),
            substeps: 4,
        };
        let learner =
            Learner::with_spec(11, spec.clone(), device)?.with_robot_metadata(meta.clone());
        learner.save(&path)?;

        let restored = Learner::load_for_robot(&path, &spec, Some(&meta), device)?;
        assert_eq!(restored.spec(), &spec);
        assert_eq!(restored.robot_metadata(), Some(&meta));

        // Mismatched layout_hash must be rejected.
        let bad_meta = RobotMetadata {
            layout_hash: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
            ..meta.clone()
        };
        assert!(Learner::load_for_robot(&path, &spec, Some(&bad_meta), device).is_err());

        // Mismatched policy spec (e.g. G1 29-DoF) must be rejected.
        assert!(Learner::load_for_robot(&path, &PolicySpec::g1(), None, device).is_err());
        Ok(())
    }

    #[test]
    fn checkpoint_spec_round_trip_and_load_policy_validation() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let device = &Device::flex();

        let path = dir.path().join("custom_hidden.bpk");
        let spec = PolicySpec::feed_forward(12, 16, 4)
            .with_actor_hidden([64, 32, 0])
            .with_critic_hidden([48, 24, 12])
            .with_obs_norm(true);
        Learner::with_spec(5, spec.clone(), device)?.save(&path)?;
        let loaded = Learner::load(&path, device)?;
        assert_eq!(loaded.spec(), &spec);

        // load_policy rejects mismatched actor_hidden, recurrent_hidden, or obs_norm.
        let mut wrong_hidden =
            Learner::with_spec(6, spec.clone().with_actor_hidden([64, 16, 0]), device)?;
        assert!(wrong_hidden.load_policy(&path).is_err());
        let mut wrong_norm = Learner::with_spec(6, spec.with_obs_norm(false), device)?;
        assert!(wrong_norm.load_policy(&path).is_err());
        let mut wrong_rec = Learner::with_spec(
            6,
            PolicySpec::recurrent(12, 16, 4, 8)
                .with_actor_hidden([64, 32, 0])
                .with_obs_norm(true),
            device,
        )?;
        assert!(wrong_rec.load_policy(&path).is_err());

        // load_policy allows different critic_dim and critic_hidden.
        let mut rough = Learner::with_spec(
            6,
            PolicySpec::feed_forward(12, 32, 4)
                .with_actor_hidden([64, 32, 0])
                .with_critic_hidden([96, 48, 0])
                .with_obs_norm(true),
            device,
        )?;
        rough.load_policy(&path)?;
        Ok(())
    }
}
