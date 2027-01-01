//! Burnpack checkpoint serialization and deserialization for any [`Learner<P>`].

use burn::store::{
    bridge,
    burn_pack::{Reader, Scalar, Tensor as PackTensor, Writer},
};
use burn::tensor::{Device, Tensor, TensorData};
use serde::{Serialize, de::DeserializeOwned};
use std::{collections::BTreeMap, path::Path};

use crate::nn::Parameter;
use crate::optim::{Moment, Optimizer};
use crate::policy::{ActorPolicy, PolicySpec};
use crate::{Error, Learner, Result, RobotMetadata};

const ROBOT_META_TENSOR: &str = "meta/robot_metadata";
const POLICY_SPEC_TENSOR: &str = "meta/policy_spec";

fn pack_policy_spec<A: Serialize>(spec: &PolicySpec<A>) -> Result<PackTensor> {
    let bytes = serde_json::to_vec(spec)
        .map_err(|e| Error::Invalid(format!("failed to serialize {POLICY_SPEC_TENSOR}: {e}")))?;
    let len = bytes.len();
    Ok(bridge::from_data(
        TensorData::new(bytes, [len]),
        POLICY_SPEC_TENSOR.into(),
        None,
    ))
}

fn unpack_policy_spec<A: DeserializeOwned>(
    files: &BTreeMap<String, PackTensor>,
) -> Result<PolicySpec<A>> {
    let tensor = entry(files, POLICY_SPEC_TENSOR)?;
    let bytes = bridge::to_data(tensor)?.try_into_vec::<u8>()?;
    serde_json::from_slice(&bytes)
        .map_err(|e| Error::Invalid(format!("invalid {POLICY_SPEC_TENSOR}: {e}")))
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

/// Restores a 1D tensor by `name` from checkpoint `files` into `target`.
pub fn restore_weight_1d(
    files: &BTreeMap<String, PackTensor>,
    name: &str,
    target: &mut Tensor<1>,
) -> Result<()> {
    restore_weight(files, name, target)
}

fn restore_weight<const D: usize>(
    files: &BTreeMap<String, PackTensor>,
    name: &str,
    target: &mut Tensor<D>,
) -> Result<()> {
    let data = bridge::to_data(entry(files, name)?)?;
    if data.shape().as_slice() != target.dims().as_slice() {
        return Err(Error::ShapeMismatch {
            context: "checkpoint tensor",
            expected: format!("{:?}", target.dims()),
            actual: format!("{:?}", data.shape()),
        });
    }
    *target = Tensor::from_data(data, &target.device());
    Ok(())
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
            tensors: tensors
                .into_iter()
                .map(|tensor| (tensor.name.clone(), tensor))
                .collect(),
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let reader = Reader::from_file(path)?;
        Ok(Self {
            scalars: reader.scalars().clone(),
            tensors: reader
                .into_tensors()?
                .into_iter()
                .map(|tensor| (tensor.name.clone(), tensor))
                .collect(),
        })
    }

    pub fn with_scalar(mut self, name: impl Into<String>, value: Scalar) -> Self {
        self.scalars.insert(name.into(), value);
        self
    }

    pub fn scalar<T: TryFrom<Scalar>>(&self, name: &str) -> Result<T> {
        self.scalars
            .get(name)
            .cloned()
            .and_then(|value| value.try_into().ok())
            .ok_or_else(|| Error::Invalid(format!("missing checkpoint scalar {name}")))
    }

    /// Reads the [`PolicySpec`] stored in `meta/policy_spec`.
    pub fn policy_spec<A: DeserializeOwned>(&self) -> Result<PolicySpec<A>> {
        unpack_policy_spec(&self.tensors)
    }

    /// Reads the optional [`RobotMetadata`] stored in `meta/robot_metadata`.
    pub fn robot_metadata(&self) -> Result<Option<RobotMetadata>> {
        unpack_robot_metadata(&self.tensors)
    }

    pub fn into_writer(self) -> Writer {
        self.scalars.into_iter().fold(
            Writer::new(self.tensors.into_values().collect()),
            |writer, (k, v)| writer.with_scalar(&k, v),
        )
    }
}

fn pack_optimizer<'a>(
    tensors: &mut Vec<PackTensor>,
    prefix: &str,
    opt: &Optimizer,
    params: impl IntoIterator<Item = &'a Parameter>,
) {
    for (moment, param) in opt.state.iter().zip(params) {
        match moment {
            Moment::Muon(m) => {
                tensors.push(bridge::from_tensor(
                    m,
                    format!("{prefix}/m/{}", param.name),
                    None,
                ));
            }
            Moment::Adam(m, v) => {
                tensors.push(bridge::from_tensor(
                    m,
                    format!("{prefix}/m/{}", param.name),
                    None,
                ));
                tensors.push(bridge::from_tensor(
                    v,
                    format!("{prefix}/v/{}", param.name),
                    None,
                ));
            }
        }
    }
}

fn restore_optimizer<'a>(
    files: &BTreeMap<String, PackTensor>,
    prefix: &str,
    opt: &mut Optimizer,
    params: impl IntoIterator<Item = &'a Parameter>,
) -> Result<()> {
    for (moment, param) in opt.state.iter_mut().zip(params) {
        match moment {
            Moment::Muon(m) => restore_weight(files, &format!("{prefix}/m/{}", param.name), m)?,
            Moment::Adam(m, v) => {
                restore_weight(files, &format!("{prefix}/m/{}", param.name), m)?;
                restore_weight(files, &format!("{prefix}/v/{}", param.name), v)?;
            }
        }
    }
    Ok(())
}

impl<P: ActorPolicy> Learner<P> {
    /// Initializes both live and EMA actors from the EMA weights in a training checkpoint.
    ///
    /// Actor parameter shapes and `robot_id` must match, while critic dimensions and observation
    /// group bindings may differ (allowing flat-ground actors to warm-start asymmetric critics).
    pub fn load_policy(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let checkpoint = Checkpoint::open(path)?;
        let ckpt_spec: PolicySpec<P::Spec> = checkpoint.policy_spec()?;
        ckpt_spec.validate_for::<P>()?;
        if !ckpt_spec.actor_weights_compatible::<P>(&self.spec) {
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
        actor.restore_extra_state("ema", &checkpoint.tensors)?;
        self.ema = actor.clone();
        self.actor = actor;
        Ok(())
    }

    /// Saves the learner and optimizer state in a Burnpack file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        Ok(self.checkpoint_writer(Vec::new())?.write_to_file(path)?)
    }

    /// Builds the Burnpack writer so the caller can attach training metadata before publishing.
    pub fn checkpoint_writer(&self, tensors: Vec<PackTensor>) -> Result<Writer> {
        Ok(self.checkpoint(tensors)?.into_writer())
    }

    pub fn checkpoint(&self, mut tensors: Vec<PackTensor>) -> Result<Checkpoint> {
        for (prefix, param) in self
            .actor
            .params()
            .into_iter()
            .map(|p| ("actor", p))
            .chain(self.ema.params().into_iter().map(|p| ("ema", p)))
            .chain(self.critic.net.params().map(|p| ("critic", p)))
        {
            tensors.push(bridge::from_tensor(
                &param.value,
                format!("{prefix}/{}", param.name),
                None,
            ));
        }
        for (name, tensor) in self.actor.extra_state_tensors() {
            tensors.push(bridge::from_tensor(&tensor, format!("actor/{name}"), None));
        }
        for (name, tensor) in self.ema.extra_state_tensors() {
            tensors.push(bridge::from_tensor(&tensor, format!("ema/{name}"), None));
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
        tensors.push(pack_policy_spec(&self.spec)?);
        if let Some(meta) = &self.robot {
            tensors.push(pack_robot_metadata(meta));
        }
        let [key_0, key_1] = self.key.words();
        Ok(Checkpoint::new(tensors)
            .with_scalar("seed", self.seed.into())
            .with_scalar("rng.key_0", u64::from(key_0).into())
            .with_scalar("rng.key_1", u64::from(key_1).into())
            .with_scalar("env_steps", self.env_steps.into())
            .with_scalar("iteration", self.iteration.into())
            .with_scalar("actor_opt.count", self.actor_opt.count.into())
            .with_scalar("critic_opt.count", self.critic_opt.count.into()))
    }

    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        Self::from_checkpoint(&Checkpoint::open(path)?, device)
    }

    pub fn load_for_robot(
        path: impl AsRef<Path>,
        expected_spec: &PolicySpec<P::Spec>,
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
        let spec: PolicySpec<P::Spec> = checkpoint.policy_spec()?;
        spec.validate_for::<P>()?;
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
            .into_iter()
            .map(|p| ("actor", p))
            .chain(learner.ema.params_mut().into_iter().map(|p| ("ema", p)))
            .chain(learner.critic.net.params_mut().map(|p| ("critic", p)))
        {
            restore_weight(files, &format!("{prefix}/{}", param.name), &mut param.value)?;
        }
        restore_weight(files, "critic.mean", &mut learner.critic.mean)?;
        restore_weight(files, "critic.var", &mut learner.critic.var)?;
        learner.actor.restore_extra_state("actor", files)?;
        learner.ema.restore_extra_state("ema", files)?;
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
        expected_spec: &PolicySpec<P::Spec>,
        expected_meta: Option<&RobotMetadata>,
        device: &Device,
    ) -> Result<Self> {
        let actual_spec: PolicySpec<P::Spec> = checkpoint.policy_spec()?;
        actual_spec.validate_for::<P>()?;
        if !actual_spec.weights_compatible::<P>(expected_spec) {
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
        learner.actor.set_spec(expected_spec.actor.clone());
        learner.ema.set_spec(expected_spec.actor.clone());
        if let Some(expected) = expected_meta {
            learner.robot = Some(expected.clone());
        }
        Ok(learner)
    }
}
