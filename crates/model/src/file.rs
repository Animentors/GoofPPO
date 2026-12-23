use std::{borrow::Cow, collections::HashMap, path::Path};

use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors, View};

use crate::{NetSpec, Weights};

const KEY: &str = "goofppo";

struct Tensor<'a> {
    shape: Vec<usize>,
    data: &'a [f32],
}

impl View for Tensor<'_> {
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        bytemuck::cast_slice(self.data).into()
    }
    fn data_len(&self) -> usize {
        size_of_val(self.data)
    }
}

/// Write named arrays to a `.safetensors` file with `meta` in its header.
///
/// The file is written next to the target and renamed, so a crash never leaves half a file.
pub fn save_tensors(path: &Path, tensors: &[(String, Vec<usize>, &[f32])], meta: String) -> Result<()> {
    let views = tensors.iter().map(|(name, shape, data)| (name.clone(), Tensor { shape: shape.clone(), data }));
    let bytes = safetensors::serialize(views, Some(HashMap::from([(KEY.to_string(), meta)])))?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("could not write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("could not write {}", path.display()))
}

/// Read every array of a file written by [`save_tensors`], and its `meta`.
pub fn load_tensors(path: &Path) -> Result<(HashMap<String, Vec<f32>>, String)> {
    let bytes = std::fs::read(path).with_context(|| format!("could not read {}", path.display()))?;
    let (_, header) = SafeTensors::read_metadata(&bytes)?;
    let meta = header.metadata().as_ref().and_then(|m| m.get(KEY));
    let meta = meta.with_context(|| format!("{} was not saved by goofppo", path.display()))?.clone();
    let floats = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let tensors = SafeTensors::deserialize(&bytes)?.iter().map(|(name, t)| (name.to_string(), floats(t.data()))).collect();
    Ok((tensors, meta))
}

/// Save a network with its layout.
pub fn save_weights(path: &Path, spec: &NetSpec, weights: &Weights) -> Result<()> {
    let tensors: Vec<_> = spec.layers.iter().zip(weights).map(|(l, w)| (l.name.clone(), vec![l.inputs, l.cols()], w.as_slice())).collect();
    save_tensors(path, &tensors, serde_json::to_string(spec)?)
}

pub fn load_weights(path: &Path) -> Result<(NetSpec, Weights)> {
    let (mut tensors, meta) = load_tensors(path)?;
    let spec: NetSpec = serde_json::from_str(&meta)?;
    let mut weights = Weights::new();
    for layer in &spec.layers {
        let data = tensors.remove(&layer.name).with_context(|| format!("{} is missing layer {}", path.display(), layer.name))?;
        ensure!(data.len() == layer.len(), "{} has the wrong size", layer.name);
        weights.push(data);
    }
    Ok((spec, weights))
}

/// Where each of today's inputs was in the observation that `spec` was made for, if it was a smaller
/// one. `before` lists the earlier sizes with these places.
pub fn older_places<'a>(spec: &NetSpec, before: &'a [(usize, Vec<Option<usize>>)]) -> Option<&'a [Option<usize>]> {
    before.iter().find(|(size, place)| spec.obs == *size && place.len() != *size).map(|(_, place)| place.as_slice())
}

/// [`load_weights`] for an observation that has grown. An older network is widened, and still plays the
/// same.
pub fn load_fitting(path: &Path, before: &[(usize, Vec<Option<usize>>)]) -> Result<(NetSpec, Weights)> {
    let (spec, weights) = load_weights(path)?;
    Ok(match older_places(&spec, before) {
        Some(place) => (spec.widened(place), spec.widen(&weights, place)),
        None => (spec, weights),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelConfig;

    #[test]
    fn round_trip() {
        let spec = NetSpec::new(&ModelConfig::default(), 112, 90).unwrap();
        let weights = spec.init(1);
        let path = std::env::temp_dir().join(format!("goofppo-{}.safetensors", std::process::id()));
        save_weights(&path, &spec, &weights).unwrap();
        let (spec2, weights2) = load_weights(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(spec, spec2);
        assert_eq!(weights, weights2);
    }
}
