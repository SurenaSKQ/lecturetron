//! Backend-neutral records shared by LectureTron workflows and adapters.

mod engine;
mod ids;
mod transcript;

pub use engine::{
    ComputeApi, ComputeDevice, DeviceKind, DevicePreference, EngineCapabilities, EngineDescriptor,
    EngineId, EngineSetting, LanguageSupport, ModelId, TimingSupport,
};
pub use ids::{ChunkId, ExportId, ProjectId, RevisionId, RunId, SourceId};
pub use transcript::{DomainError, Segment, SegmentId, Word};
