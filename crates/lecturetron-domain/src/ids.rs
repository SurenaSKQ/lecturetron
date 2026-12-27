use serde::{Deserialize, Serialize};

macro_rules! string_id {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub struct $name(String);

        impl $name {
            /// Creates an identifier from a stable, non-empty value.
            pub fn new(value: impl Into<String>) -> Option<Self> {
                let value = value.into();
                (!value.trim().is_empty()).then_some(Self(value))
            }

            /// Returns the serialized identifier value.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
    };
}

string_id!(ProjectId, "A stable identifier for a local project.");
string_id!(
    SourceId,
    "A stable identifier for one project audio source."
);
string_id!(RunId, "A stable identifier for one transcription run.");
string_id!(ChunkId, "A stable identifier for one planned audio chunk.");
string_id!(
    RevisionId,
    "A stable identifier for one transcript revision."
);
string_id!(ExportId, "A stable identifier for one export operation.");
