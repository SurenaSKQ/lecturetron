use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Mutex, OnceLock};

use serde::Serialize;

/// The kind of durable project data that changed in a workflow operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceEventKind {
    Project,
    Source,
    Run,
    Transcript,
    Revision,
    Export,
}

/// Immutable notification emitted after a project workflow mutation succeeds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WorkspaceEvent {
    pub schema_version: u32,
    pub sequence: u64,
    pub project_path: PathBuf,
    pub kind: WorkspaceEventKind,
    pub entity_id: Option<String>,
}

static NEXT_SEQUENCE: AtomicU64 = AtomicU64::new(1);
static SUBSCRIBERS: OnceLock<Mutex<Vec<Sender<WorkspaceEvent>>>> = OnceLock::new();

/// Subscribes to immutable notifications for successful workflow mutations in this process.
///
/// The receiver is independent of project storage and can be polled from a GUI task. Events are
/// hints to refresh the named read model; persisted project records remain authoritative.
pub fn subscribe_workspace_events() -> Receiver<WorkspaceEvent> {
    let (sender, receiver) = mpsc::channel();
    let subscribers = SUBSCRIBERS.get_or_init(|| Mutex::new(Vec::new()));
    match subscribers.lock() {
        Ok(mut subscribers) => subscribers.push(sender),
        Err(poisoned) => poisoned.into_inner().push(sender),
    }
    receiver
}

pub(super) fn publish_workspace_event(
    project_path: impl Into<PathBuf>,
    kind: WorkspaceEventKind,
    entity_id: Option<String>,
) {
    let subscribers = SUBSCRIBERS.get_or_init(|| Mutex::new(Vec::new()));
    let mut subscribers = subscribers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let event = WorkspaceEvent {
        schema_version: 1,
        sequence: NEXT_SEQUENCE.fetch_add(1, Ordering::Relaxed),
        project_path: project_path.into(),
        kind,
        entity_id,
    };
    subscribers.retain(|sender| sender.send(event.clone()).is_ok());
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use std::path::PathBuf;

    use super::{WorkspaceEventKind, publish_workspace_event, subscribe_workspace_events};

    #[test]
    fn subscribers_receive_ordered_immutable_project_changes() {
        let events = subscribe_workspace_events();
        let path = PathBuf::from("project-test");
        publish_workspace_event(
            &path,
            WorkspaceEventKind::Revision,
            Some("revision-1".into()),
        );
        publish_workspace_event(&path, WorkspaceEventKind::Export, Some("export-1".into()));

        let first = loop {
            let event = events.recv().expect("revision event");
            if event.project_path == path {
                break event;
            }
        };
        let second = loop {
            let event = events.recv().expect("export event");
            if event.project_path == path {
                break event;
            }
        };
        assert_eq!(first.kind, WorkspaceEventKind::Revision);
        assert_eq!(first.entity_id.as_deref(), Some("revision-1"));
        assert_eq!(second.kind, WorkspaceEventKind::Export);
        assert!(second.sequence > first.sequence);
        assert_eq!(first.project_path, path);
    }

    #[test]
    fn concurrent_publishers_preserve_sequence_order_for_each_subscriber() {
        const PUBLISHERS: usize = 8;
        const EVENTS_PER_PUBLISHER: usize = 64;

        let events = subscribe_workspace_events();
        let barrier = Arc::new(Barrier::new(PUBLISHERS));
        thread::scope(|scope| {
            for publisher in 0..PUBLISHERS {
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    for index in 0..EVENTS_PER_PUBLISHER {
                        publish_workspace_event(
                            format!("project-{publisher}"),
                            WorkspaceEventKind::Run,
                            Some(format!("run-{index}")),
                        );
                    }
                });
            }
        });

        let published = (0..PUBLISHERS * EVENTS_PER_PUBLISHER)
            .map(|_| events.recv().expect("published event"))
            .collect::<Vec<_>>();
        assert!(
            published
                .windows(2)
                .all(|pair| pair[0].sequence < pair[1].sequence)
        );
    }
}
