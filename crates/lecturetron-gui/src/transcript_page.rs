use super::*;

impl Workspace {
    pub(super) fn cancel_transcript_draft(
        &mut self,
        path: &std::path::Path,
        id: &str,
        parent_id: &str,
        cx: &mut Context<Self>,
    ) {
        match cancel_revision(path, id) {
            Ok(()) => {
                self.error = None;
                match revision_catalog(path) {
                    Ok(revisions) => self.revisions = revisions,
                    Err(error) => {
                        self.error = Some(format!("Could not refresh revisions: {error}"));
                    }
                }
                self.select_transcript_revision(path, parent_id, cx);
            }
            Err(error) => self.error = Some(format!("Could not cancel draft: {error}")),
        }
        self.revision_picker_open = false;
        cx.notify();
    }

    pub(super) fn publish_transcript_revision(
        &mut self,
        path: &std::path::Path,
        id: &str,
        cx: &mut Context<Self>,
    ) {
        match publish_revision(path, id) {
            Ok(()) => {
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not publish revision: {error}")),
        }
        cx.notify();
    }

    pub(super) fn create_transcript_draft(
        &mut self,
        path: &std::path::Path,
        source_revision_id: &str,
        name: &str,
        cx: &mut Context<Self>,
    ) {
        match create_draft_revision(path, source_revision_id, name, "Local user") {
            Ok(_) => {
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not create draft: {error}")),
        }
        cx.notify();
    }

    pub(super) fn select_transcript_revision(
        &mut self,
        path: &std::path::Path,
        id: &str,
        cx: &mut Context<Self>,
    ) {
        match revision_snapshot(path, id) {
            Ok(snapshot) => {
                self.transcript = Some(snapshot);
                self.revision_diff = None;
                self.error = None;
                match revision_review_items(path, id) {
                    Ok(items) => self.review_items = items,
                    Err(error) => {
                        self.error = Some(format!("Could not load review notes: {error}"))
                    }
                }
                self.selected_segment_id = None;
                self.segment_offset = 0;
                self.edit_buffer = None;
                self.selected_run = None;
                self.refresh_edit_history(path, id);
            }
            Err(error) => self.error = Some(format!("Could not load revision: {error}")),
        }
        cx.notify();
    }

    pub(super) fn compare_transcript_revisions(
        &mut self,
        path: &std::path::Path,
        base_id: &str,
        target_id: &str,
        cx: &mut Context<Self>,
    ) {
        match compare_revisions(path, base_id, target_id) {
            Ok(diff) => {
                self.revision_diff = Some(diff);
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not compare revisions: {error}")),
        }
        cx.notify();
    }

    pub(super) fn select_transcript_segment(
        &mut self,
        segment_id: &str,
        start_seconds: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.selected_segment_id = Some(segment_id.to_owned());
        self.select_audio_position(start_seconds, window, cx);
    }
}
