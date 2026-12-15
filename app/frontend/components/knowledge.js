const safeErrorCode = async (response) => {
  try {
    const body = await response.json();
    return typeof body?.error?.code === "string" ? body.error.code : null;
  } catch {
    return null;
  }
};

const stateLabels = {
  empty: "Knowledge base is empty",
  ready: "Index ready",
  rebuilding: "Index rebuilding",
  failed: "Index unavailable",
};

export const createKnowledge = ({
  form,
  fileInput,
  submit,
  refreshButton,
  status,
  documents,
  message,
  toggle,
  onAvailability,
}) => {
  let available = false;

  const setAvailability = (nextAvailable) => {
    available = nextAvailable;
    toggle.disabled = !available;
    if (!available) {
      toggle.checked = false;
    }
    onAvailability(available);
  };

  const renderDocuments = (items) => {
    documents.replaceChildren();
    if (items.length === 0) {
      const empty = document.createElement("p");
      empty.className = "empty-documents";
      empty.textContent = "No documents yet. Upload a UTF-8 text file to begin.";
      documents.append(empty);
      return;
    }

    items.forEach((item) => {
      const row = document.createElement("article");
      row.className = "document-row";
      const details = document.createElement("div");
      const name = document.createElement("strong");
      name.textContent = item.filename;
      const meta = document.createElement("span");
      meta.textContent = `${item.chunk_count} chunks · ${item.status}`;
      details.append(name, meta);

      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "delete-button";
      remove.textContent = "Delete";
      remove.addEventListener("click", async () => {
        remove.disabled = true;
        message.textContent = "Deleting…";
        try {
          const response = await fetch(
            `/knowledge/documents/${encodeURIComponent(item.document_id)}`,
            {method: "DELETE", credentials: "same-origin"},
          );
          if (!response.ok) {
            const code = await safeErrorCode(response);
            message.textContent =
              code === "index_rebuild_in_progress"
                ? "Documents cannot be deleted while the index is rebuilding."
                : "Delete failed. Please try again.";
            return;
          }
          message.textContent = "Document deleted.";
          await refresh();
        } catch {
          message.textContent = "Could not reach the knowledge service.";
        } finally {
          remove.disabled = false;
        }
      });
      row.append(details, remove);
      documents.append(row);
    });
  };

  const refresh = async () => {
    status.textContent = "Checking…";
    try {
      const statusResponse = await fetch("/knowledge/index/status", {
        credentials: "same-origin",
      });
      if (!statusResponse.ok) {
        setAvailability(false);
        status.textContent = "Knowledge retrieval is not enabled";
        renderDocuments([]);
        return;
      }

      const index = await statusResponse.json();
      const compatible = index.rebuild_required !== true;
      setAvailability(
        compatible && ["empty", "ready", "rebuilding"].includes(index.state),
      );
      status.textContent = `${stateLabels[index.state] ?? "Unknown state"} · ${index.document_count} documents · ${index.chunk_count} chunks`;

      const documentResponse = await fetch("/knowledge/documents", {
        credentials: "same-origin",
      });
      if (!documentResponse.ok) {
        renderDocuments([]);
        return;
      }
      const result = await documentResponse.json();
      renderDocuments(Array.isArray(result.documents) ? result.documents : []);
    } catch {
      setAvailability(false);
      status.textContent = "Knowledge service is unavailable";
      renderDocuments([]);
    }
  };

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (fileInput.files.length !== 1) {
      message.textContent = "Select one .txt file.";
      return;
    }

    submit.disabled = true;
    message.textContent = "Uploading and indexing…";
    const body = new FormData();
    body.append("file", fileInput.files[0]);
    try {
      const response = await fetch("/knowledge/documents", {
        method: "POST",
        credentials: "same-origin",
        body,
      });
      if (!response.ok) {
        const code = await safeErrorCode(response);
        const known = {
          duplicate_document: "A document with the same content already exists.",
          unsupported_document_type: "Only .txt documents are supported.",
          document_too_large: "The document exceeds the size limit.",
          knowledge_capacity_exceeded: "Knowledge capacity has been reached.",
          index_rebuild_in_progress: "Documents cannot be uploaded while rebuilding.",
        };
        message.textContent =
          known[code] ?? "Upload failed. Check the file encoding and service state.";
        return;
      }
      const result = await response.json();
      message.textContent = `Indexed ${result.filename} in ${result.chunk_count} chunks.`;
      form.reset();
      await refresh();
    } catch {
      message.textContent = "Could not reach the knowledge service.";
    } finally {
      submit.disabled = false;
    }
  });

  refreshButton.addEventListener("click", refresh);
  return {refresh, isAvailable: () => available};
};
